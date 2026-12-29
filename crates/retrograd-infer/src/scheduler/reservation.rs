//! KV reservation and admission: how many cells a request needs, whether
//! the front of the queue fits (evicting LRU prefix nodes under pressure),
//! the prefix-cache hit search/apply, and placing an admitted group into
//! free slots.

use super::*;

/// The cells one member reserves: the prompt plus its generation budget,
/// clamped to the per-sequence context. `None` when the prompt leaves no
/// room to generate at all.
fn member_need(prompt_len: usize, sampling: &SamplingParamsV2, n_ctx_seq: usize) -> Option<u64> {
    if prompt_len >= n_ctx_seq {
        return None;
    }
    let budget = (sampling.max_new_tokens as usize).min(n_ctx_seq - prompt_len);
    Some((prompt_len + budget) as u64)
}

fn reservation(request: &Request, n_ctx_seq: usize) -> u64 {
    request
        .sampling
        .iter()
        .map(|sampling| member_need(request.prompt.len(), sampling, n_ctx_seq).unwrap_or(0))
        // Reservation is a budget: saturate rather than wrapping an
        // impossible request back into the admissible range.
        .fold(0, u64::saturating_add)
}

/// The canonical order of the lockstep wave: prompt length, prompt tokens,
/// then the sampling parameters - the order the batched continuous
/// generator sorts its sequences in.
fn canonical_cmp(a: &Request, b: &Request) -> Ordering {
    let (pa, sa) = (&a.prompt, &a.sampling[0]);
    let (pb, sb) = (&b.prompt, &b.sampling[0]);
    pa.len()
        .cmp(&pb.len())
        .then_with(|| pa.cmp(pb))
        .then_with(|| sampling_cmp(sa, sb))
}

fn sampling_cmp(a: &SamplingParamsV2, b: &SamplingParamsV2) -> Ordering {
    a.seed
        .cmp(&b.seed)
        .then_with(|| a.max_new_tokens.cmp(&b.max_new_tokens))
        .then_with(|| a.temperature.total_cmp(&b.temperature))
        .then_with(|| a.top_p.total_cmp(&b.top_p))
        .then_with(|| a.top_k.cmp(&b.top_k))
        .then_with(|| a.min_p.total_cmp(&b.min_p))
        .then_with(|| a.repeat_penalty.total_cmp(&b.repeat_penalty))
        .then_with(|| a.frequency_penalty.total_cmp(&b.frequency_penalty))
        .then_with(|| a.presence_penalty.total_cmp(&b.presence_penalty))
        .then_with(|| a.penalty_window.cmp(&b.penalty_window))
        .then_with(|| {
            a.logit_bias
                .iter()
                .map(|&(id, bias)| (id, bias.to_bits()))
                .cmp(b.logit_bias.iter().map(|&(id, bias)| (id, bias.to_bits())))
        })
        .then_with(|| a.grammar_gbnf.cmp(&b.grammar_gbnf))
}

impl<B: DecodeBackend> Scheduler<B> {
    /// Admits queued requests according to the mode.
    pub(crate) fn admit(&mut self) -> Result<(), InferError> {
        if self.queue.is_empty() {
            return Ok(());
        }
        // The prefix tree is only valid under the current weights generation:
        // a key change drops every node and releases its slot.
        self.refresh_key()?;
        self.release_expired_retained();
        // Host byte budget for swapped snapshots: drop LRU swapped nodes when
        // over budget (they hold no pool cells, only host bytes).
        while self.kv.snapshot_bytes() > self.options.max_snapshot_bytes {
            let Some(node) = self.kv.snapshot_eviction_candidate() else {
                break;
            };
            self.kv.remove(node);
            self.kv_stats.evictions += 1;
        }
        let n_ctx_seq = self.backend.context_size()? as usize;
        let vocab = self.backend.vocab_size()? as usize;
        let memory = self.backend.memory()?;
        self.n_slots = memory.n_slots as usize;
        let cells_total = memory.cells_total;

        // Refuse what can never fit: an impossible reservation is an error,
        // not a wait.
        let mut index = 0;
        while index < self.queue.len() {
            let queued = &self.queue[index];
            // `validate` refuses an empty prompt at submission; admission
            // re-checks it because the group composition subtracts from the
            // prompt length (`prompt.len() - 1`) and would underflow.
            let empty_prompt = queued.request.prompt.is_empty();
            let prompt_too_long = queued.request.prompt.len() >= n_ctx_seq;
            let too_many_members = queued.request.n() > self.n_slots;
            let top_too_wide = queued.request.n_top_logprobs as usize > vocab;
            let invalid_token = queued
                .request
                .prompt
                .iter()
                .any(|&token| token < 0 || token as usize >= vocab);
            let invalid_bias = queued.request.sampling.iter().any(|params| {
                params
                    .logit_bias
                    .iter()
                    .any(|&(token, _)| token < 0 || token as usize >= vocab)
            });
            let need = reservation(&queued.request, n_ctx_seq);
            if empty_prompt
                || prompt_too_long
                || too_many_members
                || top_too_wide
                || invalid_token
                || invalid_bias
                || need > cells_total
            {
                let queued = self.queue.remove(index).expect("index in range");
                let message = if empty_prompt {
                    "a request requires a non-empty prompt".to_string()
                } else if prompt_too_long {
                    format!(
                        "the prompt ({} tokens) leaves no room to generate in the per-sequence context ({n_ctx_seq})",
                        queued.request.prompt.len()
                    )
                } else if too_many_members {
                    format!(
                        "the request asks for {} completions but the pool has {} slots",
                        queued.request.n(),
                        self.n_slots
                    )
                } else if top_too_wide {
                    format!("n_top_logprobs exceeds the vocabulary ({vocab})")
                } else if invalid_bias {
                    format!("logit_bias token ids must be in 0..{vocab}")
                } else if invalid_token {
                    format!("prompt tokens must be in 0..{vocab}")
                } else {
                    format!(
                        "the reservation (prompt + max_new_tokens = {need} cells) exceeds the KV pool of {cells_total} cells"
                    )
                };
                let _ = queued
                    .events
                    .try_send(Event::Error(InferError::invalid(message)));
                continue;
            }
            index += 1;
        }
        if self.queue.is_empty() {
            return Ok(());
        }

        self.queue.retain(|queued| {
            if let Some(name) = &queued.request.adapter
                && self.unloaded_adapters.contains(name)
            {
                let _ = queued
                    .events
                    .try_send(Event::Error(InferError::invalid(format!(
                        "no adapter is loaded under '{name}'"
                    ))));
                return false;
            }
            true
        });
        if self.queue.is_empty() {
            return Ok(());
        }

        // Serialized adapters partition the batch; per-row adapters can mix.
        // When nothing is live, the front of the queue chooses the adapter to
        // activate; while sequences are live, only requests for the active
        // adapter may join them. Requests for other adapters wait - FIFO
        // across adapter groups, since the group at the front chose the target.
        let target = match self.live.is_empty() {
            true => self
                .queue
                .front()
                .and_then(|queued| self.serial_adapter(&queued.request))
                .map(str::to_owned),
            false => self.active_adapter.clone(),
        };
        // Partition the queue for this pass: only candidates (same adapter as
        // the target) are admitted now; the rest stay queued, in order, behind
        // the leftover candidates.
        let mut candidates = VecDeque::new();
        let mut rest = VecDeque::new();
        let queue = std::mem::take(&mut self.queue);
        for queued in queue {
            if self.serial_adapter(&queued.request) == target.as_deref() {
                candidates.push_back(queued);
            } else {
                rest.push_back(queued);
            }
        }
        // An adapter that cannot be activated (not registered, or the backend
        // has no named adapters) refuses its requests with an error event -
        // a pump failure is not the way, it would fail unrelated live work.
        // While sequences are live the target is the active adapter already.
        let switched = match self.live.is_empty() {
            true => self.ensure_adapter(target.as_deref()),
            false => Ok(()),
        };
        if let Err(error) = switched {
            while let Some(queued) = candidates.pop_front() {
                let _ = queued.events.try_send(Event::Error(error.clone()));
            }
            self.queue = rest;
            return Ok(());
        }
        self.queue = candidates;
        let admitted = self.admit_candidates(n_ctx_seq);
        // Put the other adapters' requests back, ahead of the candidates this
        // pass did not admit (on error too): the next pass re-reads the front
        // to choose the next adapter.
        let leftover = std::mem::take(&mut self.queue);
        self.queue = rest;
        self.queue.extend(leftover);
        admitted
    }

    /// Admits from the queue, which holds only requests for the active
    /// adapter at this point.
    pub(crate) fn admit_candidates(&mut self, n_ctx_seq: usize) -> Result<(), InferError> {
        // Bounded preemption: when the front of the queue does not fit, evict
        // LRU unpinned prefix nodes (swap to a host snapshot when long enough
        // and the byte budget allows, drop otherwise) until it fits or no
        // node is evictable. Never more than one pass over the slots per
        // admission call.
        let mut evictions_left = self.n_slots + 1;
        match self.options.mode {
            AdmissionMode::Lockstep => {
                // A wave is admitted only when nothing is live.
                if !self.live.is_empty() {
                    return Ok(());
                }
                // Select the oldest fitting wave before sorting it. Sorting
                // the whole queue first would let a stream of short prompts
                // overtake an older request forever. The node each selected
                // request hits is pinned until the wave is admitted, so a
                // later eviction cannot take back the cells it was charged
                // without.
                let mut pending = Vec::new();
                let mut wave_pins = Vec::new();
                let (mut held_slots, mut held_cells) = (0, 0);
                loop {
                    let fit =
                        self.front_fits(n_ctx_seq, held_slots, held_cells, &mut evictions_left);
                    let (members, need, node) = match fit {
                        Ok(Some(fit)) => fit,
                        Ok(None) => break,
                        Err(error) => {
                            // No group was admitted yet. Restore FIFO order for a retry.
                            for pin in wave_pins {
                                self.kv.unpin(pin);
                            }
                            for queued in pending.into_iter().rev() {
                                self.queue.push_front(queued);
                            }
                            return Err(error);
                        }
                    };
                    held_slots += members;
                    held_cells += need;
                    wave_pins.extend(node.map(|node| self.kv.pin_node(node)));
                    pending.push(self.queue.pop_front().expect("queue has a front"));
                }
                pending.sort_by(|a, b| canonical_cmp(&a.request, &b.request));
                let mut admitted = Ok(());
                while !pending.is_empty() && admitted.is_ok() {
                    let mut run_end = 1;
                    while run_end < pending.len()
                        && pending[run_end].request.prompt == pending[0].request.prompt
                        && pending[run_end].request.adapter == pending[0].request.adapter
                    {
                        run_end += 1;
                    }
                    let run = pending.drain(..run_end).collect();
                    admitted = self.admit_group(run, n_ctx_seq);
                }
                for pin in wave_pins {
                    self.kv.unpin(pin);
                }
                if let Err(error) = &admitted {
                    // The wave could not be admitted: answer the requests
                    // this pass did not reach instead of dropping them -
                    // their streams would close without any event. The run
                    // that failed answered its own members in `admit_group`.
                    for queued in pending.drain(..) {
                        let _ = queued.events.try_send(Event::Error(error.clone()));
                    }
                }
                admitted?;
            }
            AdmissionMode::Continuous => {
                // Do not let smaller arrivals indefinitely overtake a request
                // waiting for several slots or a larger cell reservation.
                while self
                    .front_fits(n_ctx_seq, 0, 0, &mut evictions_left)?
                    .is_some()
                {
                    let queued = self.queue.pop_front().expect("queue has a front");
                    self.admit_group(vec![queued], n_ctx_seq)?;
                }
            }
        }
        Ok(())
    }

    /// Free slots and cells beside the live groups and the dormant prefix
    /// slots. A live member never writes more than its reservation and a
    /// dormant slot holds at most its depth, so the commitment is the larger
    /// of what the pool reports and that bound.
    pub(crate) fn capacity(&self) -> Result<(usize, u64), InferError> {
        let memory = self.backend.memory()?;
        let used_slots = self
            .live
            .iter()
            .flat_map(|group| &group.members)
            .filter(|member| member.live)
            .count()
            + self.kv.resident_slot_count();
        let reserved: u64 = self.live.iter().map(|group| group.reserved).sum();
        let committed = memory
            .cells_used
            .max(reserved.saturating_add(self.kv.resident_cells()));
        Ok((
            self.n_slots.saturating_sub(used_slots),
            memory.cells_total.saturating_sub(committed),
        ))
    }

    /// Whether the front of the queue fits beside `held_slots`/`held_cells`
    /// already promised to a pending wave, evicting LRU prefix nodes (at most
    /// `evictions_left`) until it does. On a fit, returns its member count,
    /// its cell reservation net of its prefix-cache hit, and the hit node.
    pub(crate) fn front_fits(
        &mut self,
        n_ctx_seq: usize,
        held_slots: usize,
        held_cells: u64,
        evictions_left: &mut usize,
    ) -> Result<Option<(usize, u64, Option<usize>)>, InferError> {
        loop {
            let Some(queued) = self.queue.front() else {
                return Ok(None);
            };
            let members = queued.request.n();
            // Recomputed after every eviction: the evicted node may be the
            // one the hit came from.
            let ns = namespace(self.row_adapter(&queued.request));
            let hit = self.hit_candidate(ns, &queued.request.prompt)?;
            let shared = hit.map_or(0, |(_, hit)| hit as u64 * members as u64);
            let need = reservation(&queued.request, n_ctx_seq).saturating_sub(shared);
            let (slots_left, cells_left) = self.capacity()?;
            if held_slots + members <= slots_left && held_cells + need <= cells_left {
                return Ok(Some((members, need, hit.map(|(node, _)| node))));
            }
            if *evictions_left == 0 {
                return Ok(None);
            }
            if !self.evict_one_lru()? {
                // A retention is a hint: rather than leave an admissible
                // request waiting on retained nodes, release the oldest and
                // let the next pass evict it.
                if !self.release_oldest_retained() {
                    return Ok(None);
                }
                continue;
            }
            *evictions_left -= 1;
        }
    }

    /// Evicts the LRU unpinned prefix node: swaps it to a host snapshot when it
    /// is long enough and the byte budget allows, drops it (recompute on the
    /// next hit) otherwise. Releases its slot with `seq_rm`. Returns false
    /// when no node is evictable.
    pub(crate) fn evict_one_lru(&mut self) -> Result<bool, InferError> {
        let Some(node) = self.kv.eviction_candidate() else {
            return Ok(false);
        };
        let slot = self.kv.slot(node).expect("candidate owns a slot");
        if self.kv.depth(node) >= self.options.swap_min_tokens {
            // A failed save only costs the swap: the node is dropped instead.
            let save_len = self.backend.seq_save_len(slot, 0).unwrap_or(0);
            if save_len > 0
                && self.kv.snapshot_bytes() + save_len as u64 <= self.options.max_snapshot_bytes
            {
                let mut buffer = vec![0_u8; save_len];
                if let Ok(written) = self.backend.seq_save_into(slot, 0, &mut buffer) {
                    buffer.truncate(written);
                    self.kv.attach_snapshot(node, Arc::from(buffer));
                    self.kv_stats.swaps += 1;
                }
            }
        }
        self.backend.seq_rm(slot, -1, -1)?;
        self.kv.detach_slot(node);
        if self.kv.snapshot(node).is_none() {
            // No snapshot: the node is gone entirely (recompute later).
            self.kv.remove(node);
        }
        self.kv_stats.evictions += 1;
        Ok(true)
    }

    /// Searches the longest usable prefix-cache hit for `prompt`, without
    /// mutating anything: `(node, applied_hit)` with
    /// `0 < applied_hit < prompt.len()`. The applied hit is always a *strict*
    /// prefix of the prompt: the last prompt token is never copied, it is
    /// prefilled - the backend refuses to resubmit a token whose position is
    /// already resident, and re-feeding it would double-advance a hybrid's
    /// recurrent state.
    pub(crate) fn hit_candidate(
        &self,
        ns: Namespace,
        prompt: &[i32],
    ) -> Result<Option<(usize, usize)>, InferError> {
        if !self.options.prefix_cache || prompt.len() < 2 {
            return Ok(None);
        }
        // A mid-sequence hit (applied < node depth) needs a partial-range copy
        // of [0, applied): only on a unified pool (a partitioned pool asserts
        // on cross-stream partial copies) and only for a dense model (a
        // hybrid's recurrent state cannot be truncated mid-sequence).
        let partial_ok = self.backend.kv_unified()? && !self.backend.is_hybrid()?;
        let last = prompt.len() - 1;
        let (kv, backend) = (&self.kv, &self.backend);
        let mut usable = |node: usize, hit: usize| -> bool {
            // The applied hit is the raw hit clamped to a strict prefix.
            let applied = hit.min(last);
            let depth = kv.depth(node);
            if applied == 0 || (applied < depth && !partial_ok) {
                return false;
            }
            match kv.slot(node) {
                // The resident span must be frozen at the node's boundary,
                // which covers [0, applied) since applied <= depth.
                Some(slot) => backend
                    .seq_pos(slot)
                    .is_ok_and(|span| span == (0, depth as i32 - 1)),
                // Swapped node: restorable from its host snapshot, but only at
                // its exact boundary (a load restores the whole span, and the
                // suffix prefill must not overlap it).
                None => kv.snapshot(node).is_some() && applied == depth,
            }
        };
        Ok(kv
            .longest_prefix(ns, prompt, partial_ok, &mut usable)
            .map(|(node, hit)| (node, hit.min(last))))
    }

    /// Applies the longest usable prefix-cache hit for `prompt` into the
    /// (empty) `leader_slot`. Returns the applied hit length (0 = cold); the
    /// applied hit is always `< prompt.len()`, so the last prompt token is
    /// prefilled by the normal prefill phase.
    pub(crate) fn apply_cache_hit(
        &mut self,
        ns: Namespace,
        prompt: &[i32],
        leader_slot: i32,
    ) -> Result<usize, InferError> {
        let Some((node, hit)) = self.hit_candidate(ns, prompt)? else {
            return Ok(0);
        };
        debug_assert!(hit < prompt.len());
        match self.kv.slot(node) {
            Some(src) if hit == self.kv.depth(node) => {
                // Exact boundary: whole-slot copy (safe on any pool mode).
                self.backend.seq_cp(src, leader_slot, -1, -1)?;
            }
            Some(src) => {
                // Mid-sequence: partial-range copy of positions [0, hit)
                // (`p1` is exclusive in the backend's seq_cp).
                self.backend.seq_cp(src, leader_slot, 0, hit as i32)?;
            }
            None => {
                // Swapped node at its exact boundary: restore the full state
                // into the slot.
                let snapshot = self
                    .kv
                    .snapshot(node)
                    .cloned()
                    .expect("a usable swapped node carries a snapshot");
                self.backend.seq_load(leader_slot, 0, &snapshot)?;
            }
        }
        self.kv.touch(node);
        Ok(hit)
    }

    /// Places one group (one request, or a merged run of identical prompts)
    /// into free slots and reserves its cells.
    pub(crate) fn admit_group(
        &mut self,
        group: Vec<Queued>,
        n_ctx_seq: usize,
    ) -> Result<(), InferError> {
        let prompt = group[0].request.prompt.clone();
        let adapter = self.row_adapter(&group[0].request);
        let n_members: usize = group.iter().map(|queued| queued.request.n()).sum();
        let prefix_end = if n_members > 1 {
            prompt.len() - 1
        } else {
            prompt.len()
        };
        let mut members = Vec::with_capacity(n_members);
        // Slots already taken, including the ones this group is taking: the
        // group is pushed to `live` only after every member is placed.
        let mut used = vec![false; self.n_slots];
        for group in &self.live {
            for member in &group.members {
                if member.live && (member.slot as usize) < self.n_slots {
                    used[member.slot as usize] = true;
                }
            }
        }
        // Dormant prefix-tree slots are taken as well.
        for slot in self.kv.resident_slots() {
            if (slot as usize) < self.n_slots {
                used[slot as usize] = true;
            }
        }
        for queued in group {
            let Queued {
                request,
                events,
                cancelled,
                permit: _permit,
            } = queued;
            let unparse_special = request.unparse_special;
            let mut retention = request.retention;
            for (index, sampling) in request.sampling.into_iter().enumerate() {
                let slot = used
                    .iter()
                    .position(|free| !*free)
                    // The backend's slot count fits i32, checked at startup.
                    .map(|slot| slot as i32)
                    .expect("admission checked the available slot count");
                used[slot as usize] = true;
                // Startup and completion cleanup leave every free slot empty.
                let request_id = self.next_request_id;
                // IDs are reused only after wraparound, skipping all live IDs.
                self.next_request_id = self.next_request_id.checked_add(1).unwrap_or(1);
                while self
                    .live
                    .iter()
                    .flat_map(|group| &group.members)
                    .chain(members.iter())
                    .any(|member: &LiveMember| {
                        member.live && member.request_id == self.next_request_id
                    })
                    || self.next_request_id == request_id
                {
                    self.next_request_id = self.next_request_id.checked_add(1).unwrap_or(1);
                }
                let limit = (sampling.max_new_tokens as usize).min(n_ctx_seq - prompt.len());
                members.push(LiveMember {
                    slot,
                    request_id,
                    index,
                    sampling,
                    want_logprob: request.logprobs || request.n_top_logprobs > 0,
                    limit,
                    // Set once the cache hit is known (the shared prefix is
                    // not re-allocated).
                    reserved_share: 0,
                    generated: 0,
                    next_token: 0,
                    history: Vec::new(),
                    live: true,
                    n_top_logprobs: request.n_top_logprobs,
                    unparse_special,
                    detok: Detokenizer::new(&request.stop),
                    events: Some(events.clone()),
                    cancelled: cancelled.clone(),
                    retention: retention.take(),
                });
            }
        }
        if self.options.mode == AdmissionMode::Lockstep {
            let mut slots: Vec<i32> = members.iter().map(|member| member.slot).collect();
            slots.sort_unstable();
            members.sort_by(|a, b| sampling_cmp(&a.sampling, &b.sampling));
            for (member, slot) in members.iter_mut().zip(slots) {
                member.slot = slot;
            }
        }
        // Prefix-cache hit into the leader's slot: the shared prefix is copied
        // (or restored from a snapshot) instead of prefilled.
        let leader_slot = members[0].slot;
        let cache_hit = match self.apply_cache_hit(namespace(adapter), &prompt, leader_slot) {
            Ok(hit) => hit,
            Err(error) => {
                // The group is not admitted: answer every member's stream
                // (dropping them would close the streams without any event)
                // and leave the leader slot empty - a failed copy or load may
                // have made a prefix of it resident.
                let _ = self.backend.seq_rm(leader_slot, -1, -1);
                for member in &members {
                    // Every completion of a request shares a single stream.
                    if member.index == 0
                        && let Some(events) = &member.events
                    {
                        let _ = events.try_send(Event::Error(error.clone()));
                    }
                }
                return Err(error);
            }
        };
        let prefill_from = cache_hit.min(prefix_end);
        // The shared prefix [0, cache_hit) is already resident in the tree's
        // node: only the suffix and the budgets are new cells.
        for member in &mut members {
            member.reserved_share = ((prompt.len() - cache_hit) + member.limit) as u64;
        }
        let reserved = members.iter().map(|member| member.reserved_share).sum();
        if cache_hit > 0 {
            self.kv_stats.hits += 1;
        } else {
            self.kv_stats.misses += 1;
        }
        self.kv_stats.prompt_cells += prompt.len() as u64;
        self.kv_stats.prefilled_cells += (prefix_end - prefill_from) as u64;
        // The applied hit is always a strict prefix of the prompt, so the
        // prefill phase always has at least the last prompt token to decode
        // (and sample) - no replay of a resident position is ever needed.
        let phase = GroupPhase::Prefill { pos: prefill_from };
        self.live.push(LiveGroup {
            prompt,
            adapter,
            prefix_end,
            leader: 0,
            reserved,
            cache_hit,
            members,
            phase,
        });
        Ok(())
    }
}
