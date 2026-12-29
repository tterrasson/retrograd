//! Step composition and the sampling path: composing one step's rows
//! within the batch budget, emitting sampled tokens with stop criteria,
//! finishing members (slot return or prefix-tree insertion), and the
//! rollback/failure handling of a failed step.

use super::*;

impl<B: DecodeBackend> Scheduler<B> {
    /// Composes the next step's plan: decode rows first (one token per live
    /// decoding member, in live order), then prefill/terminal rows with the
    /// remaining `n_batch` budget. In `Lockstep` mode a step never mixes
    /// decodes with prefills: a wave prefills entirely before decoding, the
    /// way the batched continuous generator does.
    ///
    /// An associated function over disjoint fields so the returned rows can
    /// borrow `live` and `scratch` while the caller steps the backend and
    /// its output buffers.
    pub(crate) fn compose<'a>(
        live: &'a [LiveGroup],
        scratch: &'a mut Vec<i32>,
        n_batch: usize,
        mode: AdmissionMode,
        decode_cursor: &mut usize,
        prefill_turn: &mut bool,
    ) -> Result<(Vec<StepRow<'a>>, Vec<RowKind>, u64), InferError> {
        let n_batch = n_batch.max(1);
        let mut used = 0_usize;
        let mut rows: Vec<StepRow<'_>> = Vec::new();
        let mut kinds: Vec<RowKind> = Vec::new();
        scratch.clear();

        let prefill_active = live
            .iter()
            .any(|group| !matches!(group.phase, GroupPhase::Decode));
        let allow_decode = mode == AdmissionMode::Continuous || !prefill_active;

        // Pass 1: pick the decode rows and stage their tokens.
        let mut decode_list: Vec<(usize, usize)> = Vec::new();
        if allow_decode {
            for (gi, group) in live.iter().enumerate() {
                if !matches!(group.phase, GroupPhase::Decode) {
                    continue;
                }
                for (mi, member) in group.members.iter().enumerate() {
                    if member.live {
                        decode_list.push((gi, mi));
                    }
                }
            }
        }
        // Reserve progress for prefill even when decodes fill the batch.
        // Rotate decoding members when there are more than fit in one step.
        let decode_budget = if mode == AdmissionMode::Continuous && prefill_active {
            if n_batch == 1 {
                *prefill_turn = !*prefill_turn;
                usize::from(!*prefill_turn)
            } else {
                n_batch - 1
            }
        } else {
            n_batch
        };
        if !decode_list.is_empty() {
            let start = *decode_cursor % decode_list.len();
            decode_list.rotate_left(start);
            let count = decode_budget.min(decode_list.len());
            *decode_cursor = (start + count) % decode_list.len();
            decode_list.truncate(count);
        }
        for &(gi, mi) in &decode_list {
            scratch.push(live[gi].members[mi].next_token);
        }
        used += decode_list.len();
        let position = |pos: usize| -> Result<i32, InferError> {
            i32::try_from(pos)
                .map_err(|_| InferError::Overflow("a step position does not fit i32".into()))
        };
        // Pass 2: build the rows (borrowing the live prompts and the scratch).
        let scratch_ref: &[i32] = scratch;
        for (offset, &(gi, mi)) in decode_list.iter().enumerate() {
            let group = &live[gi];
            let member = &group.members[mi];
            let pos = group.prompt.len() + member.generated - 1;
            rows.push(StepRow {
                request: member.request_id,
                slot: member.slot,
                tokens: Cow::Borrowed(&scratch_ref[offset..offset + 1]),
                pos0: position(pos)?,
                sample: true,
                sampling: member.sampling.clone(),
                n_top_logprobs: member.n_top_logprobs,
                want_logprob: member.want_logprob,
                adapter: group.adapter,
            });
            kinds.push(RowKind::Decode {
                group: gi,
                member: mi,
            });
        }
        for (gi, group) in live.iter().enumerate() {
            if used >= n_batch {
                break;
            }
            match &group.phase {
                GroupPhase::Prefill { pos } => {
                    let remaining = n_batch - used;
                    let chunk = remaining.min(group.prefix_end - *pos);
                    if chunk == 0 {
                        continue;
                    }
                    let end = pos + chunk;
                    let single = group.members.len() == 1;
                    let sampled_member = if single && end == group.prompt.len() {
                        Some(0)
                    } else {
                        None
                    };
                    let leader = &group.members[group.leader];
                    rows.push(StepRow {
                        request: leader.request_id,
                        slot: leader.slot,
                        tokens: Cow::Borrowed(&group.prompt[*pos..end]),
                        pos0: position(*pos)?,
                        sample: sampled_member.is_some(),
                        sampling: leader.sampling.clone(),
                        n_top_logprobs: if sampled_member.is_some() {
                            leader.n_top_logprobs
                        } else {
                            0
                        },
                        want_logprob: sampled_member.is_some() && leader.want_logprob,
                        adapter: group.adapter,
                    });
                    kinds.push(RowKind::Prefill {
                        group: gi,
                        end,
                        sampled_member,
                    });
                    used += chunk;
                }
                GroupPhase::Terminal { next } => {
                    let last = group.prompt.len() - 1;
                    let mut mi = *next;
                    while mi < group.members.len() && used < n_batch {
                        let member = &group.members[mi];
                        if !member.live {
                            mi += 1;
                            continue;
                        }
                        rows.push(StepRow {
                            request: member.request_id,
                            slot: member.slot,
                            tokens: Cow::Borrowed(&group.prompt[last..]),
                            pos0: position(last)?,
                            sample: true,
                            sampling: member.sampling.clone(),
                            n_top_logprobs: member.n_top_logprobs,
                            want_logprob: member.want_logprob,
                            adapter: group.adapter,
                        });
                        kinds.push(RowKind::Terminal {
                            group: gi,
                            member: mi,
                        });
                        used += 1;
                        mi += 1;
                    }
                }
                GroupPhase::Decode => {}
            }
        }
        let total_tokens = used as u64;
        Ok((rows, kinds, total_tokens))
    }

    /// Phase transitions that need no step row: a completed prefix is copied
    /// to the group's members (between steps), and a completed terminal wave
    /// becomes a decode wave.
    pub(crate) fn advance_phases(&mut self) -> Result<(), InferError> {
        for gi in 0..self.live.len() {
            let done = matches!(&self.live[gi].phase, GroupPhase::Prefill { pos } if *pos == self.live[gi].prefix_end);
            if done {
                if self.live[gi].members.len() > 1 {
                    let leader_slot = self.live[gi].members[self.live[gi].leader].slot;
                    let slots: Vec<i32> = self.live[gi]
                        .members
                        .iter()
                        .filter(|member| member.live && member.slot != leader_slot)
                        .map(|member| member.slot)
                        .collect();
                    if self.live[gi].prefix_end > 0 {
                        for slot in slots {
                            self.backend.seq_cp(leader_slot, slot, -1, -1)?;
                        }
                    }
                    self.live[gi].phase = GroupPhase::Terminal { next: 0 };
                } else {
                    self.live[gi].phase = GroupPhase::Decode;
                }
            } else if matches!(&self.live[gi].phase, GroupPhase::Terminal { next } if self.live[gi].members[*next..].iter().all(|member| !member.live))
            {
                self.live[gi].phase = GroupPhase::Decode;
            }
        }
        Ok(())
    }

    /// Emits one sampled token to its member's stream and applies the stop
    /// criteria (stop string, EOG, budget, context).
    pub(crate) fn emit_sampled(
        &mut self,
        group: usize,
        member: usize,
        produced: StepOutRow,
        row_index: usize,
    ) -> Result<(), InferError> {
        if self.live[group].members[member]
            .cancelled
            .load(AtomicOrdering::SeqCst)
        {
            return self.finish_member(group, member, FinishReason::Cancelled);
        }
        if !produced.sampled {
            return Err(InferError::Failed(
                "a sampling step row produced no token".into(),
            ));
        }
        let (stopped, send_failed) = {
            let group_ref = &mut self.live[group];
            let member_ref = &mut group_ref.members[member];
            member_ref.generated += 1;
            member_ref.next_token = produced.token;
            member_ref.history.push(produced.token);
            // The EOG token is carried in the token events but contributes no
            // text - with special tokens unparsed its piece would leak into
            // the answer (without, the backend renders it empty already).
            let piece =
                if member_ref.unparse_special && self.backend.is_eog_token(produced.token)? {
                    Vec::new()
                } else {
                    self.backend.detokenize_bytes(
                        std::slice::from_ref(&produced.token),
                        member_ref.unparse_special,
                    )?
                };
            let (text, stop_hit) = member_ref.detok.push_bytes(&piece);
            let top_logprobs = if member_ref.n_top_logprobs > 0 {
                self.out
                    .top(row_index)
                    .map(|(token, logprob)| {
                        // The piece of each top entry, read back the same way
                        // as the sampled token's own piece.
                        let piece = self
                            .backend
                            .detokenize_bytes(
                                std::slice::from_ref(&token),
                                member_ref.unparse_special,
                            )
                            .unwrap_or_default();
                        TopLogprob {
                            token,
                            logprob,
                            piece,
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let event = Event::Token(TokenEvent {
                index: member_ref.index,
                token: produced.token,
                logprob: produced.logprob,
                sampled_logprob: member_ref.want_logprob.then_some(produced.sampled_logprob),
                forced: produced.forced,
                text,
                piece,
                top_logprobs,
            });
            // Bounded backpressure: a full stream is waited on for at most
            // `slow_client_timeout`, then the request is cancelled.
            let send_failed = send_bounded(
                member_ref
                    .events
                    .as_ref()
                    .expect("live member has a sender"),
                event,
                self.options.slow_client_timeout,
            )
            .is_err();
            (stop_hit, send_failed)
        };
        let reason = if send_failed {
            Some(FinishReason::Cancelled)
        } else if stopped {
            Some(FinishReason::Stop)
        } else if self.backend.is_eog_token(produced.token)? {
            Some(FinishReason::Eog)
        } else {
            let member_ref = &self.live[group].members[member];
            if member_ref.generated >= member_ref.limit {
                if member_ref.limit >= member_ref.sampling.max_new_tokens as usize {
                    Some(FinishReason::MaxTokens)
                } else {
                    Some(FinishReason::ContextFull)
                }
            } else {
                None
            }
        };
        if let Some(reason) = reason {
            self.finish_member(group, member, reason)?;
        }
        Ok(())
    }

    /// Ends one member: final event, slot returned to the pool (or handed to
    /// the prefix tree as a dormant node), per-request backend state released.
    pub(crate) fn finish_member(
        &mut self,
        group: usize,
        member: usize,
        reason: FinishReason,
    ) -> Result<(), InferError> {
        let ns = namespace(self.live[group].adapter);
        let (slot, request_id, index, text, events, path, retention, cached_tokens) = {
            let group_ref = &mut self.live[group];
            let member_ref = &mut group_ref.members[member];
            if !member_ref.live {
                return Ok(());
            }
            group_ref.reserved = group_ref.reserved.saturating_sub(member_ref.reserved_share);
            member_ref.live = false;
            let text = member_ref.detok.finish();
            let path = self.options.prefix_cache.then(|| {
                let mut path = group_ref.prompt.clone();
                path.extend_from_slice(&member_ref.history);
                path
            });
            (
                member_ref.slot,
                member_ref.request_id,
                member_ref.index,
                text,
                member_ref.events.take().expect("live member has a sender"),
                path,
                member_ref.retention.take(),
                group_ref.cache_hit,
            )
        };
        // A timed-out stream is cancelled for every completion of its request.
        if reason == FinishReason::Cancelled {
            self.live[group].members[member]
                .cancelled
                .store(true, AtomicOrdering::SeqCst);
        }
        // Best effort: on cancellation the receiver may already be gone.
        if reason != FinishReason::Cancelled
            && send_bounded(
                &events,
                Event::End {
                    index,
                    reason,
                    text,
                    cached_tokens,
                },
                self.options.slow_client_timeout,
            )
            .is_err()
        {
            self.live[group].members[member]
                .cancelled
                .store(true, AtomicOrdering::SeqCst);
        }
        // Hand the finished sequence's slot to the prefix tree as a dormant
        // node, instead of releasing it - a later request sharing this prefix
        // will seq_cp from it. The node's depth is the *resident* span: the
        // last sampled token is never fed back, so it is not in the KV and
        // the node covers the first `resident` tokens only. A slot whose span
        // does not start at 0 (SWA evicted the low positions) cannot be
        // shared from zero and is released instead.
        // The member is finished and reported at this point: every release
        // below runs even when one of them fails, so a backend error cannot
        // leak the slot or the per-request state - the member is no longer
        // live, and neither `fail_all` nor `rollback` would release it. The
        // first error is returned once the cleanup is done.
        let mut cleanup = Ok(());
        let mut node = None;
        let mut attached = false;
        if let Some(path) = path {
            match self.backend.seq_pos(slot) {
                Ok((0, last)) if last >= 0 => {
                    // A non-negative i32 plus one fits usize on supported hosts.
                    let resident = last as usize + 1;
                    if resident >= self.options.min_prefix_len && resident <= path.len() {
                        let (id, inserted) = self.kv.insert(ns, &path[..resident], slot);
                        node = Some(id);
                        attached = inserted;
                    }
                }
                Ok(_) => {}
                Err(error) => cleanup = Err(error),
            }
        }
        // Result::and evaluates each release and preserves the first error.
        if !attached {
            cleanup = cleanup.and(self.backend.seq_rm(slot, -1, -1));
        }
        cleanup = cleanup.and(self.backend.request_free(request_id));
        if let Some(retention) = retention.filter(|_| reason != FinishReason::Cancelled) {
            if let Some(release) = &retention.release {
                self.release_retained(release);
            }
            if let Some(node) = node {
                self.retain(retention.key, node);
            }
        }
        cleanup
    }

    /// After a failed step: clear every touched slot (a prefix of the
    /// submitted tokens may be resident) and release the request states.
    pub(crate) fn rollback(&mut self, kinds: &[RowKind]) {
        for kind in kinds {
            let (group, member) = match kind {
                RowKind::Decode { group, member } | RowKind::Terminal { group, member } => {
                    (*group, *member)
                }
                RowKind::Prefill { group, .. } => (*group, self.live[*group].leader),
            };
            let (slot, request_id) = {
                let member_ref = &self.live[group].members[member];
                (member_ref.slot, member_ref.request_id)
            };
            let _ = self.backend.seq_rm(slot, -1, -1);
            let _ = self.backend.request_free(request_id);
        }
    }

    /// A step that failed while the pool is saturated is a capacity
    /// condition, not a caller mistake: keep it a structured variant.
    pub(crate) fn classify_step_error(&self, error: InferError, needed: u64) -> InferError {
        if matches!(error, InferError::Backend(_))
            && let Ok(memory) = self.backend.memory()
        {
            let available = memory.cells_total.saturating_sub(memory.cells_used);
            if needed > available {
                return InferError::KvFull { needed, available };
            }
        }
        error
    }

    /// A fatal error for every live request: broadcast, then release. Slots
    /// of already-finished members belong to the prefix tree now and are left
    /// alone.
    pub(crate) fn fail_all(&mut self, error: &InferError) {
        let mut to_release: Vec<(i32, i32)> = Vec::new();
        for group in 0..self.live.len() {
            for member in 0..self.live[group].members.len() {
                let member_ref = &mut self.live[group].members[member];
                if member_ref.live {
                    if let Some(events) = member_ref.events.take() {
                        let _ = send_bounded(
                            &events,
                            Event::Error(error.clone()),
                            self.options.slow_client_timeout,
                        );
                    }
                    member_ref.live = false;
                    to_release.push((member_ref.slot, member_ref.request_id));
                }
            }
        }
        for (slot, request_id) in to_release {
            let _ = self.backend.seq_rm(slot, -1, -1);
            let _ = self.backend.request_free(request_id);
        }
        self.live.clear();
    }
}
