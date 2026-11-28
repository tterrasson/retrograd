//! The admission queue and the pump loop: `submit`/`enqueue`, the
//! queue introspection accessors, `pump`/`step_once`/`run_until_idle` and
//! the actor's `run`, plus slot lending to host work between waves.

use super::*;

impl<B: DecodeBackend> Scheduler<B> {
    pub(crate) fn enqueue(&mut self, queued: Queued) {
        self.queue.push_back(queued);
    }

    /// Refuses every queued (never admitted) request with a cancellation
    /// error, e.g. when the backend is about to be unloaded.
    pub fn fail_queued(&mut self) {
        while let Some(queued) = self.queue.pop_front() {
            let _ = queued.events.try_send(Event::Error(InferError::Cancelled));
        }
    }

    /// Answers a control envelope (stats / pin / unpin / adapter load) without
    /// touching the admission queue.
    pub(crate) fn handle_control(&mut self, envelope: Envelope) {
        match envelope {
            Envelope::Stats(reply) => {
                let _ = reply.send(self.stats());
            }
            Envelope::Pin { prefix, reply } => {
                let _ = reply.send(self.pin_prefix(&prefix));
            }
            Envelope::Unpin { id, reply } => {
                let _ = reply.send(self.unpin(id));
            }
            Envelope::LoadAdapter { name, path, reply } => {
                let _ = reply.send(self.load_adapter(&name, &path));
            }
            Envelope::UnloadAdapter { name, reply } => {
                let _ = reply.send(self.unload_adapter(&name));
            }
            Envelope::Submit(_) | Envelope::Wake => {}
        }
    }

    /// Submits one request without the actor, on the thread that owns the
    /// backend: the returned stream behaves exactly like the actor's (drop =
    /// cancellation at the next step). Refused with [`InferError::QueueFull`]
    /// when the admission queue is full - a capacity condition, not a caller
    /// error. See [`crate::run_requests`] for the common batch shape.
    pub fn submit(&mut self, request: Request) -> Result<EventStream, InferError> {
        request.validate()?;
        if self.queue.len() >= self.options.queue_capacity {
            return Err(InferError::QueueFull {
                capacity: self.options.queue_capacity,
            });
        }
        // A local caller drains the stream while pumping; the bound only has
        // to cover what one step can produce for this request.
        let capacity = self.options.event_capacity.max(request.n() + 2);
        let (events, rx) = mpsc::sync_channel(capacity);
        let cancelled = Arc::new(AtomicBool::new(false));
        self.enqueue(Queued {
            request,
            events,
            cancelled: cancelled.clone(),
            permit: None,
        });
        Ok(EventStream::new(rx, cancelled))
    }

    /// Requests waiting for admission.
    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    /// The admission queue capacity [`Scheduler::submit`] enforces.
    pub fn queue_capacity(&self) -> usize {
        self.options.queue_capacity
    }

    /// Live (admitted, not finished) sequences.
    pub fn live_len(&self) -> usize {
        self.live
            .iter()
            .flat_map(|group| &group.members)
            .filter(|member| member.live)
            .count()
    }

    /// Whether no request is queued and none is live.
    pub fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.live.is_empty()
    }

    /// Runs one scheduler iteration: remove cancelled sequences, admit,
    /// compose and execute one step, emit, remove finished sequences. Returns
    /// whether the iteration made progress - executed a step, admitted,
    /// refused or retired a request. A failed step fails every live request
    /// and is returned.
    pub fn pump(&mut self) -> Result<bool, InferError> {
        let before = (self.queue.len(), self.live_len());
        match self.step_once() {
            Ok(stepped) => Ok(stepped || (self.queue.len(), self.live_len()) != before),
            Err(error) => {
                self.fail_all(&error);
                Err(error)
            }
        }
    }

    /// Lends the caller one pool slot outside the scheduler's bookkeeping,
    /// for host work between waves (a teacher-forced scorer): a slot no live
    /// sequence and no dormant prefix holds, with `cells` of the pool left
    /// beside the dormant prefixes. LRU prefix nodes are evicted (swapped to
    /// a host snapshot when they qualify) until both fit, so the rest of the
    /// prefix tree survives the loan. `None` when nothing more can be evicted.
    ///
    /// Only while no sequence is live. The caller must leave the slot empty
    /// (`seq_rm`) before the next pump.
    pub fn lend_slot(&mut self, cells: u64) -> Result<Option<i32>, InferError> {
        if !self.live.is_empty() {
            return Err(InferError::Failed(
                "a slot can only be lent while no sequence is live".into(),
            ));
        }
        loop {
            let (slots_left, cells_left) = self.capacity()?;
            if slots_left > 0 && cells_left >= cells {
                let mut held = vec![false; self.n_slots];
                for slot in self.kv.resident_slots() {
                    if let Some(held) = held.get_mut(slot as usize) {
                        *held = true;
                    }
                }
                // The backend's slot count fits i32, checked at startup.
                return Ok(held.iter().position(|held| !*held).map(|slot| slot as i32));
            }
            if !self.evict_one_lru()? {
                return Ok(None);
            }
        }
    }

    /// Pumps until no request is queued or live. Guarded against a stuck
    /// queue: after 1024 consecutive iterations without progress the
    /// scheduler reports a failure instead of spinning.
    pub fn run_until_idle(&mut self) -> Result<(), InferError> {
        let mut stall = StallGuard::default();
        while !self.is_idle() {
            stall.observe(self.pump()?)?;
        }
        Ok(())
    }

    /// The actor's main loop, on the thread that owns the backend.
    pub(crate) fn run(
        &mut self,
        inbox: Receiver<Envelope>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<(), InferError> {
        self.initialize()?;
        let mut draining = false;
        loop {
            // Pull pending envelopes while the admission queue has room: a
            // full internal queue leaves the bounded inbox full, which is
            // what refuses further submits with QueueFull.
            while self.queue.len() < self.options.queue_capacity {
                match inbox.try_recv() {
                    Ok(Envelope::Submit(queued)) => self.enqueue(queued),
                    Ok(Envelope::Wake) => {}
                    Ok(control) => self.handle_control(control),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        draining = true;
                        break;
                    }
                }
            }
            let shutting_down = draining || shutdown.load(AtomicOrdering::SeqCst);
            if shutting_down {
                // Graceful: queued (never admitted) requests are refused,
                // live ones run to completion.
                // Include requests still buffered in the inbox.
                while let Ok(envelope) = inbox.try_recv() {
                    match envelope {
                        Envelope::Submit(queued) => self.enqueue(queued),
                        Envelope::Wake => {}
                        control => self.handle_control(control),
                    }
                }
                while let Some(queued) = self.queue.pop_front() {
                    let _ = queued.events.try_send(Event::Error(InferError::Cancelled));
                }
            }
            if self.live.is_empty() && self.queue.is_empty() {
                if shutting_down {
                    return Ok(());
                }
                match inbox.recv() {
                    Ok(Envelope::Submit(queued)) => self.enqueue(queued),
                    Ok(Envelope::Wake) => {}
                    Ok(control) => self.handle_control(control),
                    Err(_) => return Ok(()),
                }
                continue;
            }
            // A failure has already been reported to every live request.
            let _ = self.pump();
        }
    }

    /// One scheduler iteration: remove cancelled sequences, admit, compose
    /// and execute one step, emit, remove finished sequences. Returns whether
    /// a step was executed.
    pub(crate) fn step_once(&mut self) -> Result<bool, InferError> {
        self.queue
            .retain(|queued| !queued.cancelled.load(AtomicOrdering::SeqCst));
        self.remove_cancelled()?;
        if !self.retiring.is_empty() {
            self.release_retired()?;
        }
        self.admit()?;
        self.advance_phases()?;
        if self.live.is_empty() {
            return Ok(false);
        }
        let (rows, kinds, total_tokens) = Self::compose(
            &self.live,
            &mut self.scratch,
            self.options.n_batch,
            self.options.mode,
            &mut self.decode_cursor,
            &mut self.prefill_turn,
        )?;
        if rows.is_empty() {
            return Ok(false);
        }
        if let Err(error) = self.backend.step(&rows, &mut self.out) {
            // A failed step may have made a prefix of the submitted tokens
            // resident: clear every touched slot before reporting, so no
            // token is ever replayed twice.
            let error = self.classify_step_error(error, total_tokens);
            self.rollback(&kinds);
            return Err(error);
        }
        for (index, kind) in kinds.into_iter().enumerate() {
            match kind {
                RowKind::Decode { group, member } => {
                    let produced = self.out.row(index);
                    self.emit_sampled(group, member, produced, index)?;
                }
                RowKind::Terminal { group, member } => {
                    let produced = self.out.row(index);
                    self.emit_sampled(group, member, produced, index)?;
                    let g = &mut self.live[group];
                    if let GroupPhase::Terminal { next } = &mut g.phase {
                        *next = (*next).max(member + 1);
                        if *next >= g.members.len() {
                            g.phase = GroupPhase::Decode;
                        }
                    }
                }
                RowKind::Prefill {
                    group,
                    end,
                    sampled_member,
                } => {
                    {
                        let g = &mut self.live[group];
                        if let GroupPhase::Prefill { pos } = &mut g.phase {
                            *pos = end;
                        }
                    }
                    if let Some(member) = sampled_member {
                        let produced = self.out.row(index);
                        self.emit_sampled(group, member, produced, index)?;
                    }
                }
            }
        }
        self.live
            .retain(|group| group.members.iter().any(|member| member.live));
        if !self.retiring.is_empty() {
            self.release_retired()?;
        }
        Ok(true)
    }

    /// Cancellation: a dropped stream removes the request at the next step.
    pub(crate) fn remove_cancelled(&mut self) -> Result<(), InferError> {
        for group in 0..self.live.len() {
            // Preserve a partially decoded shared prefix before returning its
            // cancelled leader's slot. The replacement is still empty here.
            let g = &mut self.live[group];
            if let GroupPhase::Prefill { pos } = g.phase
                && g.members[g.leader].cancelled.load(AtomicOrdering::SeqCst)
                && let Some(replacement) = g.members.iter().position(|member| {
                    member.live && !member.cancelled.load(AtomicOrdering::SeqCst)
                })
            {
                if pos > 0 {
                    self.backend.seq_cp(
                        g.members[g.leader].slot,
                        g.members[replacement].slot,
                        -1,
                        -1,
                    )?;
                }
                g.leader = replacement;
            }
            let cancelled: Vec<usize> = self.live[group]
                .members
                .iter()
                .enumerate()
                .filter(|(_, member)| member.live && member.cancelled.load(AtomicOrdering::SeqCst))
                .map(|(mi, _)| mi)
                .collect();
            for member in cancelled {
                self.finish_member(group, member, FinishReason::Cancelled)?;
            }
        }
        self.live
            .retain(|group| group.members.iter().any(|member| member.live));
        Ok(())
    }
}
