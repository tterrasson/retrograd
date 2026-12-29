//! Unit tests for the scheduler, on the fake backend: admission waves and
//! FIFO fairness, cancellation paths, slot return and reuse, and the typed
//! capacity error of a failed step.

use super::*;
use crate::{EventStream, FakeBackend, Poll, fake_sampling, fake_sampling_v2};
use std::sync::mpsc;

fn scheduler(n_batch: usize) -> Scheduler<FakeBackend> {
    let backend = FakeBackend::new(4, 32, 128, 100, 99, vec!["x".into(); 100]);
    let mut scheduler = Scheduler::new(
        backend,
        SchedulerOptions {
            mode: AdmissionMode::Continuous,
            n_batch,
            slow_client_timeout: Duration::ZERO,
            // These tests exercise scheduling, not the prefix cache: keep
            // every finished slot released.
            prefix_cache: false,
            ..SchedulerOptions::default()
        },
    );
    scheduler.n_slots = 4;
    scheduler
}

fn enqueue<B: DecodeBackend>(scheduler: &mut Scheduler<B>, request: Request) -> EventStream {
    let (events, rx) = mpsc::sync_channel(256);
    let cancelled = Arc::new(AtomicBool::new(false));
    scheduler.enqueue(Queued {
        request,
        events,
        cancelled: cancelled.clone(),
        permit: None,
    });
    EventStream::new(rx, cancelled)
}

fn drain(scheduler: &mut Scheduler<FakeBackend>) {
    for _ in 0..200 {
        if scheduler.live.is_empty() && scheduler.queue.is_empty() {
            assert_eq!(scheduler.backend.memory().unwrap().cells_used, 0);
            return;
        }
        scheduler.step_once().unwrap();
    }
    panic!("scheduler did not finish");
}

fn finished(stream: &EventStream, tokens: usize) {
    let mut count = 0;
    let mut ended = false;
    loop {
        match stream.poll() {
            Poll::Ready(Event::Token(_)) => count += 1,
            Poll::Ready(Event::End {
                reason: FinishReason::MaxTokens,
                ..
            }) => ended = true,
            Poll::Closed => break,
            other => panic!("unexpected stream state: {other:?}"),
        }
    }
    assert_eq!(count, tokens);
    assert!(ended);
}

struct FailAfterDecode {
    inner: FakeBackend,
    fail_next: bool,
    fail_position: bool,
    freed: usize,
}

impl DecodeBackend for FailAfterDecode {
    fn step(&mut self, rows: &[StepRow<'_>], out: &mut StepOutput) -> Result<(), InferError> {
        self.inner.step(rows, out)?;
        if self.fail_next {
            self.fail_next = false;
            return Err(
                retrograd_engine::EngineError::Runtime("partial decode failure".into()).into(),
            );
        }
        Ok(())
    }
    fn seq_rm(&mut self, slot: i32, p0: i32, p1: i32) -> Result<(), InferError> {
        self.inner.seq_rm(slot, p0, p1)
    }
    fn seq_cp(&mut self, src: i32, dst: i32, p0: i32, p1: i32) -> Result<(), InferError> {
        self.inner.seq_cp(src, dst, p0, p1)
    }
    fn seq_pos(&self, slot: i32) -> Result<(i32, i32), InferError> {
        if self.fail_position {
            return Err(InferError::Failed("position unavailable".into()));
        }
        self.inner.seq_pos(slot)
    }
    fn seq_save_len(&self, slot: i32, flags: u32) -> Result<usize, InferError> {
        self.inner.seq_save_len(slot, flags)
    }
    fn seq_save_into(
        &mut self,
        slot: i32,
        flags: u32,
        buffer: &mut [u8],
    ) -> Result<usize, InferError> {
        self.inner.seq_save_into(slot, flags, buffer)
    }
    fn seq_load(&mut self, slot: i32, flags: u32, data: &[u8]) -> Result<usize, InferError> {
        self.inner.seq_load(slot, flags, data)
    }
    fn kv_unified(&self) -> Result<bool, InferError> {
        self.inner.kv_unified()
    }
    fn weights_version(&self) -> Result<u64, InferError> {
        self.inner.weights_version()
    }
    fn model_fingerprint(&self) -> Result<u64, InferError> {
        self.inner.model_fingerprint()
    }
    fn is_hybrid(&self) -> Result<bool, InferError> {
        self.inner.is_hybrid()
    }
    fn memory(&self) -> Result<retrograd_engine::EngineMemory, InferError> {
        self.inner.memory()
    }
    fn request_free(&mut self, request: i32) -> Result<(), InferError> {
        self.freed += 1;
        self.inner.request_free(request)
    }
    fn is_eog_token(&self, token: i32) -> Result<bool, InferError> {
        self.inner.is_eog_token(token)
    }
    fn detokenize_bytes(
        &self,
        tokens: &[i32],
        unparse_special: bool,
    ) -> Result<Vec<u8>, InferError> {
        self.inner.detokenize_bytes(tokens, unparse_special)
    }
    fn context_size(&self) -> Result<u32, InferError> {
        self.inner.context_size()
    }
    fn vocab_size(&self) -> Result<u32, InferError> {
        self.inner.vocab_size()
    }
}

#[test]
fn a_failed_position_query_still_frees_the_completed_request_and_slot() {
    let backend = FailAfterDecode {
        inner: FakeBackend::new(1, 32, 32, 100, 99, vec!["x".into(); 100]),
        fail_next: false,
        fail_position: true,
        freed: 0,
    };
    let mut scheduler = Scheduler::new(
        backend,
        SchedulerOptions {
            prefix_cache: true,
            ..SchedulerOptions::default()
        },
    );
    let stream = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(1, 1)),
    );
    assert!(matches!(scheduler.pump(), Err(InferError::Failed(_))));
    assert_eq!(scheduler.backend.memory().unwrap().cells_used, 0);
    assert_eq!(scheduler.backend.freed, 1);
    finished(&stream, 1);
}

#[test]
fn partial_step_failure_keeps_capacity_typed_and_clears_kv_before_reuse() {
    let backend = FailAfterDecode {
        inner: FakeBackend::new(1, 32, 3, 100, 99, vec!["x".into(); 100]),
        fail_next: true,
        fail_position: false,
        freed: 0,
    };
    let mut scheduler = Scheduler::new(backend, SchedulerOptions::default());
    let stream = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(1, 1)),
    );
    let error = scheduler.step_once().unwrap_err();
    assert!(matches!(
        error,
        InferError::KvFull {
            needed: 2,
            available: 1
        }
    ));
    scheduler.fail_all(&error);
    assert_eq!(scheduler.backend.memory().unwrap().cells_used, 0);
    assert!(matches!(
        stream.collect::<Vec<_>>().as_slice(),
        [Event::Error(InferError::KvFull { .. })]
    ));
    let stream = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(2, 1)),
    );
    scheduler.step_once().unwrap();
    finished(&stream, 1);
    assert_eq!(scheduler.backend.memory().unwrap().cells_used, 0);
}

#[test]
fn a_finished_member_closes_its_stream_and_returns_its_slot_before_its_group_ends() {
    let mut scheduler = scheduler(8);
    scheduler.options.mode = AdmissionMode::Lockstep;
    let short = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(1, 1)),
    );
    let long = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(2, 6)),
    );
    scheduler.step_once().unwrap(); // Shared prefix.
    scheduler.step_once().unwrap(); // Both terminal tokens.
    finished(&short, 1);
    scheduler.options.mode = AdmissionMode::Continuous;
    let mut request = Request::single(vec![3], fake_sampling(3, 1));
    request.sampling = vec![fake_sampling_v2(3, 1); 3];
    let next = enqueue(&mut scheduler, request);
    scheduler.step_once().unwrap();
    assert!(
        scheduler.queue.is_empty(),
        "all three returned/free slots can be reused"
    );
    drain(&mut scheduler);
    finished(&long, 6);
    assert_eq!(
        next.filter(|event| matches!(event, Event::End { .. }))
            .count(),
        3
    );
}

#[test]
fn cancelling_the_prefill_leader_preserves_the_shared_prefix() {
    let mut scheduler = scheduler(1);
    scheduler.options.mode = AdmissionMode::Lockstep;
    let first = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2, 3, 4], fake_sampling(1, 3)),
    );
    let second = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2, 3, 4], fake_sampling(2, 3)),
    );
    scheduler.step_once().unwrap();
    drop(first);
    drain(&mut scheduler);
    finished(&second, 3);
}

#[test]
fn cancelling_an_unsampled_terminal_member_never_decodes_its_returned_slot() {
    let mut scheduler = scheduler(1);
    scheduler.options.mode = AdmissionMode::Lockstep;
    let first = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(1, 3)),
    );
    let second = enqueue(
        &mut scheduler,
        Request::single(vec![1, 2], fake_sampling(2, 3)),
    );
    scheduler.step_once().unwrap();
    scheduler.step_once().unwrap();
    drop(second);
    drain(&mut scheduler);
    finished(&first, 3);
    assert_eq!(scheduler.backend.request_order.len(), 1);
}

#[test]
fn single_token_prompts_and_more_members_than_batch_tokens_make_progress() {
    let mut scheduler = scheduler(1);
    let mut request = Request::single(vec![1], fake_sampling(1, 3));
    request.sampling = vec![fake_sampling_v2(1, 3); 3];
    let stream = enqueue(&mut scheduler, request);
    drain(&mut scheduler);
    let events: Vec<_> = stream.collect();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Token(_)))
            .count(),
        9
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::End { .. }))
            .count(),
        3
    );
    assert!(
        scheduler.backend.copies.is_empty(),
        "there is no shared prefix to copy"
    );
}

#[test]
fn prefills_progress_while_a_decode_uses_the_entire_batch() {
    let mut scheduler = scheduler(1);
    let first = enqueue(
        &mut scheduler,
        Request::single(vec![1], fake_sampling(1, 20)),
    );
    scheduler.step_once().unwrap();
    let second = enqueue(
        &mut scheduler,
        Request::single(vec![2, 3], fake_sampling(2, 2)),
    );
    for _ in 0..8 {
        scheduler.step_once().unwrap();
    }
    finished(&second, 2);
    assert!(
        scheduler
            .live
            .iter()
            .flat_map(|group| &group.members)
            .any(|member| member.live)
    );
    drain(&mut scheduler);
    finished(&first, 20);
}

#[test]
fn smaller_arrivals_cannot_overtake_a_request_waiting_for_multiple_slots() {
    let mut scheduler = scheduler(4);
    let first = enqueue(
        &mut scheduler,
        Request::single(vec![1], fake_sampling(1, 8)),
    );
    scheduler.step_once().unwrap();
    let mut request = Request::single(vec![2], fake_sampling(2, 2));
    request.sampling = vec![fake_sampling_v2(2, 2); 4];
    let large = enqueue(&mut scheduler, request);
    let small = enqueue(
        &mut scheduler,
        Request::single(vec![3], fake_sampling(3, 1)),
    );
    scheduler.step_once().unwrap();
    assert_eq!(
        scheduler.queue.len(),
        2,
        "the smaller arrival waits its turn"
    );
    drain(&mut scheduler);
    finished(&first, 8);
    assert_eq!(
        large
            .filter(|event| matches!(event, Event::End { .. }))
            .count(),
        4
    );
    finished(&small, 1);
}

#[test]
fn a_cancelled_queued_request_never_reaches_the_backend() {
    let mut scheduler = scheduler(4);
    let stream = enqueue(
        &mut scheduler,
        Request::single(vec![1], fake_sampling(1, 3)),
    );
    drop(stream);
    scheduler.step_once().unwrap();
    assert!(scheduler.backend.steps.is_empty());
}
