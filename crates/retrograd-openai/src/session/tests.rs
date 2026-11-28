//! Unit tests for the serving session, on the fake loader: weight identity
//! and adapter switches, the device lease and yields, idle release, stream
//! cancellation, and the decision-model paths.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use retrograd_core::Device;
use retrograd_decision::Json;
use retrograd_infer::{AdmissionMode, Event, FinishReason};

use super::*;
use crate::error::OpenAiError;
use crate::request::GenerationRequest;
use crate::testing::FakeLoader;

#[test]
fn two_specs_differing_only_in_expert_placement_do_not_share_a_base() {
    let base = spec(None);
    let host = WeightsSpec {
        experts: retrograd_core::ExpertPlacement {
            mode: retrograd_core::ExpertPlacementMode::Host,
            host_layers: 0,
            device_cache_bytes: 0,
        },
        ..base.clone()
    };
    assert!(!base.same_base(&host), "another placement = another engine");
    assert!(base.same_base(&base.clone()));
    let with_history = WeightsSpec {
        expert_history: Some(retrograd_infer::experts::ExpertHistoryOptions {
            dir: "state".into(),
            sample_every: std::num::NonZeroU32::MIN,
            repin_every: None,
        }),
        ..base.clone()
    };
    assert!(!base.same_base(&with_history));
    assert!(
        base.same_base(&spec(Some("a.gguf"))),
        "the adapter stays excluded"
    );
}

fn spec(adapter: Option<&str>) -> WeightsSpec {
    WeightsSpec {
        model: "base.gguf".into(),
        adapter: adapter.map(PathBuf::from),
        n_ctx: 512,
        device: Device::Cpu,
        n_seq_max: None,
        chat_template_variables: None,
        decision: DecisionOptions::default(),
        experts: Default::default(),
        expert_history: None,
    }
}

fn request() -> GenerationRequest {
    crate::chat::convert::prepare(
        serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap(),
    )
    .unwrap()
    .request
}

#[tokio::test]
async fn embeddings_select_the_base_and_restore_the_schedulers_adapter() {
    let (loader, shared) = FakeLoader::shared_endless("abc");
    let session = Session::new(
        Arc::new(loader),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    let mut prompt = request();
    prompt.sampling.max_new_tokens = 2;
    session
        .complete(spec(Some("a.gguf")), prompt.clone())
        .await
        .unwrap();
    assert_eq!(shared.lock().active_adapter.as_deref(), Some("a.gguf"));
    shared.lock().adapter_ops.clear();
    session
        .embed(spec(None), vec![EmbedItem::Tokens(vec![1, 2])])
        .await
        .unwrap();
    let ops = shared.lock().adapter_ops.clone();
    assert_eq!(
        ops,
        vec![
            ("activate".into(), None),
            ("activate".into(), Some("a.gguf".into()))
        ]
    );
    assert_eq!(shared.lock().active_adapter.as_deref(), Some("a.gguf"));
    session
        .complete(spec(Some("a.gguf")), prompt)
        .await
        .unwrap();
    assert_eq!(shared.lock().active_adapter.as_deref(), Some("a.gguf"));
}

fn decision_body() -> Json {
    serde_json::from_str(
        r#"{"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}"#,
    )
    .unwrap()
}

#[tokio::test]
async fn a_decision_applies_the_named_adapter_and_restores_the_previous_one() {
    let (loader, shared) = FakeLoader::shared_endless("abc");
    let session = Session::new(
        Arc::new(loader.decision()),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    // Loading a decision model clears no slot (it has no sequence memory)
    // and registers no adapter.
    session.preload(spec(None)).await.unwrap();
    assert!(shared.lock().removed.is_empty());
    assert!(shared.lock().adapter_ops.is_empty());

    let decision = session
        .decide(spec(Some("a.gguf")), decision_body())
        .await
        .unwrap();
    assert_eq!(decision.answers.len(), 1);
    let ops = shared.lock().adapter_ops.clone();
    assert_eq!(
        ops,
        vec![
            ("load".into(), Some("a.gguf".into())),
            ("activate".into(), Some("a.gguf".into())),
            ("activate".into(), None),
        ]
    );
    assert_eq!(shared.lock().active_adapter, None);

    // Registered once: the second decision only activates it.
    shared.lock().adapter_ops.clear();
    session
        .decide(spec(Some("a.gguf")), decision_body())
        .await
        .unwrap();
    assert_eq!(
        shared.lock().adapter_ops.clone(),
        vec![
            ("activate".into(), Some("a.gguf".into())),
            ("activate".into(), None),
        ]
    );

    // The base answers without any adapter operation.
    shared.lock().adapter_ops.clear();
    session.decide(spec(None), decision_body()).await.unwrap();
    assert!(shared.lock().adapter_ops.is_empty());
}

#[tokio::test]
async fn a_decision_body_is_validated_against_the_loaded_readout() {
    let session = Session::new(
        Arc::new(FakeLoader::default().decision()),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    let body: Json = serde_json::from_str(r#"{"questions": {}}"#).unwrap();
    let error = session.decide(spec(None), body).await.unwrap_err();
    assert_eq!(error.status, http::StatusCode::BAD_REQUEST);
    assert_eq!(error.message, "\"state\" must be provided");
}

/// A lease that can be taken away, and counts how often it was lent.
#[derive(Default)]
struct Switch {
    refuse: AtomicBool,
    lent: AtomicUsize,
}

impl DeviceLease for Switch {
    fn acquire(&self) -> Result<Lease, OpenAiError> {
        if self.refuse.load(Ordering::SeqCst) {
            return Err(OpenAiError::busy("device_busy", "held by a run", 30));
        }
        self.lent.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(()))
    }
}

#[tokio::test]
async fn the_same_weights_answer_without_a_reload_and_an_adapter_switch_does_not_reload_the_base()
 {
    let loader = FakeLoader::default();
    let session = Session::new(
        Arc::new(loader.clone()),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    session
        .complete(spec(Some("a.gguf")), request())
        .await
        .unwrap();
    session
        .complete(spec(Some("a.gguf")), request())
        .await
        .unwrap();
    assert_eq!(loader.loads(), 1, "the same checkpoint is not reloaded");
    // Another checkpoint of the same base: the adapter is registered, the
    // base is not rebuilt.
    session
        .complete(spec(Some("b.gguf")), request())
        .await
        .unwrap();
    assert_eq!(loader.loads(), 1, "an adapter change is not a base reload");
    session.complete(spec(None), request()).await.unwrap();
    assert_eq!(loader.loads(), 1, "the base model was already loaded");
    assert_eq!(
        session.loaded().map(|spec| spec.model),
        Some(PathBuf::from("base.gguf"))
    );
    let stats = session.stats().await.expect("a model is loaded");
    assert_eq!(stats.adapters.len(), 2, "both checkpoints stay registered");
}

#[tokio::test]
async fn a_refused_lease_is_the_answer_and_a_yield_gives_the_device_back() {
    let loader = FakeLoader::default();
    let lease = Arc::new(Switch::default());
    let session = Session::new(
        Arc::new(loader.clone()),
        lease.clone(),
        SessionOptions::default(),
    )
    .unwrap();
    session.complete(spec(None), request()).await.unwrap();
    assert_eq!(lease.lent.load(Ordering::SeqCst), 1);

    session.yield_device();
    // The yield lands between two envelopes; a request queued behind it
    // finds the model gone and asks the lease again.
    lease.refuse.store(true, Ordering::SeqCst);
    let deadline = Instant::now() + Duration::from_secs(5);
    while session.loaded().is_some() {
        assert!(Instant::now() < deadline, "the session never yielded");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let error = session.complete(spec(None), request()).await.err().unwrap();
    assert_eq!(error.code, Some("device_busy"));
    assert_eq!(loader.loads(), 1);
}

#[tokio::test]
async fn an_idle_model_is_released() {
    let session = Session::new(
        Arc::new(FakeLoader::default()),
        Arc::new(Unshared),
        SessionOptions {
            idle: Some(Duration::from_millis(20)),
            queue: 1,
            admission: AdmissionMode::Continuous,
        },
    )
    .unwrap();
    session.preload(spec(None)).await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while session.loaded().is_some() {
        assert!(Instant::now() < deadline, "the idle model was kept");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The answers read back through the session's streams are the rendered
/// reply, and stop at the budget.
#[tokio::test]
async fn answers_come_back_through_the_scheduler_streams() {
    let session = Session::new(
        Arc::new(FakeLoader::new("hello from retrograd")),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    let sampled = session
        .complete(spec(None), request())
        .await
        .unwrap()
        .pop()
        .expect("one choice");
    assert_eq!(sampled.text, "hello from retrograd");
    assert!(sampled.stopped_at_eog);
    // The reply plus the end-of-generation token.
    assert_eq!(sampled.completion_tokens, "hello from retrograd".len() + 1);

    let mut short = request();
    short.sampling.max_new_tokens = 5;
    let sampled = session
        .complete(spec(None), short)
        .await
        .unwrap()
        .pop()
        .expect("one choice");
    assert_eq!(sampled.text, "hello");
    assert!(!sampled.stopped_at_eog);
    assert_eq!(sampled.completion_tokens, 5);
}

/// Dropping an open stream - a client that went away - cancels the request:
/// the scheduler removes it at its next step and the slot goes back, long
/// before the endless answer would have finished.
#[tokio::test]
async fn dropping_an_open_stream_cancels_the_request_and_returns_its_slot() {
    let (loader, fake) = FakeLoader::shared_endless("x".repeat(64));
    let session = Session::new(
        Arc::new(loader),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    let mut endless = request();
    endless.sampling.max_new_tokens = 60_000;
    let job = session.open(spec(None), endless).await.unwrap();
    // Wait until the request is admitted and decoding. The stream is
    // drained while waiting, as a reading client would: a full bounded
    // stream backpressures the serving thread for up to the slow-client
    // timeout, and the stats answers this loop polls would time out
    // behind that backpressure instead of reporting the admission.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        while job.stream.try_recv().is_some() {}
        if session.stats().await.is_some_and(|stats| stats.live == 1) {
            break;
        }
        assert!(Instant::now() < deadline, "the request was never admitted");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(job.stream);
    // The slot is returned at the next step.
    let deadline = Instant::now() + Duration::from_secs(5);
    while fake.lock().removed.is_empty() {
        assert!(
            Instant::now() < deadline,
            "the cancelled request kept its slot"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while session.stats().await.is_some_and(|stats| stats.live != 0) {
        assert!(
            Instant::now() < deadline,
            "the scheduler still counts the request"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
#[tokio::test]
async fn changing_reasoning_budgets_drains_the_previous_request_and_restores_default() {
    let (loader, _) = FakeLoader::shared_endless("x");
    let session = Session::new(
        Arc::new(loader.clone()),
        Arc::new(Unshared),
        SessionOptions::default(),
    )
    .unwrap();
    let mut first = request();
    first.reasoning_budget = Some(0);
    first.sampling.max_new_tokens = 3;
    let job = session.open(spec(None), first).await.unwrap();
    let mut next = request();
    next.sampling.max_new_tokens = 1;
    session.complete(spec(None), next).await.unwrap();
    let changes = loader.budget_changes();
    assert_eq!(changes.len(), 2);
    assert_eq!(changes[0], (0, 0));
    assert_eq!(
        changes[1],
        (-1, 3),
        "the first request finished before its budget was replaced"
    );
    let events: Vec<_> = job.stream.collect();
    assert!(events.iter().any(|event| matches!(
        event,
        Event::End {
            reason: FinishReason::MaxTokens,
            ..
        }
    )));
}
