//! Wave planning and the in-process transport over a fake model: batching
//! by concurrency, per-request errors, arity, and a group scored end to end.

use super::*;
use retrograd_agent_core::trajectory::{Message, Role, Trajectory};
use retrograd_judge::{JudgeStrategy, Score};

/// A model that answers every prompt with a canned verdict, recording what
/// it was asked. In `pairwise` mode it answers the two-way verdict format.
pub(super) struct FakeModel {
    pub(super) context: usize,
    pub(super) batch_seen: Vec<usize>,
    pub(super) prompts: Vec<String>,
    pub(super) fail_generate: bool,
    pub(super) pairwise: bool,
    /// Logprobs returned per target by `score_next_logprobs`.
    pub(super) label_logprobs: Vec<f32>,
    pub(super) scored: Vec<(usize, Vec<i32>)>,
    pub(super) retokenize_suffix: bool,
}

impl FakeModel {
    pub(super) fn new() -> Self {
        Self {
            context: 4096,
            batch_seen: Vec::new(),
            prompts: Vec::new(),
            fail_generate: false,
            pairwise: false,
            label_logprobs: vec![0.0, -1.0],
            scored: Vec::new(),
            retokenize_suffix: false,
        }
    }
}

impl JudgeModel for FakeModel {
    fn render_chat_text(&mut self, prompt: &str) -> Result<String> {
        self.prompts.push(prompt.to_owned());
        // Trailing space, so a label appended to the render is its own
        // whitespace-separated token - as the single-token check expects.
        Ok(format!("<chat>{prompt} "))
    }

    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        // One "token" per whitespace-separated word.
        let mut tokens = vec![0_i32; text.split_whitespace().count().max(1)];
        if self.retokenize_suffix && (text.ends_with("yes") || text.ends_with("no")) {
            tokens[0] = 1;
        }
        Ok(tokens)
    }

    fn generate(&mut self, sequences: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
        for (_, params) in sequences {
            assert!(params.temperature > 0.0);
            assert_eq!(
                params.top_k, 1,
                "the zero-temperature judge decodes greedily"
            );
        }
        self.batch_seen.push(sequences.len());
        if self.fail_generate {
            return Err(Error::runtime("the fake model refuses"));
        }
        Ok(sequences.iter().map(|_| vec![1_i32, 2, 3]).collect())
    }

    fn score_next_logprobs(&mut self, prompt: &[i32], targets: &[i32]) -> Result<Vec<f32>> {
        self.scored.push((prompt.len(), targets.to_vec()));
        Ok(self.label_logprobs.clone())
    }

    fn detokenize(&self, _tokens: &[i32]) -> Result<String> {
        if self.pairwise {
            Ok(r#"{"winner":"a","explanation":"first is better"}"#.to_owned())
        } else {
            Ok(r#"{"scores":[{"trajectory_id":0,"explanation":"e","score":0.8},{"trajectory_id":1,"explanation":"e","score":0.2}]}"#.to_owned())
        }
    }

    fn context_size(&self) -> Result<usize> {
        Ok(self.context)
    }
}

pub(super) fn group() -> TrajectoryGroup {
    let trajectory = |answer: &str| Trajectory {
        scenario_id: "s".into(),
        messages: vec![
            Message::text(Role::User, "question"),
            Message::text(Role::Assistant, answer),
        ],
        tokens: vec![1, 2],
        old_logprobs: vec![-1.0],
        train_mask: vec![false, true],
        steps: vec![],
        reward: None,
        truncated: false,
        metadata: Default::default(),
        provenance: None,
    };
    TrajectoryGroup {
        group_id: 1,
        scenario_id: "s".into(),
        trajectories: vec![trajectory("a"), trajectory("b")],
    }
}

pub(super) fn sampling() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        max_new_tokens: 64,
        seed: 7,
    }
}

fn ruler_config() -> RulerConfig {
    RulerConfig {
        base_url: String::new(),
        model: "local".into(),
        strategy: JudgeStrategy::Listwise,
        max_retries: 0,
        ..Default::default()
    }
}

#[test]
fn the_wave_is_batched_by_concurrency_and_refuses_what_does_not_fit() {
    // Five prompts of 10 tokens, budget 64, context 128: 10+64 fits, so
    // all five are feasible and packed 2 at a time.
    let prompts: Vec<std::result::Result<Vec<i32>, String>> = vec![Ok(vec![0_i32; 10]); 5];
    let plan = plan_wave(&prompts, 2, 128, 64);
    assert_eq!(plan.batches, vec![vec![0, 1], vec![2, 3], vec![4]]);
    assert!(plan.errors.is_empty());
    // A prompt that does not leave room for the budget is refused, not sent.
    let prompts: Vec<std::result::Result<Vec<i32>, String>> =
        vec![Ok(vec![0_i32; 100]), Ok(vec![0_i32; 10])];
    let plan = plan_wave(&prompts, 4, 128, 64);
    assert_eq!(plan.batches, vec![vec![1]]);
    assert_eq!(plan.errors.len(), 1);
    assert!(plan.errors[0].1.contains("exceeds"), "{:?}", plan.errors[0]);
    // A failed render is reported per request.
    let prompts: Vec<std::result::Result<Vec<i32>, String>> =
        vec![Err("template failed".to_owned()), Ok(vec![1])];
    let plan = plan_wave(&prompts, 4, 128, 64);
    assert_eq!(plan.batches, vec![vec![1]]);
    assert!(plan.errors[0].1.contains("template failed"));
    // An empty render is refused too.
    let prompts: Vec<std::result::Result<Vec<i32>, String>> = vec![Ok(Vec::new())];
    let plan = plan_wave(&prompts, 4, 128, 64);
    assert!(plan.batches.is_empty());
    assert_eq!(plan.errors.len(), 1);
}

#[test]
fn the_transport_scores_a_group_end_to_end_through_the_model() {
    let judge = RulerJudge::new(ruler_config()).unwrap();
    let mut model = FakeModel::new();
    let requests = vec![JudgeRequest::structured(
        "judge this".to_owned(),
        serde_json::json!({"type": "object"}),
        "ruler_scores",
        Some(0.0),
    )];
    let replies = {
        let mut transport = LocalJudgeTransport::new(&mut model, sampling(), 64, 4);
        transport.complete(&requests)
    };
    assert_eq!(replies.len(), 1);
    let content = replies[0].as_ref().expect("a reply").content.clone();
    assert!(content.contains("\"score\":0.8"), "{content}");
    // The model saw the prompt once, in one batch of one.
    assert_eq!(model.prompts.len(), 1);
    assert!(model.prompts[0].contains("judge this"));
    assert_eq!(model.batch_seen, vec![1]);
    // And the protocol parses the reply into scores.
    let scores = judge
        .score_group_via(
            &mut LocalJudgeTransport::new(&mut model, sampling(), 64, 4),
            &group(),
        )
        .unwrap();
    assert_eq!(scores.len(), 2);
    assert!(matches!(scores[0], Score { value, .. } if (value - 0.8).abs() < 1e-6));
}

#[test]
fn a_generation_failure_is_a_per_request_error_not_a_panic() {
    let mut model = FakeModel::new();
    model.fail_generate = true;
    let requests = vec![JudgeRequest::structured(
        "judge this".to_owned(),
        serde_json::json!({}),
        "ruler_scores",
        None,
    )];
    let replies = LocalJudgeTransport::new(&mut model, sampling(), 64, 4).complete(&requests);
    assert!(replies[0].is_err());
    assert!(
        replies[0]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("refuses"),
        "{:?}",
        replies[0]
    );
}

#[test]
fn a_model_must_return_exactly_one_row_per_request() {
    struct WrongArityModel {
        rows: usize,
    }
    impl JudgeModel for WrongArityModel {
        fn render_chat_text(&mut self, _: &str) -> Result<String> {
            Ok("x ".to_owned())
        }
        fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
            Ok(vec![0_i32; text.split_whitespace().count().max(1)])
        }
        fn generate(&mut self, _: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
            Ok(vec![vec![1]; self.rows])
        }
        fn score_next_logprobs(&mut self, _: &[i32], _: &[i32]) -> Result<Vec<f32>> {
            Ok(vec![0.0])
        }
        fn detokenize(&self, _: &[i32]) -> Result<String> {
            Ok("{}".into())
        }
        fn context_size(&self) -> Result<usize> {
            Ok(128)
        }
    }
    let request = JudgeRequest::structured("judge".into(), serde_json::json!({}), "score", None);
    for rows in [0, 2] {
        let mut model = WrongArityModel { rows };
        let replies = LocalJudgeTransport::new(&mut model, sampling(), 64, 1)
            .complete(std::slice::from_ref(&request));
        assert_eq!(replies.len(), 1);
        assert!(
            matches!(replies[0], Err(JudgeTransportError::Arity { requested: 1, returned }) if returned == rows)
        );
    }
}

#[test]
fn a_wave_never_sends_more_sequences_than_the_concurrency() {
    let judge = RulerJudge::new(RulerConfig {
        strategy: JudgeStrategy::Pairwise {
            max_pairs: None,
            both_orders: false,
            aggregation: retrograd_judge::Aggregation::WinRate,
        },
        ..ruler_config()
    })
    .unwrap();
    let mut model = FakeModel::new();
    model.pairwise = true;
    // Three trajectories -> ring of three pairs -> one wave of three
    // requests, packed 2 at a time.
    let group = TrajectoryGroup {
        group_id: 1,
        scenario_id: "s".into(),
        trajectories: (0..3)
            .map(|index| {
                let mut trajectory = group().trajectories[0].clone();
                trajectory.messages[1] = Message::text(Role::Assistant, format!("answer-{index}"));
                trajectory
            })
            .collect(),
    };
    let scores = judge
        .score_group_via(
            &mut LocalJudgeTransport::new(&mut model, sampling(), 64, 2),
            &group,
        )
        .unwrap();
    assert_eq!(scores.len(), 3);
    assert!(
        model.batch_seen.iter().all(|&batch| batch <= 2),
        "a batch exceeded the concurrency: {:?}",
        model.batch_seen
    );
    assert_eq!(model.batch_seen.iter().sum::<usize>(), 3);
}
