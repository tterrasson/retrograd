//! The `pointwise_logprob` mode: label tokenization in the template's
//! context, the single-token refusal, and the label preflight.

use super::tests::{FakeModel, group, sampling};
use super::*;
use retrograd_judge::{JudgeStrategy, ScoreRequest};

fn score_requests() -> Vec<ScoreRequest> {
    vec![ScoreRequest {
        prompt: "judge this".to_owned(),
        targets: retrograd_judge::POINTWISE_LABELS
            .iter()
            .map(|label| label.to_string())
            .collect(),
    }]
}

#[test]
fn scoring_tokenizes_each_label_in_the_template_context() {
    let mut model = FakeModel::new();
    let replies = LocalJudgeTransport::new(&mut model, sampling(), 64, 4).score(&score_requests());
    assert_eq!(replies.len(), 1);
    let logprobs = replies[0].as_ref().expect("a scoring reply").clone();
    assert_eq!(logprobs, vec![0.0, -1.0]);
    // One branched call per request, with the two label ids as targets.
    assert_eq!(model.scored.len(), 1);
    assert_eq!(model.scored[0].1.len(), 2);
}

#[test]
fn a_label_must_preserve_the_tokenized_prompt_prefix() {
    let mut model = FakeModel::new();
    model.retokenize_suffix = true;
    assert!(verify_pointwise_labels(&mut model).is_err());
    let replies = LocalJudgeTransport::new(&mut model, sampling(), 64, 4).score(&score_requests());
    assert!(replies[0].is_err());
    assert!(model.scored.is_empty());
}

#[test]
fn a_multi_token_label_is_refused_not_truncated() {
    let mut model = FakeModel::new();
    let requests = vec![ScoreRequest {
        prompt: "judge this".to_owned(),
        targets: vec!["yes".to_owned(), "no way".to_owned()],
    }];
    let replies = LocalJudgeTransport::new(&mut model, sampling(), 64, 4).score(&requests);
    let error = replies[0].as_ref().unwrap_err().to_string();
    assert!(error.contains("not a single token"), "{error}");
    assert!(error.contains("no way"), "{error}");
    assert!(model.scored.is_empty());
}

#[test]
fn the_label_preflight_refuses_a_multi_token_label() {
    let mut model = FakeModel::new();
    assert!(verify_pointwise_labels(&mut model).is_ok());
    // A model whose template glues the label onto the previous token.
    struct GluedModel;
    impl JudgeModel for GluedModel {
        fn render_chat_text(&mut self, _: &str) -> Result<String> {
            Ok("ping".to_owned())
        }
        fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
            // One token for the whole text: any appended label merges.
            Ok(vec![0_i32; text.split_whitespace().count().max(1)])
        }
        fn generate(&mut self, _: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
            Ok(Vec::new())
        }
        fn score_next_logprobs(&mut self, _: &[i32], _: &[i32]) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn detokenize(&self, _: &[i32]) -> Result<String> {
            Ok(String::new())
        }
        fn context_size(&self) -> Result<usize> {
            Ok(128)
        }
    }
    // "ping" is one token, "pingyes" is still one token: not +1.
    let error = verify_pointwise_labels(&mut GluedModel).unwrap_err();
    assert!(error.to_string().contains("not a single token"), "{error}");
}

#[test]
fn pointwise_scores_a_group_end_to_end_through_the_model() {
    let judge = RulerJudge::with_cache(
        RulerConfig {
            strategy: JudgeStrategy::PointwiseLogprob,
            max_retries: 0,
            ..Default::default()
        },
        JudgeCacheMode::Memory,
        "local-test".into(),
    )
    .unwrap();
    let mut model = FakeModel::new();
    // log(1) vs log(e^-1): P(yes) = 1/(1+e^-1) ~ 0.731
    model.label_logprobs = vec![0.0, -1.0];
    let scores = judge
        .score_group_via(
            &mut LocalJudgeTransport::new(&mut model, sampling(), 64, 4),
            &group(),
        )
        .unwrap();
    assert_eq!(scores.len(), 2);
    let expected = 1.0 / (1.0 + (-1.0_f32).exp());
    for score in &scores {
        assert!((score.value - expected).abs() < 1e-6, "{}", score.value);
        assert!(score.valid);
        assert!(
            score
                .explanation
                .as_ref()
                .is_some_and(|e| e.contains("P(yes)"))
        );
    }
    // One scoring request per trajectory.
    assert_eq!(model.scored.len(), 2);
}
