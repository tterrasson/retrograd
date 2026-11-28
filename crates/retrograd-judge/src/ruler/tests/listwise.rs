use super::super::*;
use super::{FakeTransport, TransportResult, group, local_config, reply, scores_json};

#[test]
fn a_group_is_scored_through_any_transport_render_transport_parse() {
    let judge = RulerJudge::new(RulerConfig {
        timeout_secs: 0,
        max_concurrency: 0,
        ..local_config()
    })
    .unwrap();
    let mut transport = FakeTransport::new(vec![reply(&scores_json(&[
        (0, "ok", 0.75),
        (1, "ok", 0.25),
    ]))]);
    let scores = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    assert_eq!(scores[0].value, 0.75);
    assert_eq!(scores[1].value, 0.25);
    // The transport saw the prompt with the schema stated in the text.
    assert_eq!(transport.prompts.len(), 1);
    assert!(transport.prompts[0].contains("Answer with a single JSON object"));
    assert!(transport.prompts[0].contains("\"scores\""));
    assert_eq!(judge.stats().requests, 1);
}

#[test]
fn a_malformed_reply_is_retried_with_a_degraded_format_then_accepted() {
    let mut config = local_config();
    config.max_retries = 1;
    let judge = RulerJudge::new(config).unwrap();
    let mut transport = FakeTransport::new(vec![
        reply("not JSON"),
        reply(&scores_json(&[(0, "ok", 0.4), (1, "ok", 0.6)])),
    ]);
    let scores = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap();
    assert_eq!(scores[1].value, 0.6);
    assert_eq!(judge.stats().retries, 1);
    assert_eq!(judge.stats().requests, 1);
    // The retry asked for the widest format instead of a strict schema.
    assert!(transport.prompts[1].contains("Answer with a single JSON object"));
}

#[test]
fn a_transport_error_is_a_retryable_request_failure() {
    let mut config = local_config();
    config.max_retries = 0;
    let judge = RulerJudge::new(config).unwrap();
    let mut transport = FakeTransport::new(vec![Err(JudgeTransportError::Failed("boom".into()))]);
    let error = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap_err();
    assert!(error.to_string().contains("boom"), "{error}");
}

#[test]
fn a_transport_that_returns_the_wrong_arity_fails_the_wave() {
    struct ShortTransport;
    impl JudgeTransport for ShortTransport {
        fn complete(&mut self, requests: &[JudgeRequest]) -> Vec<TransportResult> {
            (0..requests.len().saturating_sub(1))
                .map(|_| reply("{}"))
                .collect()
        }
    }
    let judge = RulerJudge::new(local_config()).unwrap();
    let mut transport = ShortTransport;
    let error = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap_err();
    assert!(error.to_string().contains("replies for"), "{error}");
}
