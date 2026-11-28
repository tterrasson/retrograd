use super::super::*;
use super::{FakeTransport, TransportResult, group, local_config};

#[test]
fn pointwise_logprob_scores_each_member_from_the_transports_logprobs() {
    use crate::transport::ScoreRequest;
    /// A scoring transport: fixed logprobs per request, recording prompts.
    struct ScoringTransport {
        logprobs: Vec<Vec<f32>>,
        prompts: Vec<String>,
    }
    impl JudgeTransport for ScoringTransport {
        fn complete(&mut self, _: &[JudgeRequest]) -> Vec<TransportResult> {
            panic!("pointwise never generates")
        }
        fn score(
            &mut self,
            requests: &[ScoreRequest],
        ) -> Vec<std::result::Result<Vec<f32>, JudgeTransportError>> {
            for request in requests {
                assert_eq!(request.targets, ["yes", "no"]);
                self.prompts.push(request.prompt.clone());
            }
            requests
                .iter()
                .map(|_| Ok(self.logprobs.pop().expect("one logprob vector per request")))
                .collect()
        }
    }
    let judge = RulerJudge::new(RulerConfig {
        strategy: JudgeStrategy::PointwiseLogprob,
        max_retries: 0,
        ..local_config()
    })
    .unwrap();
    // log(4) vs log(1) -> 0.8 for the first member, the reverse for the second.
    let mut transport = ScoringTransport {
        logprobs: vec![vec![0.0, 4.0_f32.ln()], vec![4.0_f32.ln(), 0.0]],
        prompts: Vec::new(),
    };
    let scores = judge
        .score_group_via(&mut transport, &group(&["good", "bad"]))
        .unwrap();
    assert_eq!(scores.len(), 2);
    assert!((scores[0].value - 0.8).abs() < 1e-6, "{}", scores[0].value);
    assert!((scores[1].value - 0.2).abs() < 1e-6, "{}", scores[1].value);
    assert!(scores[0].valid && scores[1].valid);
    // One scoring request per trajectory, each carrying the fixed question.
    assert_eq!(transport.prompts.len(), 2);
    assert!(transport.prompts[0].contains("Is this answer correct? Answer yes or no."));
    assert!(transport.prompts[0].contains("good"));
    assert!(!transport.prompts[0].contains("bad"));
    assert_eq!(judge.stats().requests, 2);
}

#[test]
fn pointwise_logprob_fails_the_group_when_the_transport_cannot_score() {
    let judge = RulerJudge::new(RulerConfig {
        strategy: JudgeStrategy::PointwiseLogprob,
        max_retries: 0,
        ..local_config()
    })
    .unwrap();
    // FakeTransport does not override `score`: the default refuses, which
    // is what an HTTP endpoint would do.
    let mut transport = FakeTransport::new(vec![]);
    let error = judge
        .score_group_via(&mut transport, &group(&["a", "b"]))
        .unwrap_err();
    assert!(error.to_string().contains("in-process"), "{error}");
}
