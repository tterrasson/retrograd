use super::super::*;
use super::{FakeTransport, group, local_config, reply};
use retrograd_spec::judge::Aggregation;

#[test]
fn pairwise_runs_its_whole_schedule_through_one_transport() {
    let mut config = local_config();
    config.strategy = JudgeStrategy::Pairwise {
        max_pairs: None,
        both_orders: false,
        aggregation: Aggregation::WinRate,
    };
    let judge = RulerJudge::new(config).unwrap();
    let mut transport = FakeTransport::new(vec![
        reply(r#"{"winner":"a","explanation":"0>1"}"#),
        reply(r#"{"winner":"a","explanation":"1>2"}"#),
        reply(r#"{"winner":"b","explanation":"2>0"}"#),
    ]);
    let scores = judge
        .score_group_via(&mut transport, &group(&["alpha", "beta", "gamma"]))
        .unwrap();
    // Ring (0,1), (1,2), (2,0): 0 won both its matches, 1 won one of two,
    // 2 lost both.
    assert_eq!(scores[0].value, 1.0);
    assert_eq!(scores[1].value, 0.5);
    assert_eq!(scores[2].value, 0.0);
    assert_eq!(transport.prompts.len(), 3);
    assert_eq!(judge.stats().requests, 3);
}
