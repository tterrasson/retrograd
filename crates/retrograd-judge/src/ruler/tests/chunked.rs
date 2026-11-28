use super::super::*;
use super::{FakeTransport, local_config, reply, scores_json, trajectory};
use crate::render::compact::CompactionConfig;
use retrograd_agent_core::trajectory::{Message, Role};

#[test]
fn compaction_goes_through_the_same_transport_not_a_hidden_call() {
    let mut config = local_config();
    config.compaction = Some(CompactionConfig {
        trigger_chars: 500,
        target_chars: 200,
        keep_last: 2,
    });
    let judge = RulerJudge::new(config).unwrap();
    let long = |answer: &str| {
        let mut trajectory = trajectory(answer);
        for turn in 0..8 {
            trajectory.messages.push(Message::text(
                Role::Assistant,
                format!("middle-{turn} {}", "y".repeat(200)),
            ));
        }
        trajectory
            .messages
            .push(Message::text(Role::Assistant, "done"));
        trajectory
    };
    let group = TrajectoryGroup {
        group_id: 1,
        scenario_id: "s".into(),
        trajectories: vec![long("a"), long("b")],
    };
    let mut transport = FakeTransport::new(vec![
        reply(r#"{"summary":"they poked at it"}"#),
        reply(r#"{"summary":"they poked at it"}"#),
        reply(&scores_json(&[(0, "ok", 0.4), (1, "ok", 0.6)])),
    ]);
    let scores = judge.score_group_via(&mut transport, &group).unwrap();
    assert_eq!(scores.len(), 2);
    // Two summary requests - one wave - then the verdict: all through the
    // one transport, and the summaries at temperature 0.
    assert_eq!(transport.prompts.len(), 3);
    assert!(transport.prompts[0].contains("Summarise the middle"));
    assert!(judge.stats().compacted_fraction > 0.0);
}
