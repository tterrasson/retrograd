use super::super::JudgeGroup;
use super::super::judge::trajectory_group;
use super::super::prompts::read_prompts;
use super::temp_prompts;

/// A training line may carry a `rubric` - criteria for the judge - where it may
/// not carry an assistant turn. The two are not the same thing: one is a target
/// the policy would be trained on, the other is only ever read by the judge.
#[test]
fn a_training_prompt_carries_its_rubric_into_the_judged_group() {
    let (_tmp, path) = temp_prompts(
        "rubric",
        "{\"messages\":[{\"role\":\"system\",\"content\":\"concise\"},{\"role\":\"user\",\"content\":\"list the ports\"}],\"rubric\":\"expected: ss -tulpn\"}\n{\"messages\":[{\"role\":\"user\",\"content\":\"no rubric\"}],\"rubric\":\"   \"}\n",
    );
    let prompts = read_prompts(&path).unwrap();
    assert_eq!(prompts[0].rubric(), Some("expected: ss -tulpn"));
    // Blank is not a rubric: it would replace the run-wide one with nothing.
    assert_eq!(prompts[1].rubric(), None);

    let completions = ["ss -tulpn".to_string(), "netstat -tulpn".to_string()];
    let group = trajectory_group(&JudgeGroup {
        group_id: 3,
        prompt: &prompts[0],
        completions: &completions,
    })
    .unwrap();
    assert_eq!(group.group_id, 3);
    assert_eq!(group.trajectories.len(), 2);
    // The prompt is shared and the completion is what differs - which is what
    // lets the judge render the group's context once.
    let first = &group.trajectories[0];
    assert_eq!(first.messages.len(), 3);
    assert_eq!(first.messages[2].content, "ss -tulpn");
    assert_eq!(group.trajectories[1].messages[2].content, "netstat -tulpn");
    assert_eq!(
        first
            .metadata
            .get("rubric")
            .and_then(|value| value.as_str()),
        Some("expected: ss -tulpn")
    );
}
