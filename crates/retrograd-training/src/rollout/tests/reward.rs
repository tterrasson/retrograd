use super::super::reward::*;
use super::shell;
use retrograd_core::{RewardMode, RewardProtocol};

#[test]
fn evenly_spaced_subset_keeps_ends_and_spread() {
    let values: Vec<usize> = (0..45).collect();
    let subset = evenly_spaced_subset(values.clone(), 5);
    assert_eq!(subset, vec![0, 11, 22, 33, 44]);
    assert_eq!(evenly_spaced_subset(values.clone(), 45), values);
    assert_eq!(evenly_spaced_subset(values.clone(), 100), values);
    assert_eq!(evenly_spaced_subset(values.clone(), 1), vec![0]);
    assert_eq!(evenly_spaced_subset(values, 0), (0..45).collect::<Vec<_>>());
    assert_eq!(
        evenly_spaced_subset(Vec::<usize>::new(), 3),
        Vec::<usize>::new()
    );
}
/// A reward worker in the shape the persistent mode asks for: the handshake,
/// then `body`. `sh` flushes on every `printf`, which is exactly what the
/// protocol requires of a worker in any language.
fn reward_worker_with_setup(setup: &str, body: &str) -> retrograd_judge::RewardProcess {
    let command = shell(&format!(
        r#"IFS= read -r hello || exit 1
printf '{{"protocol":"{}"}}\n'
reply() {{
  value=$(printf '%s\n' "$1" | sed 's/}}$//')
  printf '%s,"_retrograd_batch":%s,"_retrograd_index":%s}}\n' "$value" "$batch" "$index"
}}
{setup}
while IFS= read -r line; do
  case "$line" in
    *'"_retrograd_batch_end"'*) printf '%s\n' "$line";;
    *)
      batch=$(printf '%s\n' "$line" | sed -n 's/.*"_retrograd_batch":\([0-9][0-9]*\).*/\1/p')
      index=$(printf '%s\n' "$line" | sed -n 's/.*"_retrograd_index":\([0-9][0-9]*\).*/\1/p')
      {body}
      ;;
  esac
done"#,
        retrograd_judge::REWARD_PROTOCOL_VERSION,
    ));
    reward_process(&command, RewardProtocol::default()).unwrap()
}

fn reward_worker(body: &str) -> retrograd_judge::RewardProcess {
    reward_worker_with_setup("", body)
}

/// The same worker, one batch, no handshake - what `reward_mode = "oneshot"`
/// spells and what every reward command spoke before the persistent mode.
fn one_shot_reward(body: &str) -> retrograd_judge::RewardProcess {
    reward_process(
        &shell(body),
        RewardProtocol {
            mode: RewardMode::OneShot,
            ..RewardProtocol::default()
        },
    )
    .unwrap()
}

#[test]
fn reward_command_round_trips_one_finite_score_per_rollout() {
    let mut process = reward_worker(r#"reply '{"reward":1.5}'"#);
    assert_eq!(
        score(&mut process, [("p1", "c1"), ("p2", "c2")]).unwrap(),
        [1.5, 1.5]
    );
    // The second batch is the point of the persistent mode: same process, same
    // contract, and the count is per call rather than per run.
    assert_eq!(score(&mut process, [("p3", "c3")]).unwrap(), [1.5]);

    let mut one_shot =
        one_shot_reward(r#"while IFS= read -r line; do printf '{"reward":1.5}\n'; done"#);
    assert_eq!(
        score(&mut one_shot, [("p1", "c1"), ("p2", "c2")]).unwrap(),
        [1.5, 1.5]
    );
}

#[test]
fn evaluation_reward_request_includes_the_optional_reference() {
    let mut process = reward_worker(
        r#"case "$line" in *'"reference":"4"'*) reply '{"reward":2.0}';; *) exit 9;; esac"#,
    );
    let rewards = rows_with_references(&mut process, [("2+2", "3", Some("4"))]).unwrap();
    assert_eq!(rewards[0].reward, 2.0);
}

/// `judge_weight` is how a reward process says how much of a verdict this one
/// completion should carry. Only the GRPO path has a verdict to weigh, so the
/// scalar path refuses the field instead of dropping it silently.
#[test]
fn a_judge_weight_reaches_the_grpo_path_and_stops_the_others() {
    let mut process = reward_worker(r#"reply '{"reward":0.5,"judge_weight":0.3}'"#);
    let rows = score_rows(&mut process, [("p", "c")]).unwrap();
    assert_eq!(rows[0].reward, 0.5);
    assert_eq!(rows[0].judge_weight, Some(0.3));

    let error = score(&mut process, [("p", "c")]).unwrap_err();
    assert!(error.to_string().contains("judge_weight"), "{error}");

    let mut negative = reward_worker(r#"reply '{"reward":0.5,"judge_weight":-1}'"#);
    let error = score_rows(&mut negative, [("p", "c")]).unwrap_err();
    assert!(error.to_string().contains("non-negative"), "{error}");
    assert!(error.is_user_error(), "{error}");
}

/// The two refusals this layer owns - a reward that is not a number the
/// gradient can carry - and the transport failures it forwards, both classed
/// as what the caller wired up rather than as a broken machine.
#[test]
fn reward_command_surfaces_process_and_protocol_failures() {
    let mut exits = one_shot_reward("printf 'reward failed\\n' >&2; exit 7");
    let error = score(&mut exits, [("p", "c")]).unwrap_err();
    assert!(error.to_string().contains("reward failed"), "{error}");
    assert!(!error.is_user_error(), "{error}");

    let mut short = one_shot_reward(r#"cat > /dev/null; printf '{"reward":1}\n'"#);
    let error = score(&mut short, [("p1", "c1"), ("p2", "c2")]).unwrap_err();
    assert!(
        error.to_string().contains("1 responses for 2 rollouts"),
        "{error}"
    );

    let mut unknown_field = reward_worker(r#"reply '{"reward":1,"extra":true}'"#);
    let error = score(&mut unknown_field, [("p", "c")]).unwrap_err();
    assert!(error.to_string().contains("reward response 1"), "{error}");
    assert!(error.is_user_error(), "{error}");

    // Beyond f32::MAX: serde_json parses it into an infinity rather than
    // failing, so the finiteness check is the only thing standing between it
    // and an advantage.
    let mut infinite = reward_worker(r#"reply '{"reward":1e39}'"#);
    let error = score(&mut infinite, [("p", "c")]).unwrap_err();
    assert!(error.to_string().contains("is not finite"), "{error}");
    assert!(error.is_user_error(), "{error}");
}

/// A command written for the one-shot protocol fails on the handshake with the
/// line of TOML that fixes it, instead of hanging until the batch deadline.
#[test]
fn a_command_that_cannot_be_persistent_says_which_setting_to_flip() {
    let mut process = reward_process(
        &shell(r#"body=$(cat); printf '{"reward":1}\n'"#),
        RewardProtocol {
            mode: RewardMode::Persistent,
            timeout: std::time::Duration::from_millis(300),
        },
    )
    .unwrap();
    let error = score(&mut process, [("p", "c")]).unwrap_err();
    assert!(error.to_string().contains("handshake"), "{error}");
    assert!(
        error.to_string().contains("reward_mode = \"oneshot\""),
        "{error}"
    );
    assert!(error.is_user_error(), "{error}");
}
