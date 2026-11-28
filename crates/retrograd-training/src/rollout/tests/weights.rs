use super::super::weights::*;
use super::objective;

#[test]
fn mean_and_standard_deviation_handle_empty_and_extreme_inputs() {
    assert_eq!(mean_std(std::iter::empty()), (0.0, 0.0, 0));
    let (mean, std, count) = mean_std([f32::MAX, -f32::MAX].into_iter());
    assert_eq!(mean, 0.0);
    assert!(std.is_finite() && std >= f32::MAX as f64);
    assert_eq!(count, 2);
}

#[test]
fn unclipped_weight_is_advantage_times_ratio() {
    // ratio = e^0.1, inside the clip band; no KL term.
    let (weights, stats) = ppo_token_weights(&[2.0], &[-1.0], &[-0.9], 0.2, 0.0);
    let ratio = 0.1_f32.exp();
    assert!((weights[0] - 2.0 * ratio).abs() < 1e-5);
    assert_eq!(stats.clip_fraction, 0.0);
}

#[test]
fn clipping_zeroes_the_surrogate_gradient() {
    // Positive advantage with ratio e^1 > 1.2: the clip binds, gradient 0.
    let (weights, stats) = ppo_token_weights(&[1.0], &[-2.0], &[-1.0], 0.2, 0.0);
    assert_eq!(weights[0], 0.0);
    assert_eq!(stats.clip_fraction, 1.0);

    // Negative advantage with ratio e^-1 < 0.8 also binds.
    let (weights, stats) = ppo_token_weights(&[-1.0], &[-1.0], &[-2.0], 0.2, 0.0);
    assert_eq!(weights[0], 0.0);
    assert_eq!(stats.clip_fraction, 1.0);

    // Negative advantage with a large ratio is NOT clipped (min picks it).
    let (weights, _) = ppo_token_weights(&[-1.0], &[-2.0], &[-1.0], 0.2, 0.0);
    assert!(weights[0] < 0.0);
}

#[test]
fn dual_clip_bounds_a_negative_advantage_whose_ratio_grew() {
    // The quadrant no clip band covers: A < 0 with a ratio the policy pushed
    // *up*. `min` picks the unclipped branch there, so without the dual clip
    // the weight is A*r and grows without bound.
    let log_ratio = (DUAL_CLIP_C + 1.0).ln();
    let (weights, stats) = ppo_token_weights(&[-1.0], &[-1.0], &[-1.0 + log_ratio], 0.2, 0.0);
    assert_eq!(weights[0], 0.0, "beyond c the objective is flat");
    assert_eq!(stats.clip_fraction, 1.0);
    // The reported objective saturates at c*A rather than r*A.
    assert!(
        (stats.surrogate_loss - DUAL_CLIP_C).abs() < 1e-5,
        "{stats:?}"
    );

    // Just inside c the token still trains, and with its exact ratio.
    let inside = (DUAL_CLIP_C - 0.5).ln();
    let (weights, stats) = ppo_token_weights(&[-1.0], &[-1.0], &[-1.0 + inside], 0.2, 0.0);
    assert!(
        (weights[0] + (DUAL_CLIP_C - 0.5)).abs() < 1e-5,
        "{weights:?}"
    );
    assert_eq!(stats.clip_fraction, 0.0);

    // Same bound on the GRPO objective.
    let (weights, _) = grpo_token_weights(
        -2.0,
        &[-1.0],
        &[-1.0 + log_ratio],
        &[-1.0],
        &objective(0.2, 0.28, 0.0, 1),
    );
    assert_eq!(weights[0], 0.0);
}

#[test]
fn the_k3_coefficient_stays_bounded_when_the_policy_diverges() {
    // A reference 30 nats above the policy makes the unclamped k3 coefficient
    // enormous; the configured bound must keep it from dominating every token.
    let (weights, stats) = grpo_token_weights(
        0.0,
        &[-1.0],
        &[-31.0],
        &[-1.0],
        &objective(0.2, 0.28, 1.0, 1),
    );
    let limit = REFERENCE_LOG_RATIO_LIMIT.exp();
    assert!((weights[0] - (limit - 1.0)).abs() < 1e-2, "{weights:?}");
    assert!(
        (stats.kl - (limit - REFERENCE_LOG_RATIO_LIMIT - 1.0)).abs() < 1e-2,
        "{stats:?}"
    );
    // PPO's k3 anchor differs but its coefficient is bounded the same way.
    let (weights, _) = ppo_token_weights(&[0.0], &[-31.0], &[-1.0], 0.2, 1.0);
    assert!((weights[0] - (1.0 - limit)).abs() < 1e-2, "{weights:?}");
}

#[test]
fn divergence_is_refused_only_once_the_trust_region_is_gone() {
    // Healthy epoch: a small KL and a handful of clipped tokens.
    assert!(check_policy_divergence(1, 1, 0.01, 0.05, 1.2).is_ok());
    // A fully saturated clip, and a KL past the bound, each stop the run.
    let error = check_policy_divergence(3, 2, 0.01, 0.99, 4.0).unwrap_err();
    assert!(error.to_string().contains("clip band"), "{error}");
    let error = check_policy_divergence(3, 2, 1.0e6, 0.1, 1.0e4).unwrap_err();
    assert!(error.to_string().contains("k3 KL"), "{error}");
    assert!(
        check_policy_divergence(1, 1, f32::NAN, 0.0, 1.0).is_err(),
        "a non-finite KL is divergence, not a healthy epoch"
    );
    // The message has to name the geometry that causes it in practice.
    let error = check_policy_divergence(1, 1, 0.0, 1.0, 1.0).unwrap_err();
    assert!(
        error.to_string().contains("training.gradient_accumulation"),
        "{error}"
    );
}

#[test]
fn kl_weight_pushes_the_policy_back_toward_the_rollout() {
    // ratio > 1: the k3 gradient k*(1-r) is negative (push logprob down).
    let (weights, stats) = ppo_token_weights(&[0.0], &[-1.0], &[-0.5], 0.2, 0.5);
    assert!(weights[0] < 0.0, "{weights:?}");
    assert!(stats.kl > 0.0);
    // ratio < 1: positive (pull logprob back up); k3 stays non-negative.
    let (weights, stats) = ppo_token_weights(&[0.0], &[-0.5], &[-1.0], 0.2, 0.5);
    assert!(weights[0] > 0.0, "{weights:?}");
    assert!(stats.kl > 0.0);
    // ratio = 1: no penalty at all.
    let (weights, stats) = ppo_token_weights(&[0.0], &[-0.7], &[-0.7], 0.2, 0.5);
    assert_eq!(weights[0], 0.0);
    assert_eq!(stats.kl, 0.0);
}

#[test]
fn grpo_kl_uses_the_fixed_reference_not_the_rollout_policy() {
    // The current and rollout policies match, but the fixed reference is
    // lower: the KL term must still push the current logprob down.
    let (weights, stats) =
        grpo_token_weights(0.0, &[-0.5], &[-0.5], &[-1.0], &objective(0.2, 0.2, 0.5, 1));
    assert!(weights[0] < 0.0, "{weights:?}");
    assert!(stats.kl > 0.0);

    // At the reference policy the fixed-reference KL is exactly zero,
    // even when the rollout policy differs.
    let (weights, stats) =
        grpo_token_weights(0.0, &[-0.5], &[-1.0], &[-1.0], &objective(0.2, 0.2, 0.5, 1));
    assert_eq!(weights[0], 0.0);
    assert_eq!(stats.kl, 0.0);
}

#[test]
fn intermediate_returns_can_redistribute_advantage_per_token() {
    let mut weights = Vec::new();
    let stats = grpo_token_weights_into(
        &mut weights,
        0.0,
        Some(&[2.0, -1.0]),
        &[-1.0, -1.0],
        &[-1.0, -1.0],
        &[-1.0, -1.0],
        &objective(0.2, 0.28, 0.0, 2),
    );
    assert_eq!(weights, [2.0, -1.0]);
    assert!((stats.surrogate_loss + 0.5).abs() < 1e-6);
}

#[test]
fn clip_higher_decouples_the_upper_and_lower_ranges() {
    // ratio = e^0.2 ~ 1.221: outside a symmetric 0.2 band, inside the
    // Clip-Higher upper range 0.28 - the promotion must survive.
    let ratio = 0.2_f32.exp();
    let (weights, stats) = grpo_token_weights(
        1.0,
        &[-1.0],
        &[-0.8],
        &[-1.0],
        &objective(0.2, 0.28, 0.0, 1),
    );
    assert!((weights[0] - ratio).abs() < 1e-5, "{weights:?}");
    assert_eq!(stats.clip_fraction, 0.0);

    // Beyond 1 + 0.28 the upper clip still binds.
    let (weights, stats) = grpo_token_weights(
        1.0,
        &[-1.0],
        &[-0.6],
        &[-1.0],
        &objective(0.2, 0.28, 0.0, 1),
    );
    assert_eq!(weights[0], 0.0);
    assert_eq!(stats.clip_fraction, 1.0);

    // The lower range is unchanged: negative advantage with
    // ratio e^-0.25 < 0.8 is clipped out regardless of the upper range.
    let (weights, stats) = grpo_token_weights(
        -1.0,
        &[-1.0],
        &[-1.25],
        &[-1.0],
        &objective(0.2, 0.28, 0.0, 1),
    );
    assert_eq!(weights[0], 0.0);
    assert_eq!(stats.clip_fraction, 1.0);
}
