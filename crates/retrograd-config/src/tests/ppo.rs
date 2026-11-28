use std::path::Path;

use retrograd_core::{DEFAULT_REWARD_TIMEOUT_SECONDS, FeatureDtype, RewardMode, RewardProtocol};
use serde::Deserialize as _;

use super::valid_sampling;
use crate::grpo::build_grpo;
use crate::ppo::{build_ppo, critic};
use crate::*;

fn valid_ppo_toml() -> PpoToml {
    PpoToml {
        prompts: "prompts.jsonl".into(),
        reward_command: vec!["reward".into()],
        reward_mode: None,
        reward_timeout_seconds: None,
        updates: 1,
        rollout_batch_size: 2,
        ppo_epochs: 1,
        clip_range: 0.2,
        kl_coefficient: 0.1,
        critic: CriticToml::default(),
        sampling: valid_sampling(),
    }
}

#[test]
fn critic_defaults_and_boundaries_are_validated() {
    let defaults = critic(CriticToml::default()).unwrap();
    assert!(defaults.enabled);
    assert_eq!(defaults.gamma, 1.0);
    assert_eq!(defaults.gae_lambda, 0.95);
    assert_eq!(defaults.value_lr, 1.0e-2);
    assert_eq!(defaults.value_epochs, 8);
    // The F16 feature matrix is opt-in: the default keeps it in F32, so enabling
    // a critic never silently rounds what the value head regresses on.
    assert_eq!(defaults.feature_dtype, FeatureDtype::F32);
    for (spelling, expected) in [
        ("f32", FeatureDtype::F32),
        ("f16", FeatureDtype::F16),
        ("bf16", FeatureDtype::Bf16),
    ] {
        let parsed: FeatureDtype = toml::from_str(&format!("v='{spelling}'"))
            .map(|table: toml::Value| table["v"].clone())
            .and_then(FeatureDtype::deserialize)
            .expect("a documented spelling parses");
        assert_eq!(parsed, expected);
    }
    // A narrowing asked for on a run with no critic has no matrix to narrow;
    // silently ignoring it would leave the document uncontradicted.
    assert!(
        critic(CriticToml {
            enabled: Some(false),
            feature_dtype: Some(FeatureDtype::F16),
            ..CriticToml::default()
        })
        .is_err()
    );
    assert!(
        critic(CriticToml {
            enabled: Some(false),
            ..CriticToml::default()
        })
        .is_ok()
    );

    for invalid in [0.0, -0.1, 1.1, f32::NAN] {
        assert!(
            critic(CriticToml {
                gamma: Some(invalid),
                ..CriticToml::default()
            })
            .is_err()
        );
    }
    for invalid in [-0.1, 1.1, f32::NAN] {
        assert!(
            critic(CriticToml {
                gae_lambda: Some(invalid),
                ..CriticToml::default()
            })
            .is_err()
        );
    }
    assert!(
        critic(CriticToml {
            value_epochs: Some(0),
            ..CriticToml::default()
        })
        .is_err()
    );
    for invalid in [0.0, -0.1, f32::NAN, f32::INFINITY] {
        assert!(
            critic(CriticToml {
                value_lr: Some(invalid),
                ..CriticToml::default()
            })
            .is_err()
        );
    }
}

#[test]
fn ppo_validation_rejects_invalid_geometry_and_objective_values() {
    build_ppo(valid_ppo_toml(), Path::new("/config")).unwrap();

    let mut value = valid_ppo_toml();
    value.reward_command.clear();
    assert!(build_ppo(value, Path::new("/config")).is_err());

    let mut value = valid_ppo_toml();
    value.rollout_batch_size = 0;
    assert!(build_ppo(value, Path::new("/config")).is_err());

    for invalid in [0.0, -0.1, 1.0, f32::NAN, f32::INFINITY] {
        let mut value = valid_ppo_toml();
        value.clip_range = invalid;
        assert!(
            build_ppo(value, Path::new("/config")).is_err(),
            "clip={invalid}"
        );
    }
    for invalid in [-0.1, f32::NAN, f32::INFINITY] {
        let mut value = valid_ppo_toml();
        value.kl_coefficient = invalid;
        assert!(
            build_ppo(value, Path::new("/config")).is_err(),
            "kl={invalid}"
        );
    }
}

/// The transport of the reward command: defaulted when the document says
/// nothing, spelled the same way in both sections, and refused at zero -
/// a deadline of zero would fail every batch on its first millisecond.
#[test]
fn the_reward_transport_defaults_to_one_persistent_worker() {
    let ppo = build_ppo(valid_ppo_toml(), Path::new("/config")).unwrap();
    assert_eq!(ppo.reward_protocol, RewardProtocol::default());
    assert_eq!(ppo.reward_protocol.mode, RewardMode::Persistent);

    let mut value = valid_ppo_toml();
    value.reward_mode = Some(RewardMode::OneShot);
    value.reward_timeout_seconds = Some(12);
    let ppo = build_ppo(value, Path::new("/config")).unwrap();
    assert_eq!(ppo.reward_protocol.mode, RewardMode::OneShot);
    assert_eq!(
        ppo.reward_protocol.timeout,
        std::time::Duration::from_secs(12)
    );

    let mut value = valid_ppo_toml();
    value.reward_timeout_seconds = Some(0);
    let error = build_ppo(value, Path::new("/config")).unwrap_err();
    assert!(
        error.to_string().contains("ppo.reward_timeout_seconds"),
        "{error}"
    );

    // The wire spelling is the one the documents use, and an unknown one is
    // refused by name rather than defaulted to.
    let document: GrpoToml = toml::from_str(
        "prompts = 'p.jsonl'\nreward_command = ['r']\nreward_mode = 'oneshot'\n\
         updates = 1\nprompts_per_update = 1\ngroup_size = 2\ngrpo_epochs = 1\n\
         clip_range_low = 0.2\nclip_range_high = 0.2\nkl_coefficient = 0.0\n\
         [sampling]\ntemperature = 1.0\ntop_p = 1.0\nmax_new_tokens = 8\nseed = 1\n",
    )
    .unwrap();
    assert_eq!(document.reward_mode, Some(RewardMode::OneShot));
    let mut value = document.clone();
    value.reward_timeout_seconds = Some(0);
    let error = build_grpo(value, Path::new("/config")).unwrap_err();
    assert!(
        error.to_string().contains("grpo.reward_timeout_seconds"),
        "{error}"
    );
    let grpo = build_grpo(document, Path::new("/config")).unwrap();
    assert_eq!(grpo.reward_protocol.mode, RewardMode::OneShot);
    assert_eq!(
        grpo.reward_protocol.timeout,
        std::time::Duration::from_secs(DEFAULT_REWARD_TIMEOUT_SECONDS)
    );
    assert!(
        toml::from_str::<GrpoToml>(
            "prompts = 'p.jsonl'\nreward_command = ['r']\nreward_mode = 'socket'\n\
             updates = 1\nprompts_per_update = 1\ngroup_size = 2\ngrpo_epochs = 1\n\
             clip_range_low = 0.2\nclip_range_high = 0.2\nkl_coefficient = 0.0\n\
             [sampling]\ntemperature = 1.0\ntop_p = 1.0\nmax_new_tokens = 8\nseed = 1\n",
        )
        .is_err()
    );
}
