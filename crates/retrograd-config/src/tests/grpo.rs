use retrograd_core::{
    Error, ImportanceSamplingLevel, RewardProtocol, SamplingParams, SharedPrefixFanout,
};

use super::write_config;
use crate::*;

fn valid_grpo() -> GrpoConfig {
    GrpoConfig {
        prompts: "prompts.jsonl".into(),
        reward_command: vec!["reward".into()],
        reward_protocol: RewardProtocol::default(),
        updates: 1,
        prompts_per_update: 2,
        group_size: 2,
        grpo_epochs: 1,
        clip_range_low: 0.2,
        clip_range_high: 0.28,
        importance_sampling_level: ImportanceSamplingLevel::Token,
        kl_coefficient: 0.0,
        mask_truncated: false,
        baseline: AdvantageBaseline::Mean,
        prompt_order: PromptOrder::Sequential,
        overlong_penalty: None,
        kl_schedule: None,
        dynamic_sampling: None,
        judge: None,
        max_stalled_updates: DEFAULT_MAX_STALLED_UPDATES,
        sampling: SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            max_new_tokens: 8,
            seed: 7,
        },
    }
}

#[test]
fn grpo_optional_features_parse_and_validate() {
    let base = concat!(
        "[run]\nalgorithm='grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
    );
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=4\nprompts_per_update=2\ngroup_size=4\ngrpo_epochs=2\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.02\n",
        "baseline='rloo'\nprompt_order='shuffled'\n",
        "overlong_penalty={buffer_tokens=4,max_penalty=1.0}\n",
        "kl_schedule={warmup_updates=2,target=0.05}\n",
        "dynamic_sampling={max_resample_factor=3}\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=16\nseed=1\n",
    );
    let (_tmp, file) = write_config(&format!("{base}{grpo}"));
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.training.n_seq_max, 4);
    assert_eq!(loaded.training.generation_concurrency, 8);
    let Algorithm::Grpo(config) = loaded.algorithm else {
        panic!("expected a grpo config")
    };
    assert_eq!(config.baseline, AdvantageBaseline::LeaveOneOut);
    assert_eq!(config.prompt_order, PromptOrder::Shuffled);
    let penalty = config.overlong_penalty.unwrap();
    assert_eq!(penalty.buffer_tokens, 4);
    assert_eq!(penalty.max_penalty, 1.0);
    let schedule = config.kl_schedule.unwrap();
    assert_eq!(schedule.warmup_updates, 2);
    assert_eq!(schedule.target, Some(0.05));
    assert_eq!(config.dynamic_sampling.unwrap().max_resample_factor, 3);
}

#[test]
fn observe_resolves_its_directory_and_defaults() {
    let source = concat!(
        "[run]\nalgorithm='grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=16\nseed=1\n",
        "[observe]\ndirectory='observe'\n",
    );
    let (_tmp, file) = write_config(source);
    let config = load(&file).unwrap();
    let observe = config.observe.expect("[observe] was declared");
    assert_eq!(observe.directory, file.parent().unwrap().join("observe"));
    assert_eq!(observe.every, 1);
    assert_eq!(observe.max_text_chars, 0);

    let (_tmp, file) = write_config(&source.replace("'observe'\n", "'observe'\nevery=0\n"));
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("observe.every"), "{error}");
}

#[test]
fn observe_is_refused_where_there_is_no_rollout() {
    let source = concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[sft]\ndata='data.txt'\n",
        "[observe]\ndirectory='observe'\n",
    );
    let (_tmp, file) = write_config(source);
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("[observe]"), "{error}");
}

/// `[grpo.log_completions]` was removed without an alias: the standard
/// serde error has to keep naming the key.
#[test]
fn the_removed_completion_log_is_named_in_the_error() {
    let source = concat!(
        "[run]\nalgorithm='grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=16\nseed=1\n",
        "[grpo.log_completions]\nevery=1\npath='c.jsonl'\n",
    );
    let error = parse_toml(source, "old.toml").unwrap_err().to_string();
    assert!(error.contains("log_completions"), "{error}");
}

/// `[grpo.judge]` is `[agent.judge]`, in the section of the other loop: the
/// same table, the same spelling, and the cache path rebased against the
/// document like every other relative path it declares.
#[test]
fn grpo_judge_parses_next_to_the_reward_command() {
    let base = concat!(
        "[run]\nalgorithm='grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
    );
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "judge_weight=0.3\njudge_failure='fail'\nmax_judge_dropped_fraction=0.25\n",
        "[grpo.judge]\ntype='ruler'\nbase_url='http://x/v1'\nmodel='lite'\n",
        "cache_path='judge.cache'\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let (_tmp, file) = write_config(&format!("{base}{grpo}"));
    let loaded = load(&file).unwrap();
    let Algorithm::Grpo(config) = loaded.algorithm else {
        panic!("expected a grpo config")
    };
    let judge = config.judge.expect("a judge was declared");
    assert_eq!(judge.weight, 0.3);
    assert_eq!(judge.max_dropped_fraction, 0.25);
    assert!(matches!(
        judge.failure,
        retrograd_agent_core::config::JudgeFailurePolicy::Fail
    ));
    let retrograd_spec::judge::JudgeConfig::Ruler { config } = judge.config else {
        panic!("expected a RULER judge")
    };
    assert_eq!(
        config.cache_path.as_deref(),
        Some(file.parent().unwrap().join("judge.cache").as_path())
    );

    // The weight is what the verdict is worth, and there is no honest
    // default for it; and none of the three keys means anything without the
    // section they govern.
    for (source, expected) in [
        (
            concat!(
                "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
                "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
                "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
                "[grpo.judge]\ntype='ruler'\nbase_url='http://x/v1'\nmodel='lite'\n",
                "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
            ),
            "grpo.judge_weight is required",
        ),
        (
            concat!(
                "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
                "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
                "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
                "judge_weight=0.3\n",
                "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
            ),
            "need a [grpo.judge] section",
        ),
    ] {
        let (_tmp, file) = write_config(&format!("{base}{source}"));
        let error = load(&file).unwrap_err().to_string();
        assert!(error.contains(expected), "expected {expected}, got {error}");
    }
}

#[test]
fn grpo_shared_prefix_fanout_parses_and_respects_group_size() {
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=4\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let source = |fanout: &str| {
        format!(
            "[run]\nalgorithm='grpo'\n[model]\npath='model.gguf'\n\
         [output]\npath='out.gguf'\n[lora]\n[training]\nctx=256\nmicro_batch=32\n\
         shared_prefix_fanout={fanout}\n{grpo}"
        )
    };

    for (value, expected) in [
        ("'auto'", SharedPrefixFanout::Auto),
        ("'off'", SharedPrefixFanout::Off),
        ("'max'", SharedPrefixFanout::Max),
        ("3", SharedPrefixFanout::Exact(3)),
    ] {
        let (_tmp, file) = write_config(&source(value));
        let loaded = load(&file).unwrap();
        assert_eq!(loaded.training.shared_prefix_fanout, expected);
    }

    for (value, expected) in [
        ("1", "at least 2"),
        ("5", "exceeds grpo.group_size"),
        ("'fast'", "must be 'auto', 'off', 'max'"),
    ] {
        let (_tmp, file) = write_config(&source(value));
        let error = load(&file).unwrap_err().to_string();
        assert!(error.contains(expected), "expected {expected}, got {error}");
    }
}

#[test]
fn grpo_generation_concurrency_is_independent_and_validated() {
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=2\ngroup_size=4\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let source = |concurrency: u32, batch: u32| {
        format!(
            "[run]\nalgorithm='grpo'\n[model]\npath='model.gguf'\n\
             [output]\npath='out.gguf'\n[lora]\n[training]\nctx={batch}\n\
             micro_batch=4\ngeneration_concurrency={concurrency}\n{grpo}"
        )
    };

    let (_tmp, file) = write_config(&source(1, 256));
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.training.n_seq_max, 4);
    assert_eq!(loaded.training.generation_concurrency, 1);

    for (concurrency, batch, expected) in [
        (0, 256, "must be greater than zero"),
        (9, 256, "must not exceed the 8 grpo rollouts"),
        (8, 4, "must not exceed the optimizer window"),
        (257, 512, "must not exceed 256"),
    ] {
        let (_tmp, file) = write_config(&source(concurrency, batch));
        let error = load(&file).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn grpo_optional_feature_boundaries_are_rejected() {
    let mut config = valid_grpo();
    config.overlong_penalty = Some(OverlongPenalty {
        buffer_tokens: 8, // == max_new_tokens
        max_penalty: 1.0,
    });
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("buffer_tokens")
    );

    let mut config = valid_grpo();
    config.overlong_penalty = Some(OverlongPenalty {
        buffer_tokens: 2,
        max_penalty: 0.0,
    });
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("max_penalty")
    );

    // A KL schedule with a zero base coefficient is contradictory.
    let mut config = valid_grpo();
    config.kl_coefficient = 0.0;
    config.kl_schedule = Some(KlSchedule {
        warmup_updates: 1,
        target: None,
    });
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("kl_schedule requires")
    );

    // A resample factor of 1 permits no resampling and is rejected.
    let mut config = valid_grpo();
    config.dynamic_sampling = Some(DynamicSampling {
        max_resample_factor: 1,
    });
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("max_resample_factor")
    );
}

#[test]
fn grpo_validation_enforces_group_geometry_and_on_policy_sampling() {
    valid_grpo().validate().unwrap();

    let mut config = valid_grpo();
    config.group_size = 1;
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("at least 2")
    );

    let mut config = valid_grpo();
    config.clip_range_high = 0.1;
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("Clip-Higher")
    );

    let mut config = valid_grpo();
    config.sampling.temperature = 0.9;
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("on-policy")
    );

    let mut config = valid_grpo();
    config.sampling.top_p = 0.9;
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("on-policy")
    );

    let mut config = valid_grpo();
    config.reward_command.clear();
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("executable")
    );

    let mut config = valid_grpo();
    config.updates = 0;
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("greater than zero")
    );

    for invalid in [-0.1, f32::NAN, f32::INFINITY] {
        let mut config = valid_grpo();
        config.kl_coefficient = invalid;
        assert!(config.validate().is_err(), "kl={invalid}");
    }
}

/// `importance_sampling_level` reads the same in `[grpo]` and `[agent]`,
/// defaults to the per-token ratio, and an unknown level is a document error
/// that names the key.
#[test]
fn importance_sampling_level_parses_in_both_grpo_sections() {
    let base = concat!(
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
    );
    let grpo = concat!(
        "[run]\nalgorithm='grpo'\n",
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
        "clip_range_low=0.0003\nclip_range_high=0.0004\nkl_coefficient=0.0\n",
        "LEVEL",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let agent = concat!(
        "[run]\nalgorithm='agent_grpo'\n",
        "[training]\nctx=2048\nmicro_batch=64\n",
        "[agent]\nscenarios='s.jsonl'\ngroup_size=4\n",
        "LEVEL",
        "[agent.judge]\ntype='command'\ncommand=['judge']\n",
    );
    let level_of = |section: &str, level: &str| {
        let (_tmp, file) = write_config(&format!("{base}{}", section.replace("LEVEL", level)));
        let loaded = load(&file);
        loaded.map(|config| match config.algorithm {
            Algorithm::Grpo(config) => config.importance_sampling_level,
            Algorithm::AgentGrpo(agent) => agent.config.importance_sampling_level,
            _ => panic!("expected a GRPO algorithm"),
        })
    };
    for (section, name) in [(grpo, "grpo"), (agent, "agent")] {
        assert_eq!(
            level_of(section, "").unwrap(),
            ImportanceSamplingLevel::Token,
            "{name}"
        );
        assert_eq!(
            level_of(section, "importance_sampling_level='token'\n").unwrap(),
            ImportanceSamplingLevel::Token,
            "{name}"
        );
        assert_eq!(
            level_of(section, "importance_sampling_level='sequence'\n").unwrap(),
            ImportanceSamplingLevel::Sequence,
            "{name}"
        );
        let error = level_of(section, "importance_sampling_level='segment'\n").unwrap_err();
        assert!(error.is_user_error(), "{name}: {error:?}");
        assert!(matches!(error, Error::Config(_)), "{name}: {error:?}");
        let message = error.to_string();
        assert!(
            message.contains("importance_sampling_level"),
            "{name}: {message}"
        );
        assert!(message.contains("sequence"), "{name}: {message}");
    }
}

/// `[grpo.judge]` with `local = { … }` replaces the endpoint: the weights
/// selection, the refresh interval and the snapshot directory parse, the
/// snapshot directory is rebased against the document, and the two
/// transports stay mutually exclusive.
#[test]
fn grpo_judge_local_parses_and_rebases_its_snapshot_dir() {
    let base = concat!(
        "[run]\nalgorithm='grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
    );
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "judge_weight=0.3\n",
        "[grpo.judge]\ntype='ruler'\nlocal={weights='snapshot', refresh_every=10, \
         snapshot_dir='snap'}\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let (_tmp, file) = write_config(&format!("{base}{grpo}"));
    let loaded = load(&file).unwrap();
    let Algorithm::Grpo(config) = loaded.algorithm else {
        panic!("expected a grpo config")
    };
    let retrograd_spec::judge::JudgeConfig::Ruler { config } =
        config.judge.expect("a judge").config
    else {
        panic!("expected a RULER judge")
    };
    let local = config.local.as_ref().expect("the local transport");
    assert_eq!(
        local.weights,
        retrograd_spec::judge::LocalJudgeWeights::Snapshot
    );
    assert_eq!(local.refresh_every, Some(10));
    assert_eq!(
        local.snapshot_dir.as_deref(),
        Some(file.parent().unwrap().join("snap").as_path())
    );
    assert_eq!(config.local_refresh_every(), 10);
    assert!(config.base_url.is_empty() && config.model.is_empty());

    // Defaults: no refresh_every, snapshot weights.
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "judge_weight=0.3\n",
        "[grpo.judge]\ntype='ruler'\nlocal={}\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let (_tmp, file) = write_config(&format!("{base}{grpo}"));
    let loaded = load(&file).unwrap();
    let Algorithm::Grpo(config) = loaded.algorithm else {
        panic!("expected a grpo config")
    };
    let retrograd_spec::judge::JudgeConfig::Ruler { config } =
        config.judge.expect("a judge").config
    else {
        panic!("expected a RULER judge")
    };
    assert_eq!(config.local_refresh_every(), 20);

    // Both transports at once, or refresh_every away from snapshot, are
    // refused at load with the field named.
    for (judge_toml, expected) in [
        (
            "[grpo.judge]\ntype='ruler'\nbase_url='http://x/v1'\nmodel='m'\nlocal={}\n",
            "mutually exclusive",
        ),
        (
            "[grpo.judge]\ntype='ruler'\nlocal={weights='base', refresh_every=4}\n",
            "local.refresh_every",
        ),
        (
            "[grpo.judge]\ntype='ruler'\nbase_url='http://x/v1'\nmodel='m'\n\
             strategy={mode='pointwise_logprob'}\n",
            "pointwise_logprob",
        ),
    ] {
        let source = format!(
            "{base}[grpo]\nprompts='p.jsonl'\nreward_command=['r']\nupdates=1\n\
             prompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\nclip_range_low=0.2\n\
             clip_range_high=0.28\nkl_coefficient=0.0\njudge_weight=0.3\n{judge_toml}\
             [grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n"
        );
        let (_tmp, file) = write_config(&source);
        let error = load(&file).unwrap_err().to_string();
        assert!(error.contains(expected), "expected {expected}, got {error}");
    }
}
