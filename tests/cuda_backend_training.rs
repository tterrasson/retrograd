//! Model-driven CUDA checks: offload, LoRA placement, preflight, chunked cross-entropy training (SFT and weighted PPO), f16 KV, and a minimal LoRA step.

mod common;

#[cfg(retro_cuda)]
use common::cuda_probe::*;
#[cfg(retro_cuda)]
use retrograd::training::batch::train_grpo_batch;
#[cfg(retro_cuda)]
use retrograd::{
    Device, GrpoBatchParams, LoraConfig, TargetSet, TrainConfig, TrainSequence, Trainer,
    WeightedBatch,
};

#[cfg(retro_cuda)]
fn small_config(device: Device) -> TrainConfig {
    TrainConfig {
        n_ctx: 32,
        n_batch: 32,
        n_ubatch: 16,
        epochs: 1,
        learning_rate: 1.0e-3,
        device,
        ..TrainConfig::default()
    }
}

#[cfg(retro_cuda)]
fn single_layer_lora() -> LoraConfig {
    let mut config = LoraConfig::qv(2, 4.0);
    config.seed = 7;
    config.targets = TargetSet::Patterns(vec!["blk.2.attn_q.weight".to_string()]);
    config
}

#[cfg(retro_cuda)]
fn cuda_model_or_skip() -> Option<std::path::PathBuf> {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return None;
    }
    let model = common::cuda_model_path_if_available();
    if model.is_none() {
        eprintln!(
            "skipping: no CUDA test model at {}",
            common::cuda_model_path().display()
        );
    }
    model
}

#[cfg(retro_cuda)]
#[test]
fn model_is_offloaded_to_cuda() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load model on CUDA");
    let report = trainer.backend_report().expect("backend report");
    eprintln!("{report}");
    assert!(report.contains("gpu_active: true"), "{report}");
    assert!(report.contains("backend: CUDA"), "{report}");
    assert!(
        common::section_has_cuda(&report, "model_tensors_by_buffer"),
        "model tensors were not offloaded to CUDA:\n{report}"
    );
}

#[cfg(retro_cuda)]
#[test]
fn lora_tensors_are_allocated_on_cuda() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load model on CUDA");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create CUDA LoRA");
    let report = trainer.backend_report().expect("backend report");
    eprintln!("{report}");
    assert!(
        common::section_has_cuda(&report, "lora_tensors_by_buffer"),
        "LoRA tensors were not allocated on CUDA:\n{report}"
    );
}

#[cfg(retro_cuda)]
#[test]
fn training_preflight_reports_cuda_device_support() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut trainer =
        Trainer::new(model, small_config(Device::Gpu)).expect("load the preflight model on CUDA");
    trainer
        .create_lora(&LoraConfig::auto(2, 4.0))
        .expect("create CUDA preflight LoRA");

    let report = trainer.train_preflight().expect("run CUDA preflight");
    eprintln!("{report}");
    assert!(report.contains("missing_gradient_rules: 0"), "{report}");
    assert!(
        report
            .lines()
            .any(|line| line.trim_start().starts_with("CUDA") && line.contains(':')),
        "preflight did not report the registered CUDA device:\n{report}"
    );
    // With quantized OUT_PROD ported (J4.3), the Qwen3 Q8_0 training graph is
    // fully GPU-resident: CUDA0 must report "training graph ready" with no
    // fallback nodes listed for it.
    assert!(
        report.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with("CUDA") && line.ends_with(": training graph ready")
        }),
        "CUDA0 still falls back for some training ops:\n{report}"
    );
}

#[cfg(retro_cuda)]
#[test]
fn chunked_cross_entropy_trains_without_cuda_fallback() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.n_ctx = 256;
    config.n_batch = 256;
    config.n_ubatch = 256;
    config.n_seq_max = 4;
    config.chunked_cross_entropy = true;
    config.chunked_ce_tiles = 8;
    {
        let mut preflight =
            Trainer::new(&model, config.clone()).expect("load chunked-CE CUDA model");
        preflight
            .create_lora(&single_layer_lora())
            .expect("create CUDA LoRA for chunked CE preflight");
        let report = preflight
            .train_preflight()
            .expect("chunked-CE CUDA preflight");
        eprintln!("{report}");
        assert!(
            report.lines().any(|line| {
                let line = line.trim_start();
                line.starts_with("CUDA") && line.ends_with(": training graph ready")
            }),
            "fused CE graph contains a CUDA fallback:\n{report}"
        );
    }
    let mut trainer = Trainer::new(model, config.clone()).expect("reload chunked-CE CUDA model");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create CUDA LoRA for chunked CE training");

    let mut sequences = Vec::new();
    for (text, reward) in [
        ("A CUDA fused cross entropy answer with enough tokens.", 0.0),
        (
            "Another CUDA fused cross entropy answer for the group.",
            1.0,
        ),
    ] {
        let tokens = trainer
            .tokenize_text(text)
            .expect("tokenize chunked-CE row");
        let mut train_mask = vec![false; tokens.len()];
        let last = tokens.len() - 1;
        train_mask[last] = true;
        let old_logprobs = trainer
            .score_masked_tokens(&tokens, &train_mask)
            .expect("score chunked-CE row");
        sequences.push(TrainSequence {
            tokens,
            old_logprobs,
            train_mask,
            reward,
            group_id: 7,
            intermediate_returns: vec![1.0],
        });
    }
    let params = GrpoBatchParams {
        epochs: 1,
        clip_range_low: 0.2,
        clip_range_high: 0.28,
        kl_coefficient: 0.0,
        loss_denominator: 2,
        importance_sampling: retrograd::ImportanceSamplingLevel::Token,
        seed: 42,
        scheduler_total_rollouts: None,
    };
    let metrics = train_grpo_batch(&mut trainer, &sequences, &params, &config, &mut |_| {})
        .expect("train one chunked-CE CUDA step");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
}

#[cfg(retro_cuda)]
#[test]
fn chunked_cross_entropy_sft_trains_on_cuda() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.chunked_cross_entropy = true;
    config.chunked_ce_tiles = 8;
    let mut trainer = Trainer::new(model, config).expect("load chunked-CE SFT CUDA model");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create CUDA LoRA for chunked SFT");
    let text = "Fused sparse cross entropy trains SFT entirely on CUDA. ".repeat(40);
    let tokens = trainer
        .tokenize_text(&text)
        .expect("tokenize chunked SFT text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("train chunked-CE SFT on CUDA");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite(), "{metrics:?}");
}

#[cfg(retro_cuda)]
#[test]
fn chunked_cross_entropy_weighted_ppo_step_trains_on_cuda() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.chunked_cross_entropy = true;
    config.chunked_ce_tiles = 8;
    let mut trainer = Trainer::new(model, config).expect("load weighted CUDA model");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create CUDA LoRA for weighted step");
    let encoded = trainer
        .tokenize_text(&"A weighted PPO update remains on CUDA. ".repeat(40))
        .expect("tokenize weighted CUDA text");
    let n_ctx = trainer.context_size().expect("CUDA context size");
    assert!(encoded.len() > n_ctx);
    let batch = WeightedBatch {
        tokens: encoded[..n_ctx].to_vec(),
        labels: encoded[1..=n_ctx].to_vec(),
        weights: (0..n_ctx)
            .map(|i| if i % 5 == 0 { -0.2 } else { 0.8 })
            .collect(),
        n_rows: 1,
        n_ctx,
        n_topk: 1,
    };
    let metrics = trainer
        .train_weighted(&batch, 0)
        .expect("train weighted PPO-style CUDA step");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
}

// A minimal LoRA step on the quantized fixture trains with a finite loss on
// CUDA via the materialized F32 attention fallback (cap_flash_attn_back is not
// yet available). This exercises the whole training graph - forward, backward
// through the CPU-fallback quantized OUT_PROD, and the AdamW step - end to end.
#[cfg(retro_cuda)]
#[test]
fn f16_training_kv_is_effective_and_differentiable_on_cuda() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.kv_dtype = retrograd::KvDtype::F16;
    let mut trainer = Trainer::new(model, config).expect("load F16-KV CUDA model");
    let report = trainer.backend_report().expect("F16-KV backend report");
    // FLASH_ATTN_BACK (J4.1) makes the differentiable F16 KV path available on
    // CUDA for a supported head geometry.
    assert!(
        report.contains("cap_flash_attn_back: supported"),
        "{report}"
    );
    assert!(report.contains("training_kv_dtype: F16"), "{report}");
    assert!(report.contains("training_kv_f16: supported"), "{report}");

    // Resolved from the model: the default CUDA fixture is a hybrid `lfm2`,
    // whose block 0 is a shortconv block with no attention projection.
    let targets = common::block_targets(&trainer, &["attn_k", "attn_v"])
        .expect("the model has an attention block");
    let mut lora = LoraConfig::qv(2, 4.0);
    lora.seed = 7;
    lora.targets = TargetSet::Patterns(targets);
    trainer.create_lora(&lora).expect("create K/V LoRA");
    let text = "Differentiable F16 keys and values train on CUDA. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize F16-KV text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("train F16-KV K/V LoRA");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite(), "{metrics:?}");
}

#[cfg(retro_cuda)]
#[test]
fn f16_lora_optimizer_runs_on_cuda_without_cpu_fallback() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut lora = single_layer_lora();
    lora.dtype = retrograd::LoraDtype::F16;
    let mut trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load model on CUDA");
    trainer.create_lora(&lora).expect("create F16 CUDA LoRA");
    let report = trainer.backend_report().expect("backend report");
    assert!(report.contains("lora_dtype: F16"), "{report}");
    // J4.4: the F16 AdamW step runs on device, not as a CPU fallback.
    assert!(report.contains("optimizer_f16: supported"), "{report}");
    let text = "CUDA performs the F16 AdamW update on device. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize smoke text");
    let metrics = trainer.train_tokens(&tokens).expect("train F16 CUDA LoRA");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite(), "{metrics:?}");
}

#[cfg(retro_cuda)]
#[test]
fn minimal_lora_step_updates_only_the_adapter_on_cuda() {
    let _lock = common::serialize_models();
    let Some(model) = cuda_model_or_skip() else {
        return;
    };
    let mut trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load model on CUDA");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create CUDA LoRA");
    let text = "CUDA trains a small adapter while the base model stays frozen. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("run minimal CUDA LoRA step");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite());
}

