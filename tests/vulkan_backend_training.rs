//! Model-driven Vulkan checks: registration and offload, preflight, LoRA placement, f16 KV training, and the half-precision optimizer kernels.

mod common;

#[cfg(retro_vulkan)]
use common::vulkan_probe::*;
#[cfg(retro_vulkan)]
use retrograd::{
    Device, LoraConfig, ProbeInputs, ProbeOp, SamplingParams, TargetSet, TrainConfig, Trainer,
    probe_op,
};

#[cfg(retro_vulkan)]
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

#[cfg(retro_vulkan)]
fn single_layer_lora() -> LoraConfig {
    let mut config = LoraConfig::qv(2, 4.0);
    config.seed = 7;
    config.targets = TargetSet::Patterns(vec!["blk.2.attn_q.weight".to_string()]);
    config
}

#[cfg(retro_vulkan)]
fn vulkan_model_or_skip() -> Option<std::path::PathBuf> {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return None;
    }
    let model = common::vulkan_model_path_if_available();
    if model.is_none() {
        eprintln!(
            "skipping: no Vulkan test model at {}",
            common::vulkan_model_path().display()
        );
    }
    model
}

#[cfg(retro_vulkan)]
#[test]
fn device_sampling_is_reproducible_for_heterogeneous_prompts() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.n_seq_max = 2;
    let mut trainer = Trainer::new(model, config).expect("load sampling model on Vulkan");
    let first = trainer.tokenize_text("The quick brown fox").unwrap();
    let second = trainer.tokenize_text("Pack my box with").unwrap();
    let params = |seed| SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        max_new_tokens: 4,
        seed,
    };

    let _env = common::EnvGuard::set("RETRO_DEVICE_SAMPLING", "1");
    let requests = [(&first[..], params(41)), (&second[..], params(42))];
    let first_run = trainer
        .generate_tokens_continuous(&requests)
        .expect("first on-device sample");
    let second_run = trainer
        .generate_tokens_continuous(&requests)
        .expect("repeat on-device sample");
    assert_eq!(
        first_run, second_run,
        "fixed seeds must reproduce device samples"
    );
    assert!(first_run.iter().all(|tokens| !tokens.is_empty()));
}

/// The micro-batch escalation is not keyed on this model's name: the
/// runtime decodes the requested micro-batch, and escalates to the full logical
/// batch only when that decode came back non-finite. So this test does not
/// assert a width - it asserts that whatever width was chosen, the report says
/// which measurement chose it, and that a machine whose driver has been fixed
/// keeps the width the caller asked for instead of paying for a model-name rule.
#[cfg(all(retro_vulkan, target_os = "macos"))]
#[test]
fn falcon_h1_micro_batch_follows_the_finiteness_measurement_on_moltenvk() {
    let _lock = common::serialize_models();
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let Some(model) = common::falcon_h1_model_path_if_available() else {
        eprintln!(
            "skipping: no Falcon-H1 regression model at {}",
            common::falcon_h1_model_path().display()
        );
        return;
    };
    let config = TrainConfig {
        n_ctx: 64,
        n_batch: 16,
        n_ubatch: 8,
        device: Device::Gpu,
        ..TrainConfig::default()
    };
    let trainer = Trainer::new(model, config).expect("load Falcon-H1 on Vulkan");
    let report = trainer.backend_report().expect("backend report");
    let capabilities = trainer.capability_report().expect("capability report");
    assert!(report.contains("effective_batch: 16"), "{report}");

    let escalated = capabilities.contains("micro_batch_finite_check: escalated");
    let passed = capabilities.contains("micro_batch_finite_check: pass");
    assert!(
        escalated || passed,
        "the micro-batch must be decided by a measurement, not assumed\n{capabilities}"
    );
    if escalated {
        assert!(
            report.contains("effective_ubatch: 16"),
            "an escalation must reach the full logical batch\n{report}\n{capabilities}"
        );
    } else {
        assert!(
            report.contains("effective_ubatch: 8"),
            "a driver that computes the requested micro-batch must keep it\n{report}"
        );
    }
}

#[cfg(retro_vulkan)]
#[test]
fn falcon_h1_minimal_lora_step_is_finite_on_vulkan() {
    let _lock = common::serialize_models();
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let Some(model) = common::falcon_h1_model_path_if_available() else {
        eprintln!(
            "skipping: no Falcon-H1 regression model at {}",
            common::falcon_h1_model_path().display()
        );
        return;
    };
    let config = TrainConfig {
        n_ctx: 64,
        n_batch: 16,
        n_ubatch: 8,
        epochs: 1,
        learning_rate: 1.0e-4,
        device: Device::Gpu,
        ..TrainConfig::default()
    };
    let mut trainer = Trainer::new(model, config).expect("load Falcon-H1 on Vulkan");
    trainer
        .create_lora(&LoraConfig::auto(2, 4.0))
        .expect("create Falcon-H1 LoRA");
    let text = "Falcon trains a finite adapter update on Vulkan. ".repeat(32);
    let tokens = trainer
        .tokenize_text(&text)
        .expect("tokenize Falcon smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("run Falcon-H1 Vulkan LoRA step");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite(), "{metrics:?}");
}

#[cfg(retro_vulkan)]
#[test]
fn gemma_model_is_offloaded_to_vulkan() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load Gemma on Vulkan");
    let report = trainer.backend_report().expect("backend report");
    eprintln!("{report}");
    assert!(report.contains("gpu_active: true"), "{report}");
    assert!(report.contains("backend: Vulkan"), "{report}");
    assert!(
        common::section_has_vulkan(&report, "model_tensors_by_buffer"),
        "Gemma tensors were not offloaded to Vulkan:\n{report}"
    );
}

#[cfg(retro_vulkan)]
#[test]
fn training_preflight_reports_vulkan_device_support() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut trainer =
        Trainer::new(model, small_config(Device::Gpu)).expect("load the preflight model on Vulkan");
    trainer
        .create_lora(&LoraConfig::auto(2, 4.0))
        .expect("create Vulkan preflight LoRA");

    let report = trainer.train_preflight().expect("run Vulkan preflight");
    eprintln!("{report}");
    assert!(report.contains("missing_gradient_rules: 0"), "{report}");
    assert!(
        report
            .lines()
            .any(|line| line.trim_start().starts_with("Vulkan") && line.contains(':')),
        "preflight did not report the registered Vulkan device:\n{report}"
    );
    assert!(
        report.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with("Vulkan") && line.ends_with(": training graph ready")
        }),
        "{report}"
    );
}

#[cfg(retro_vulkan)]
#[test]
fn f16_training_kv_is_effective_and_differentiable_on_vulkan() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.kv_dtype = retrograd::KvDtype::F16;
    let mut trainer = Trainer::new(model, config).expect("load F16-KV Vulkan model");
    let report = trainer.backend_report().expect("F16-KV backend report");
    // The F16 cache is gated behind the *F32* backward Flash Attention probe
    // (retro_backend.cpp), so assert that capability explicitly: an F16-only
    // shader variant leaves this unavailable and silently falls back to F32.
    assert!(
        report.contains("cap_flash_attn_back: supported"),
        "{report}"
    );
    assert!(
        report.contains("training_kv_requested_dtype: F16"),
        "{report}"
    );
    assert!(report.contains("training_kv_dtype: F16"), "{report}");
    assert!(report.contains("training_kv_f16: supported"), "{report}");

    // Resolved from the model: a hybrid architecture has no attention
    // projection in block 0.
    let targets = common::block_targets(&trainer, &["attn_k", "attn_v"])
        .expect("the model has an attention block");
    let mut lora = LoraConfig::qv(2, 4.0);
    lora.seed = 7;
    lora.targets = TargetSet::Patterns(targets);
    trainer.create_lora(&lora).expect("create K/V LoRA");
    let preflight = trainer.train_preflight().expect("F16-KV preflight");
    assert!(
        preflight.contains("missing_gradient_rules: 0"),
        "{preflight}"
    );
    assert!(
        preflight.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with("Vulkan") && line.ends_with(": training graph ready")
        }),
        "{preflight}"
    );

    let text = "Differentiable F16 keys and values train on Vulkan. ".repeat(40);
    let tokens = trainer
        .tokenize_text(&text)
        .expect("tokenize F16-KV smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("train F16-KV K/V LoRA");
    assert!(metrics.train_loss.is_finite());
    assert!(metrics.eval_loss.is_finite());
}

#[cfg(retro_vulkan)]
#[test]
fn lora_tensors_are_allocated_on_vulkan() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load Gemma on Vulkan");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create Vulkan LoRA");
    let report = trainer.backend_report().expect("backend report");
    eprintln!("{report}");
    assert!(
        common::section_has_vulkan(&report, "lora_tensors_by_buffer"),
        "LoRA tensors were not allocated on Vulkan:\n{report}"
    );
}

#[cfg(retro_vulkan)]
#[test]
fn minimal_lora_step_updates_only_the_adapter_on_vulkan() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load Gemma on Vulkan");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create Vulkan LoRA");
    let text = "Vulkan trains a small adapter while the base model stays frozen. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("run minimal Vulkan LoRA step");
    assert!(metrics.train_loss.is_finite());
    assert!(metrics.eval_loss.is_finite());
}

/// A real training step with the fused cross-entropy, pinned GPU-resident - the
/// Vulkan pendant of `fused_cross_entropy_trains_gpu_resident_on_metal`, and what
/// closes the remaining fused-CE fallback coverage gap.
///
/// `tests/fused_ce.rs` proves the Vulkan kernels match the CPU oracle on loss and
/// `grad_h`; this proves the training graph actually dispatches them. With
/// `require_gpu_resident` set, a single node handed back to the CPU fails the
/// preflight instead of quietly costing a transfer of the hidden states and of
/// the whole projection head per token chunk.
#[cfg(retro_vulkan)]
#[test]
fn fused_cross_entropy_trains_gpu_resident_on_vulkan() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.chunked_cross_entropy = true;
    config.require_gpu_resident = true;
    let mut trainer = Trainer::new(model, config).expect("load fused-CE Vulkan trainer");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create Vulkan LoRA");

    let report = trainer.backend_report().expect("backend report");
    eprintln!("--- Vulkan fused-CE report ---\n{report}");
    assert!(
        report.contains("cap_fused_sparse_ce: supported"),
        "{report}"
    );
    assert!(
        report.contains("chunked_cross_entropy: enabled"),
        "{report}"
    );

    let text = "Vulkan computes the fused cross-entropy without leaving the device. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("train one epoch with the fused CE on Vulkan");
    eprintln!(
        "vulkan fused-CE train: train_loss={} eval_loss={}",
        metrics.train_loss, metrics.eval_loss
    );
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite(), "{metrics:?}");
}

/// The dense cross-entropy forward, GPU-resident.
/// This is the *default* configuration - `chunked_cross_entropy` is off - and
/// before the `cross_entropy_loss.comp` shader existed it meant a scheduler split
/// plus a device→host transfer of the dense `[n_vocab, n_ubatch]` logits at every
/// ubatch evaluation. `require_gpu_resident` is what makes that regression loud:
/// were the forward to stop being dispatched, this fails instead of getting slow.
#[cfg(retro_vulkan)]
#[test]
fn dense_cross_entropy_trains_gpu_resident_on_vulkan() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut config = small_config(Device::Gpu);
    config.require_gpu_resident = true;
    let mut trainer = Trainer::new(model, config).expect("load dense-CE Vulkan trainer");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create Vulkan LoRA");

    let preflight = trainer
        .train_preflight()
        .expect("the dense CE path must be fully device-resident on Vulkan");
    eprintln!("--- Vulkan dense-CE preflight ---\n{preflight}");
    assert!(
        preflight.contains("active_device_fallback_nodes: 0"),
        "{preflight}"
    );

    let text = "Vulkan computes the dense cross-entropy on device. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("train one epoch with the dense CE on Vulkan");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
    assert!(metrics.eval_loss.is_finite(), "{metrics:?}");
}

#[cfg(retro_vulkan)]
#[test]
fn f16_lora_optimizer_runs_on_vulkan_without_cpu_fallback() {
    let _lock = common::serialize_models();
    let Some(model) = vulkan_model_or_skip() else {
        return;
    };
    let mut lora = single_layer_lora();
    lora.dtype = retrograd::LoraDtype::F16;
    let mut trainer = Trainer::new(model, small_config(Device::Gpu)).expect("load Gemma on Vulkan");
    trainer.create_lora(&lora).expect("create F16 Vulkan LoRA");
    let report = trainer.backend_report().expect("backend report");
    assert!(report.contains("lora_dtype: F16"), "{report}");
    assert!(report.contains("optimizer_f16: supported"), "{report}");
    assert!(
        common::section_has_vulkan(&report, "lora_tensors_by_buffer"),
        "F16 LoRA tensors were not allocated on Vulkan:\n{report}"
    );
    let text = "Vulkan performs the F16 AdamW update on device. ".repeat(40);
    let tokens = trainer.tokenize_text(&text).expect("tokenize smoke text");
    let metrics = trainer
        .train_tokens(&tokens)
        .expect("train F16 Vulkan LoRA");
    assert!(metrics.train_loss.is_finite());
    assert!(metrics.eval_loss.is_finite());
}

#[cfg(retro_vulkan)]
#[test]
fn f16_adamw_vulkan_kernel_matches_cpu() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let weights = [0.5, -1.0, 2.0, -0.25, 0.125];
    let gradients = [0.25, -0.5, 1.0, -2.0, 0.75];
    let run = |gpu| {
        probe_op(
            ProbeOp::OptStepAdamwF16,
            gpu,
            ProbeInputs::pair([5, 1, 1, 1], &weights, [5, 1, 1, 1], &gradients),
            [1.0e-2, 0.1],
            5,
        )
        .expect("run F16 AdamW probe")
    };
    let cpu = run(false);
    let gpu = run(true);
    assert_eq!(
        cpu, gpu,
        "Vulkan F16 AdamW must match CPU after F16 rounding"
    );
}

// The same contract at 8 significand bits: BF16 is stored as raw 16-bit
// words and rounded on its own grid.
#[cfg(retro_vulkan)]
#[test]
fn bf16_adamw_vulkan_kernel_matches_cpu() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let weights = [0.5, -1.0, 2.0, -0.25, 0.125];
    let gradients = [0.25, -0.5, 1.0, -2.0, 0.75];
    let run = |gpu| {
        probe_op(
            ProbeOp::OptStepAdamwBf16,
            gpu,
            ProbeInputs::pair([5, 1, 1, 1], &weights, [5, 1, 1, 1], &gradients),
            [1.0e-2, 0.1],
            5,
        )
        .expect("run BF16 AdamW probe")
    };
    let cpu = run(false);
    let gpu = run(true);
    assert_eq!(
        cpu, gpu,
        "Vulkan BF16 AdamW must match CPU after BF16 rounding"
    );
}

// One step shares a single rounding seed; this moves the seed the way a run
// does, so the rounding formula, not the arithmetic, decides the result.
#[cfg(retro_vulkan)]
#[test]
fn bf16_adamw_vulkan_matches_cpu_across_chained_steps() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let n = 256;
    // Updates well below half a BF16 ulp at 1.0 (2^-8), so every step is
    // decided purely by the stochastic rounding.
    let alpha = 1.0e-5_f32;
    let steps = 64;
    let gradients = vec![1.0_f32; n];

    let chained = |gpu: bool| {
        let ne = [n as i64, 1, 1, 1];
        let mut current = vec![1.0_f32; n];
        for step in 0..steps {
            let scale_and_seed = [1.0_f32, step as f32];
            current = probe_op(
                ProbeOp::OptStepAdamwBf16,
                gpu,
                ProbeInputs::pair(ne, &current, ne, &gradients)
                    .with_src2(Some(([2, 1, 1, 1], scale_and_seed.as_slice()))),
                [alpha, 0.0],
                n,
            )
            .expect("run chained BF16 AdamW probe");
        }
        current
    };

    let cpu = chained(false);
    let gpu = chained(true);
    assert!(
        cpu.iter().any(|value| *value != 1.0),
        "the fixture rounded every update away; it proves nothing"
    );
    assert_eq!(
        cpu, gpu,
        "Vulkan BF16 AdamW must track the CPU's stochastic rounding step for step"
    );
}

// The same contract for SGD, whose store is the rounding itself: it keeps no
// moments.
#[cfg(retro_vulkan)]
#[test]
fn half_precision_sgd_vulkan_kernel_matches_cpu() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let weights = [0.5, -1.0, 2.0, -0.25, 0.125];
    let gradients = [0.25, -0.5, 1.0, -2.0, 0.75];
    for op in [ProbeOp::OptStepSgdF16, ProbeOp::OptStepSgdBf16] {
        let run = |gpu| {
            probe_op(
                op,
                gpu,
                ProbeInputs::pair([5, 1, 1, 1], &weights, [5, 1, 1, 1], &gradients),
                [1.0e-2, 0.1],
                5,
            )
            .expect("run the half-precision SGD probe")
        };
        assert_eq!(
            run(false),
            run(true),
            "Vulkan {op:?} must match CPU after the rounded store"
        );
    }
}

// The same moving-seed chain for SGD.
#[cfg(retro_vulkan)]
#[test]
fn half_precision_sgd_vulkan_matches_cpu_across_chained_steps() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let n = 256;
    // Below half a BF16 ulp at 1.0 (2^-8), so every step is decided purely by
    // the stochastic rounding on either grid.
    let alpha = 1.0e-5_f32;
    let steps = 64;
    let gradients = vec![1.0_f32; n];

    for op in [ProbeOp::OptStepSgdF16, ProbeOp::OptStepSgdBf16] {
        let chained = |gpu: bool| {
            let ne = [n as i64, 1, 1, 1];
            let mut current = vec![1.0_f32; n];
            for step in 0..steps {
                let scale_and_seed = [1.0_f32, step as f32];
                current = probe_op(
                    op,
                    gpu,
                    ProbeInputs::pair(ne, &current, ne, &gradients)
                        .with_src2(Some(([2, 1, 1, 1], scale_and_seed.as_slice()))),
                    [alpha, 0.0],
                    n,
                )
                .expect("run the chained half-precision SGD probe");
            }
            current
        };
        let cpu = chained(false);
        assert!(
            cpu.iter().any(|value| *value != 1.0),
            "the fixture rounded every update away; it proves nothing"
        );
        assert_eq!(
            cpu,
            chained(true),
            "Vulkan {op:?} must track the CPU's stochastic rounding step for step"
        );
    }
}

/// A wide training step with a real vocabulary head, on the geometry that used
/// to lose the device on MoltenVK: `n_ctx = 1024` split into 256-token physical
/// micro-batches, so one `FUSED_SPARSE_CE` node covers 256 tokens against a
/// 65536-wide Q6_K head. Before the token tile a single such dispatch ran for seconds
/// and Metal aborted the command buffer - `VK_ERROR_DEVICE_LOST`, reported as a
/// fence wait failure with no hint of which node was at fault.
///
/// The fixture is the CPU one: it is a hybrid model with a tied Q6_K head, which
/// is exactly the shape that made the kernel expensive.
#[cfg(retro_vulkan)]
#[test]
fn wide_micro_batch_trains_without_losing_the_device_on_vulkan() {
    let _lock = common::serialize_models();
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let Some(model) = common::model_path_if_available() else {
        eprintln!("skipping: no CPU fixture, run scripts/fetch-cpu-fixture.sh");
        return;
    };
    const N_CTX: usize = 1024;
    const N_ROWS: usize = 2;
    let config = TrainConfig {
        n_ctx: N_CTX as u32,
        n_batch: N_CTX as u32,
        n_ubatch: 256,
        n_seq_max: 8,
        epochs: 1,
        learning_rate: 1.0e-5,
        device: Device::Gpu,
        ..TrainConfig::default()
    };
    let mut trainer = Trainer::new(model, config).expect("load the fixture on Vulkan");
    trainer
        .create_lora(&single_layer_lora())
        .expect("create Vulkan LoRA");
    let report = trainer.backend_report().expect("backend report");
    assert!(
        report.contains("cap_fused_sparse_ce: supported"),
        "the fused CE is what this guards; without it the test proves nothing:\n{report}"
    );

    // One row per sequence, trainable only over the last 128 positions: a long
    // prompt followed by a short completion, like a GRPO rollout.
    let vocab = trainer.vocab_size().expect("vocab size");
    let mut tokens = Vec::with_capacity(N_ROWS * N_CTX);
    let mut labels = Vec::with_capacity(N_ROWS * N_CTX);
    let mut weights = Vec::with_capacity(N_ROWS * N_CTX);
    for row in 0..N_ROWS {
        for pos in 0..N_CTX {
            let token = ((row * 7 + pos * 13) % (vocab - 16) + 8) as i32;
            tokens.push(token);
            let trainable = pos + 128 >= N_CTX && pos + 1 < N_CTX;
            labels.push(if trainable { token } else { -1 });
            weights.push(if trainable {
                1.0 / (N_ROWS * 128) as f32
            } else {
                0.0
            });
        }
    }
    let batch = retrograd::WeightedBatch {
        tokens,
        labels,
        weights,
        n_rows: N_ROWS,
        n_ctx: N_CTX,
        n_topk: 1,
    };
    let metrics = trainer
        .train_weighted(&batch, 0)
        .expect("a 256-token fused CE node must not lose the device");
    assert!(metrics.train_loss.is_finite(), "{metrics:?}");
}
