use retrograd_core::{CheckpointDtype, Device, GenerationKvDtype, KvDtype, MasterWeights};

use super::write_config;
use crate::*;

#[test]
fn an_omitted_or_unit_duty_cycle_normalizes_to_the_unthrottled_path() {
    // The two say the same thing - no limit - and collapsing them here is
    // what keeps a single disabled path in the runtime rather than one that
    // installs a limiter and then never sleeps.
    for training in ["", "[training]\nmax_gpu_duty_cycle=1.0\n"] {
        let (_tmp, file) = write_config(&format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n\
             [output]\npath='out.gguf'\n[lora]\n{training}[sft]\ndata='data.txt'\n"
        ));
        let loaded = load(&file).unwrap();
        assert_eq!(loaded.training.max_gpu_duty_cycle, None, "{training:?}");
    }

    let (_tmp, file) = write_config(concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nmax_gpu_duty_cycle=0.5\n",
        "[sft]\ndata='data.txt'\n",
    ));
    assert_eq!(load(&file).unwrap().training.max_gpu_duty_cycle, Some(0.5));
}

#[test]
fn a_cpu_device_accepts_a_duty_cycle_it_cannot_honour() {
    // `auto` can resolve to CPU too, so rejecting the document at parse
    // time would be wrong. The runtime keeps the requested value and its
    // report says `active: false, reason: cpu_backend` instead.
    let (_tmp, file) = write_config(concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\ndevice='cpu'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nmax_gpu_duty_cycle=0.25\n",
        "[sft]\ndata='data.txt'\n",
    ));
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.training.max_gpu_duty_cycle, Some(0.25));
    assert_eq!(loaded.training.device, Device::Cpu);
}

#[test]
fn training_gradient_clip_is_configurable() {
    let (_tmp, file) = write_config(concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nmax_grad_norm=0.5\nthreads=6\n",
        "[sft]\ndata='data.txt'\n",
    ));
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.training.max_grad_norm, 0.5);
    assert_eq!(loaded.training.threads, 6);
}

/// The fused cross-entropy is on with a bounded token chunk unless the file
/// says otherwise, and both knobs have to survive the TOML round trip: a
/// silently dropped key would look exactly like a feature that does not
/// work.
#[test]
fn chunked_ce_is_on_by_default_and_round_trips() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    let (_tmp, defaults) = write_config(&source(""));
    let loaded = load(&defaults).unwrap();
    assert!(loaded.training.chunked_cross_entropy);
    assert_eq!(
        loaded.training.chunked_ce_seq_chunk,
        retrograd_core::DEFAULT_CE_SEQ_CHUNK
    );

    let (_tmp, tuned) = write_config(&source(concat!(
        "chunked_cross_entropy=false\nchunked_ce_tiles=4\n",
        "chunked_ce_seq_chunk=256\n",
    )));
    let loaded = load(&tuned).unwrap();
    assert!(!loaded.training.chunked_cross_entropy);
    assert_eq!(loaded.training.chunked_ce_tiles, 4);
    assert_eq!(loaded.training.chunked_ce_seq_chunk, 256);
}

/// The in-place `grad_h` write follows `chunked_ce_seq_chunk` now, so the
/// key is rejected rather than accepted and ignored.
#[test]
fn the_offload_logsoftmax_key_is_rejected() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n\
         [training]\nchunked_ce_offload_logsoftmax=true\n[sft]\ndata='data.txt'\n",
    );
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("chunked_ce_offload_logsoftmax"), "{error}");
}

/// A 16-bit checkpoint in a run that retains no checkpoints is a request for
/// less precision that nothing would honour, and no artifact of the run
/// would show it was dropped.
#[test]
fn a_16bit_checkpoint_dtype_needs_checkpointing() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    let (_tmp, orphan) = write_config(&source("checkpoint_dtype='f16'\n"));
    let error = load(&orphan).unwrap_err().to_string();
    assert!(error.contains("checkpoint_dtype"), "{error}");

    let (_tmp, paired) = write_config(&source(
        "gradient_checkpointing=true\ncheckpoint_dtype='f16'\n",
    ));
    assert_eq!(
        load(&paired).unwrap().training.checkpoint_dtype,
        CheckpointDtype::F16
    );

    // F32 is the default, so naming it explicitly is not a request for
    // anything and must not depend on checkpointing.
    let (_tmp, explicit) = write_config(&source("checkpoint_dtype='f32'\n"));
    assert_eq!(
        load(&explicit).unwrap().training.checkpoint_dtype,
        CheckpointDtype::F32
    );
}

#[test]
fn gradient_checkpointing_is_opt_in_and_validates_its_interval() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    let (_tmp, defaults) = write_config(&source(""));
    let loaded = load(&defaults).unwrap();
    assert!(!loaded.training.gradient_checkpointing);
    // Not 1: a checkpoint on every layer is the largest retained term
    // checkpointing can produce, for the same extra forward.
    assert_eq!(
        loaded.training.checkpoint_every_n_layers,
        retrograd_core::DEFAULT_CHECKPOINT_STRIDE
    );

    let (_tmp, enabled) = write_config(&source(
        "gradient_checkpointing=true\ncheckpoint_every_n_layers=3\n",
    ));
    let loaded = load(&enabled).unwrap();
    assert!(loaded.training.gradient_checkpointing);
    assert_eq!(loaded.training.checkpoint_every_n_layers, 3);

    let (_tmp, invalid) = write_config(&source("checkpoint_every_n_layers=0\n"));
    assert!(
        load(&invalid)
            .unwrap_err()
            .to_string()
            .contains("checkpoint_every_n_layers")
    );
}

#[test]
fn fast_sampling_context_defaults_to_fast_and_can_be_disabled() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n{training}[sft]\ndata='data.txt'\n"
        )
    };
    for (training, expected) in [
        ("", true),
        ("[training]\nfast_sampling_context=false\n", false),
        ("[training]\nfast_sampling_context=true\n", true),
    ] {
        let (_tmp, file) = write_config(&source(training));
        let loaded = load(&file).unwrap();
        assert_eq!(
            loaded.training.fast_generation_context, expected,
            "{training:?}"
        );
    }
}

#[test]
fn training_kv_dtype_is_f16_by_default_and_accepts_f32() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    // The half-precision cache is the default: it halves the one term that
    // grows with the context, and the runtime probes the device before
    // applying it rather than assuming.
    let (_tmp, defaults) = write_config(&source(""));
    assert_eq!(load(&defaults).unwrap().training.kv_dtype, KvDtype::F16);

    let (_tmp, f32) = write_config(&source("kv_dtype='f32'\n"));
    assert_eq!(load(&f32).unwrap().training.kv_dtype, KvDtype::F32);

    let (_tmp, invalid) = write_config(&source("kv_dtype='bf16'\n"));
    assert!(load(&invalid).unwrap_err().to_string().contains("kv_dtype"));
}

#[test]
fn training_checkpoint_dtype_defaults_to_f32_and_rejects_unknown_precisions() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    // The bit-exact recompute stays the default: narrowing costs real gradient
    // fidelity, so it must be asked for.
    let (_tmp, defaults) = write_config(&source(""));
    assert_eq!(
        load(&defaults).unwrap().training.checkpoint_dtype,
        CheckpointDtype::F32
    );

    for (spelling, expected) in [
        ("f16", CheckpointDtype::F16),
        ("bf16", CheckpointDtype::Bf16),
    ] {
        let (_tmp, file) = write_config(&source(&format!(
            "gradient_checkpointing=true\ncheckpoint_dtype='{spelling}'\n"
        )));
        assert_eq!(load(&file).unwrap().training.checkpoint_dtype, expected);
    }

    // A silently ignored precision would read as a memory win that never
    // happened, so an unknown spelling has to fail loudly.
    let (_tmp, invalid) = write_config(&source(
        "gradient_checkpointing=true\ncheckpoint_dtype='q8_0'\n",
    ));
    assert!(
        load(&invalid)
            .unwrap_err()
            .to_string()
            .contains("checkpoint_dtype")
    );
}

/// The sampling cache stays F16 unless asked, and a quantized one is refused
/// where the generation context would inherit the optimizer's cache instead.
#[test]
fn generation_kv_dtype_defaults_to_f16_and_needs_the_fast_context_to_quantize() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    let (_tmp, defaults) = write_config(&source(""));
    assert_eq!(
        load(&defaults).unwrap().training.generation_kv_dtype,
        GenerationKvDtype::F16
    );

    for (spelling, expected) in [
        ("q8_0", GenerationKvDtype::Q8_0),
        ("q4_0", GenerationKvDtype::Q4_0),
    ] {
        let (_tmp, file) = write_config(&source(&format!("generation_kv_dtype='{spelling}'\n")));
        assert_eq!(load(&file).unwrap().training.generation_kv_dtype, expected);

        let (_tmp, inherited) = write_config(&source(&format!(
            "fast_sampling_context=false\ngeneration_kv_dtype='{spelling}'\n"
        )));
        let error = load(&inherited).unwrap_err().to_string();
        assert!(error.contains("fast_sampling_context"), "{error}");
    }

    // F16 is what the fast context already used, so naming it asks for nothing.
    let (_tmp, explicit) = write_config(&source(
        "fast_sampling_context=false\ngeneration_kv_dtype='f16'\n",
    ));
    assert_eq!(
        load(&explicit).unwrap().training.generation_kv_dtype,
        GenerationKvDtype::F16
    );

    let (_tmp, invalid) = write_config(&source("generation_kv_dtype='q5_1'\n"));
    let error = load(&invalid).unwrap_err().to_string();
    assert!(error.contains("generation_kv_dtype"), "{error}");
}

/// `master_weights` defaults to `auto` and rejects unknown spellings.
#[test]
fn training_master_weights_defaults_to_auto_and_rejects_unknown_spellings() {
    let source = |training: &str| {
        format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}[sft]\ndata='data.txt'\n"
        )
    };

    let (_tmp, defaults) = write_config(&source(""));
    assert_eq!(
        load(&defaults).unwrap().training.master_weights,
        MasterWeights::Auto
    );

    for (spelling, expected) in [
        ("f32", MasterWeights::F32),
        ("off", MasterWeights::Off),
        ("auto", MasterWeights::Auto),
    ] {
        let (_tmp, file) = write_config(&source(&format!("master_weights='{spelling}'\n")));
        assert_eq!(load(&file).unwrap().training.master_weights, expected);
    }

    let (_tmp, invalid) = write_config(&source("master_weights='bf16'\n"));
    assert!(
        load(&invalid)
            .unwrap_err()
            .to_string()
            .contains("master_weights")
    );
}

#[test]
fn training_and_lora_values_are_rejected_before_model_loading() {
    let cases = [
        ("ctx=0", "training.ctx must be greater than zero"),
        (
            "micro_batch=0",
            "training.micro_batch must be greater than zero",
        ),
        (
            "gradient_accumulation=0",
            "training.gradient_accumulation must be greater than zero",
        ),
        // 96 tokens per step does not tile a 128-token context.
        (
            "micro_batch=48\ngradient_accumulation=2",
            "must be a multiple of the optimizer window",
        ),
        ("lr=0.0", "lr must be finite"),
        ("lr=nan", "lr must be finite"),
        ("weight_decay=-0.1", "weight_decay"),
        ("weight_decay=nan", "weight_decay"),
        ("weight_decay=1.5", "weight_decay must be at most 1"),
        ("max_grad_norm=0.0", "max_grad_norm"),
        ("max_grad_norm=-1.0", "max_grad_norm"),
        ("max_grad_norm=nan", "max_grad_norm"),
        // Zero is not a spelling for pause: the run-control pause operation
        // is already the safe way to stop a live run.
        ("max_gpu_duty_cycle=0.0", "max_gpu_duty_cycle"),
        ("max_gpu_duty_cycle=-0.5", "max_gpu_duty_cycle"),
        ("max_gpu_duty_cycle=1.5", "max_gpu_duty_cycle"),
        ("max_gpu_duty_cycle=nan", "max_gpu_duty_cycle"),
        ("max_gpu_duty_cycle=inf", "max_gpu_duty_cycle"),
    ];
    for (training, expected) in cases {
        let source = format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[training]\n{training}\n[sft]\ndata='data.txt'\n"
        );
        let (_tmp, file) = write_config(&source);
        let error = load(&file).unwrap_err();
        assert!(error.to_string().contains(expected), "{training}: {error}");
    }

    for alpha in ["0.0", "-1.0", "nan"] {
        let source = format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\nalpha={alpha}\n[sft]\ndata='data.txt'\n"
        );
        let (_tmp, file) = write_config(&source);
        assert!(load(&file).unwrap_err().to_string().contains("lora.alpha"));
    }
}

/// An optimizer window below `ctx` turns one rollout into several steps,
/// most of them over prompt positions carrying no label, and the policy
/// leaves its trust region inside the first update. So a rollout algorithm
/// pins `gradient_accumulation` to `ctx / micro_batch`. SFT is unaffected:
/// there a row is a document, and stepping through it several times is the
/// point.
#[test]
fn a_rollout_algorithm_pins_the_optimizer_step_to_the_trained_window() {
    let grpo = concat!(
        "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nprompts_per_update=2\ngroup_size=4\ngrpo_epochs=1\n",
        "clip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n",
        "[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let ppo = concat!(
        "[ppo]\nprompts='p.jsonl'\nreward_command=['r']\n",
        "updates=1\nrollout_batch_size=2\nppo_epochs=1\n",
        "clip_range=0.2\nkl_coefficient=0.0\n",
        "[ppo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=8\nseed=1\n",
    );
    let source = |algorithm: &str, section: &str, accumulation: &str| {
        format!(
            "[run]\nalgorithm='{algorithm}'\n[model]\npath='model.gguf'\n\
             [output]\npath='out.gguf'\n[lora]\n[training]\nctx=256\n\
             micro_batch=4\n{accumulation}{section}"
        )
    };

    for (algorithm, section) in [("grpo", grpo), ("ppo", ppo)] {
        let (_tmp, file) = write_config(&source(algorithm, section, "gradient_accumulation=16\n"));
        let error = load(&file).unwrap_err().to_string();
        assert!(error.contains("one optimizer step per rollout"), "{error}");
        assert!(
            error.contains("pinned to ctx / micro_batch = 64"),
            "{error}"
        );

        // Omitted, it resolves to the only admissible value.
        let (_tmp, file) = write_config(&source(algorithm, section, ""));
        let loaded = load(&file).unwrap_or_else(|error| panic!("{algorithm}: {error}"));
        assert_eq!(loaded.training.n_batch, 256);
        assert_eq!(loaded.training.gradient_accumulation(), 64);
    }

    // SFT keeps its accumulation window as a free parameter.
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n\
         [training]\nctx=256\nmicro_batch=4\ngradient_accumulation=16\n\
         [sft]\ndata='data.txt'\n",
    );
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.training.n_batch, 64);
}
