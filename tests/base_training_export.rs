//! The exports: the standalone model GGUF, the trainable bundle, and the
//! composite pair a hybrid run publishes - each reloaded into a fresh trainer,
//! and each refusal that keeps an incomplete artifact from being written.

mod common;

use common::base_training::*;

use retrograd::checkpoint;
use retrograd::{
    Device, OptimizerKind, TensorDtype, TrainablePolicy, TrainableSelector, Trainer, resolve_base,
    tensor_inventory,
};

/// The composite export, reloaded. This proves the *published* pair carries
/// both halves: the bundle plus the adapter written beside it, loaded into a
/// trainer that never saw the run.
///
/// Each half is loaded alone on purpose: either reproduces neither the run nor
/// the base model, which is why an adapter-only export of a hybrid run is
/// refused rather than written.
#[test]
fn a_hybrid_composite_export_reloads_into_the_run_it_came_from() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("hybrid-export");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Hybrid);

    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Hybrid, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the norms");
    trainer.create_lora(&f32_lora()).expect("create adapter");
    let cold = scores(&mut trainer);
    train_once(&mut trainer);
    let trained = scores(&mut trainer);
    assert!(
        deviation(&cold, &trained) > 0.0,
        "the run has to move the model for the reload to mean anything"
    );

    // The `output.kind = "trainable"` shape for a policy with an adapter:
    // the bundle at the configured path, the adapter beside it.
    let bundle = root.join("result.gguf");
    let adapter = retrograd::run::trainable_adapter_sibling(&bundle);
    trainer.save_trainable(&bundle).expect("write the bundle");
    trainer.save_lora(&adapter).expect("write the adapter");
    drop(trainer);
    assert!(bundle.is_file() && adapter.is_file());

    let mut reloaded = Trainer::new(
        &model,
        base_config(TrainablePolicy::Hybrid, OptimizerKind::AdamW),
    )
    .expect("load a fresh trainer");
    reloaded
        .declare_trainable_set(&set)
        .expect("the same selection");
    // Base half alone: a bundle without its sibling is a different model.
    reloaded.load_trainable(&bundle).expect("load the bundle");
    let base_only = scores(&mut reloaded);
    assert!(deviation(&base_only, &trained) > 0.0);
    assert!(deviation(&base_only, &cold) > 0.0);

    reloaded.load_lora(&adapter).expect("load the adapter");
    assert_eq!(deviation(&trained, &scores(&mut reloaded)), 0.0);

    // The other half alone is equally incomplete: the adapter, into a trainer
    // whose norms are the base model's.
    let mut adapter_only = Trainer::new(
        &model,
        base_config(TrainablePolicy::Hybrid, OptimizerKind::AdamW),
    )
    .expect("load a fresh trainer");
    adapter_only
        .declare_trainable_set(&set)
        .expect("the same selection");
    adapter_only.load_lora(&adapter).expect("load the adapter");
    assert!(deviation(&scores(&mut adapter_only), &trained) > 0.0);
}

/// A bundle whose tensor list is not the run's resolved set is refused before
/// any weight moves: a partial restore resumes from a model that is neither the
/// checkpoint's nor the base's.
#[test]
fn a_trainable_bundle_must_match_the_run_it_is_restored_into() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("bundle-mismatch");
    let root = tmp.path();
    let selected = names(&resolved_norms(&model));
    assert!(selected.len() > 1, "the fixture carries several norms");

    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    trainer.set_trainable_base(&selected).expect("select");
    train_once(&mut trainer);
    let bundle = root.join("trainable.gguf");
    trainer.save_trainable(&bundle).expect("write the bundle");
    drop(trainer);

    let mut narrowed = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    narrowed
        .set_trainable_base(&selected[..1])
        .expect("select fewer");
    let error = narrowed
        .load_trainable(&bundle)
        .expect_err("the bundle carries tensors this run does not train");
    assert!(error.to_string().contains("unexpected"), "{error}");

    // A LoRA run has no bundle to write at all.
    let mut lora_only = Trainer::new(
        &model,
        base_config(TrainablePolicy::Lora, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    lora_only.create_lora(&f32_lora()).expect("create adapter");
    let error = lora_only
        .save_trainable(root.join("empty.gguf"))
        .expect_err("a lora run trains no base tensor");
    assert!(error.to_string().contains("no base tensor"), "{error}");

    // And the bundle is not an adapter: loading it as one is refused rather
    // than producing an adapter of whatever happened to parse.
    let error = lora_only
        .load_lora(&bundle)
        .expect_err("a bundle is not an adapter");
    assert!(!error.to_string().is_empty());
}

/// The standalone model export: the exported GGUF is the run, opened with the
/// exported path and nothing else. Both directions are asserted: reloading it
/// must match the trained run, and the source must still match the cold one.
#[test]
fn a_model_export_is_the_run_and_needs_nothing_beside_it() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("model-export");
    let root = tmp.path();
    let config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    let cold = scores(&mut trainer);
    train_once(&mut trainer);
    let trained = scores(&mut trainer);
    assert!(
        deviation(&cold, &trained) > 0.0,
        "the run has to move the model for the reload to mean anything"
    );

    let exported = root.join("trained-model.gguf");
    trainer.save_model(&exported).expect("write the model");
    drop(trainer);
    assert!(exported.is_file());
    // The source file is untouched; only its metadata is re-read.
    assert_ne!(
        checkpoint::fingerprint_file(&exported).expect("fingerprint the export"),
        checkpoint::fingerprint_file(&model).expect("fingerprint the fixture"),
    );

    // Opened as a model in its own right; the selection resolves against the
    // exported file's own inventory.
    let reloaded_set = resolved_norm_set(&exported, TrainablePolicy::Partial);
    assert_eq!(names(&reloaded_set.entries), names(&set.entries));
    let mut reloaded = Trainer::new(&exported, config.clone()).expect("load the exported model");
    reloaded
        .declare_trainable_set(&reloaded_set)
        .expect("the same selection");
    assert_eq!(deviation(&trained, &scores(&mut reloaded)), 0.0);
    drop(reloaded);

    // And it is not the model it was trained from.
    let mut source = Trainer::new(&model, config).expect("load the fixture again");
    source
        .declare_trainable_set(&set)
        .expect("the same selection");
    assert_eq!(deviation(&cold, &scores(&mut source)), 0.0);
}

/// `lora` and `hybrid` are refused: a standalone GGUF holds weights, and an
/// adapter is not in them.
#[test]
fn a_model_export_refuses_what_it_would_have_to_leave_out() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("model-export-refusals");
    let root = tmp.path();

    let mut lora_only = Trainer::new(
        &model,
        base_config(TrainablePolicy::Lora, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    lora_only.create_lora(&f32_lora()).expect("create adapter");
    let error = lora_only
        .save_model(root.join("lora.gguf"))
        .expect_err("a lora run changes no weight");
    assert!(error.to_string().contains("no base tensor"), "{error}");

    let mut hybrid = Trainer::new(
        &model,
        base_config(TrainablePolicy::Hybrid, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    hybrid
        .declare_trainable_set(&resolved_norm_set(&model, TrainablePolicy::Hybrid))
        .expect("select the norms");
    hybrid.create_lora(&f32_lora()).expect("create adapter");
    let error = hybrid
        .save_model(root.join("hybrid.gguf"))
        .expect_err("the adapter would be dropped");
    assert!(error.to_string().contains("merging an adapter"), "{error}");
    assert!(!root.join("hybrid.gguf").exists());
}

/// The published base-only export, reloaded into a fresh trainer.
#[test]
fn a_published_base_bundle_reloads_into_a_trainer_that_never_saw_the_run() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("partial-export");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    let config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    let cold = scores(&mut trainer);
    train_once(&mut trainer);
    let trained = scores(&mut trainer);
    assert!(
        deviation(&cold, &trained) > 0.0,
        "the run has to move the model for the reload to mean anything"
    );

    let bundle = root.join("result.gguf");
    trainer.save_trainable(&bundle).expect("write the bundle");
    drop(trainer);
    assert!(bundle.is_file());
    // No adapter beside it: this run has none.
    assert!(!retrograd::run::trainable_adapter_sibling(&bundle).exists());

    let mut reloaded = Trainer::new(&model, config).expect("load a fresh trainer");
    reloaded
        .declare_trainable_set(&set)
        .expect("the same selection");
    assert!(
        deviation(&cold, &scores(&mut reloaded)) == 0.0,
        "a fresh trainer already differs from the cold run"
    );
    reloaded.load_trainable(&bundle).expect("load the bundle");
    assert_eq!(
        deviation(&trained, &scores(&mut reloaded)),
        0.0,
        "the published bundle is not the run it came from"
    );
}

/// The model export on the generated fixture: what the `qwen2` row's
/// `exports_model = true` claims.
#[test]
fn a_model_export_of_the_generated_fixture_is_the_run_it_came_from() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("tiny-model-export");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    let config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);

    let inventory = tensor_inventory(&model, Device::Cpu).expect("inventory");
    assert!(
        retrograd::architecture_exports_model(&inventory.architecture),
        "the row for '{}' does not grant a model export",
        inventory.architecture
    );

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    let cold = scores(&mut trainer);
    train_once(&mut trainer);
    let trained = scores(&mut trainer);
    assert!(deviation(&cold, &trained) > 0.0);

    let exported = root.join("trained-model.gguf");
    trainer.save_model(&exported).expect("write the model");
    drop(trainer);
    assert!(exported.is_file());

    let reloaded_set = resolved_norm_set(&exported, TrainablePolicy::Partial);
    assert_eq!(names(&reloaded_set.entries), names(&set.entries));
    let mut reloaded = Trainer::new(&exported, config.clone()).expect("load the exported model");
    reloaded
        .declare_trainable_set(&reloaded_set)
        .expect("the same selection");
    assert_eq!(deviation(&trained, &scores(&mut reloaded)), 0.0);
    drop(reloaded);

    let mut source = Trainer::new(&model, config).expect("load the fixture again");
    source
        .declare_trainable_set(&set)
        .expect("the same selection");
    assert_eq!(deviation(&cold, &scores(&mut source)), 0.0);
}

/// The model export on a real Qwen3.5 file: what the `qwen35` row's
/// `exports_model = true` claims, on the architecture that asked for it.
///
/// Its matrices are BF16, so this is also the only export case where a
/// *changed* half-precision weight is written and read back. The selection is
/// therefore not the norms-only one the other export cases use: the last three
/// blocks' fused QKV comes with it, which on this hybrid is two delta-net
/// blocks' worth of BF16 beside the F32 norms.
///
/// Run once per device this build can reach: the writer reads every weight
/// back out of wherever the run kept it, and a hybrid's is the case the
/// generated fixture cannot stand in for.
///
/// Opt-in: no Qwen3.5 fixture is generated or downloaded here, so this skips
/// unless `RETRO_QWEN3NEXT_TEST_MODEL` points at one.
#[test]
fn a_model_export_of_a_real_hybrid_is_the_run_it_came_from() {
    hybrid_model_export(Device::Cpu);
    if common::gpu_device_present() {
        hybrid_model_export(Device::Gpu);
    } else {
        eprintln!("skipping the qwen35 model export on the device: no GPU device");
    }
}

fn hybrid_model_export(device: Device) {
    let family = common::RECURRENT_FAMILIES
        .iter()
        .find(|family| family.family == "gated_delta_net")
        .expect("the gated delta net fixture definition");
    let Some(model) = family.path_if_available() else {
        eprintln!(
            "skipping the qwen35 model export: no model at {} (set {})",
            family.path().display(),
            family.env
        );
        return;
    };
    let _guard = common::serialize_models();
    let tmp = common::scratch(&format!("hybrid-model-export-{device:?}"));
    let root = tmp.path();

    let inventory = tensor_inventory(&model, device).expect("inventory");
    assert_eq!(inventory.architecture, "qwen35");
    assert!(
        retrograd::architecture_exports_model(&inventory.architecture),
        "the row for '{}' does not grant a model export",
        inventory.architecture
    );

    // A model export is the size of the model, and this one is a real file:
    // skipping beats filling the scratch filesystem.
    let required = std::fs::metadata(&model).expect("stat the model").len();
    let free = retrograd::checkpoint::free_space(root).expect("free space");
    if free < required {
        eprintln!(
            "skipping the qwen35 model export: {} needs {required} bytes and has {free}",
            root.display()
        );
        return;
    }

    let selector = TrainableSelector {
        layers: retrograd::LayerRange::Last(3),
        modules: vec!["attn_qkv".to_string()],
        norms: true,
        ..Default::default()
    };
    let mut config = base_config_on(device, TrainablePolicy::Partial, OptimizerKind::AdamW);
    config.trainable.selector = selector.clone();
    let set = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect("a BF16 hybrid has a partial training path");
    assert!(
        set.entries
            .iter()
            .any(|entry| entry.dtype == TensorDtype::BF16),
        "the selection carries no half-precision weight, so the export would \
         only prove the F32 path: {:?}",
        names(&set.entries)
    );

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the hybrid's norms and fused QKV");
    if device == Device::Gpu {
        // Otherwise the device column would be the host column again, and the
        // writer's read-back off the device would go unexercised.
        let report = trainer.memory_report().expect("memory report");
        assert!(
            !report.base_trainable_on_host,
            "the selected base tensors did not land on the device: {report:?}"
        );
    }
    let cold = scores(&mut trainer);
    // One row, not a whole text: every step here is a 0.8B forward and
    // backward, and the export does not care how far the run went. The row is
    // the context llama.cpp *allocated*, which for this architecture is not
    // the one the configuration asked for.
    let n_ctx = trainer.context_size().expect("the effective context");
    let mut tokens = trainer
        .tokenize_text(&TEXT.repeat(n_ctx / 8 + 8))
        .expect("tokenize");
    assert!(
        tokens.len() > n_ctx,
        "{} tokens for a context of {n_ctx}",
        tokens.len()
    );
    tokens.truncate(n_ctx + 1);
    trainer.train_tokens(&tokens).expect("training run");
    let trained = scores(&mut trainer);
    assert!(
        deviation(&cold, &trained) > 0.0,
        "the run has to move the model for the export to mean anything"
    );

    let exported = root.join("trained-model.gguf");
    trainer.save_model(&exported).expect("write the model");
    drop(trainer);
    assert_eq!(
        std::fs::metadata(&exported).expect("stat the export").len(),
        required,
        "a model export is the file it was loaded from, tensor list included"
    );

    let reloaded_inventory = tensor_inventory(&exported, device).expect("inventory");
    let reloaded_set = resolve_base(&reloaded_inventory, TrainablePolicy::Partial, &selector)
        .expect("the exported model resolves the same selection");
    assert_eq!(names(&reloaded_set.entries), names(&set.entries));
    let mut reloaded = Trainer::new(&exported, config.clone()).expect("load the exported model");
    reloaded
        .declare_trainable_set(&reloaded_set)
        .expect("the same selection");
    assert_eq!(
        deviation(&trained, &scores(&mut reloaded)),
        0.0,
        "the exported model is not the run it came from"
    );
    drop(reloaded);

    // The source file is untouched: the run owns its buffers.
    let mut source = Trainer::new(&model, config).expect("load the model again");
    source
        .declare_trainable_set(&set)
        .expect("the same selection");
    assert_eq!(
        deviation(&cold, &scores(&mut source)),
        0.0,
        "the run wrote back into the file it was loaded from"
    );
}

/// The same export, from a run whose weights live on the device: every weight
/// the writer emits must come back off the device.
///
/// Both trainers run on the device: scoring is not bit-identical across
/// backends, so the reload happens on the device too.
#[test]
fn a_model_export_of_a_device_resident_run_is_the_run_it_came_from() {
    let model = tiny_fixture!();
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device");
        return;
    }
    let _guard = common::serialize_models();
    let tmp = common::scratch("tiny-model-export-gpu");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    let config = base_config_on(Device::Gpu, TrainablePolicy::Partial, OptimizerKind::AdamW);

    let inventory = tensor_inventory(&model, Device::Gpu).expect("inventory");
    assert!(
        retrograd::architecture_exports_model(&inventory.architecture),
        "the row for '{}' does not grant a model export",
        inventory.architecture
    );

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    // The selected weights are on the device, which is the point of the case.
    let report = trainer.memory_report().expect("memory report");
    assert!(
        !report.base_trainable_on_host,
        "the selected base tensors did not land on the device: {report:?}"
    );

    let cold = scores(&mut trainer);
    train_once(&mut trainer);
    let trained = scores(&mut trainer);
    assert!(
        deviation(&cold, &trained) > 0.0,
        "the run has to move the model for the export to mean anything"
    );

    let exported = root.join("trained-model.gguf");
    trainer.save_model(&exported).expect("write the model");
    drop(trainer);
    assert!(exported.is_file());

    let reloaded_set = resolved_norm_set(&exported, TrainablePolicy::Partial);
    assert_eq!(names(&reloaded_set.entries), names(&set.entries));
    let mut reloaded = Trainer::new(&exported, config.clone()).expect("load the exported model");
    reloaded
        .declare_trainable_set(&reloaded_set)
        .expect("the same selection");
    assert_eq!(
        deviation(&trained, &scores(&mut reloaded)),
        0.0,
        "the exported model is not the run it came from"
    );
    drop(reloaded);

    // The source file is untouched.
    let mut source = Trainer::new(&model, config).expect("load the fixture again");
    source
        .declare_trainable_set(&set)
        .expect("the same selection");
    assert_eq!(deviation(&cold, &scores(&mut source)), 0.0);
}

/// The trainable bundle from a device-resident run: a different writer from
/// the model export, so the device read is a separate claim.
#[test]
fn a_trainable_bundle_of_a_device_resident_run_is_the_run_it_came_from() {
    let model = tiny_fixture!();
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device");
        return;
    }
    let _guard = common::serialize_models();
    let tmp = common::scratch("tiny-bundle-gpu");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    let config = base_config_on(Device::Gpu, TrainablePolicy::Partial, OptimizerKind::AdamW);

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    let cold = scores(&mut trainer);
    train_once(&mut trainer);
    let trained = scores(&mut trainer);
    assert!(deviation(&cold, &trained) > 0.0);

    let bundle = root.join("result.gguf");
    trainer.save_trainable(&bundle).expect("write the bundle");
    drop(trainer);

    let mut reloaded = Trainer::new(&model, config).expect("load a fresh trainer");
    reloaded
        .declare_trainable_set(&set)
        .expect("the same selection");
    assert_eq!(deviation(&cold, &scores(&mut reloaded)), 0.0);
    reloaded.load_trainable(&bundle).expect("load the bundle");
    assert_eq!(
        deviation(&trained, &scores(&mut reloaded)),
        0.0,
        "the published bundle is not the run it came from"
    );
}
