//! The trainable-policy boundary and the preflight, against a real GGUF.
//!
//! A resolved base set is marked, carries a gradient, and moves the model -
//! on a fixture whose weights are mapped read-only for every other run, so a
//! write that was not preceded by the writable-buffer load would fault rather
//! than drift. The source GGUF's bytes are checked afterwards: owning the
//! buffers is what keeps the file out of the update.
//!
//! The download fixture is Q4_K_M, so only its F32 norms are eligible:
//! selections are validated against the selected tensors, not the model's
//! dominant dtype.

mod common;

use common::base_training::*;

use retrograd::checkpoint;
use retrograd::{OptimizerKind, TrainablePolicy, Trainer};

#[test]
fn a_resolved_norm_set_is_marked_and_moves_the_model_without_touching_the_gguf() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let before_file = checkpoint::fingerprint_file(&model).expect("fingerprint the fixture");

    let entries = resolved_norms(&model);
    assert!(!entries.is_empty());
    let selected = names(&entries);

    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load a trainer with writable weights");
    // The mapping a LoRA run gets is PROT_READ, so a base update would fault on
    // it rather than drift. The load mode is invisible in every other field,
    // which is why the report names it.
    let report_text = trainer.backend_report().expect("backend report");
    assert!(
        report_text.contains("weight_storage: owned"),
        "the weights are still mapped read-only:\n{report_text}"
    );
    assert!(
        report_text.contains("trainable_policy: partial"),
        "{report_text}"
    );
    trainer
        .set_trainable_base(&selected)
        .expect("the resolver's names are the loader's names");

    trainer
        .train_preflight()
        .expect("preflight supports base weights");

    // The graph build compares what it marked with what was resolved,
    // and fails here rather than by training a quietly smaller set.
    trainer
        .prepare_optimizer()
        .expect("the marked set is the resolved set");

    let report = trainer.memory_report().expect("memory report");
    // Base weights are a slice of the loaded model, never an allocation on top.
    assert!(report.trainable_parameters_are_model_subset);
    assert!(report.trainable_parameter_bytes > 0);
    assert!(report.base_trainable_on_host);
    assert_eq!(
        report.device_bytes, 0,
        "CPU training must not consume a GPU budget"
    );
    assert_eq!(
        report.trainable_gradient_bytes,
        entries.iter().map(|entry| entry.n_elements).sum::<u64>() * 4
    );
    assert_eq!(
        report.optimizer_state_bytes,
        report.trainable_gradient_bytes * 2
    );

    let before = scores(&mut trainer);
    train_once(&mut trainer);
    let after = scores(&mut trainer);
    assert!(
        deviation(&before, &after) > 1.0e-4,
        "a norms-only update left the model where it was"
    );
    drop(trainer);

    // The mapping this run replaced is the one that made the file safe. With
    // owned buffers the update lands in memory and the GGUF is still the GGUF.
    assert_eq!(
        before_file,
        checkpoint::fingerprint_file(&model).expect("fingerprint the fixture again"),
        "base training rewrote the source model"
    );
}

/// The preflight reports each selected family in the selector's vocabulary,
/// and the loss path it preflighted. The fixture ties its projection, so the
/// fused path is the only one it reaches.
#[test]
fn the_preflight_audits_each_selected_family_and_names_the_loss_path() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let selected = names(&resolved_norms(&model));

    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load a trainer with writable weights");
    trainer
        .set_trainable_base(&selected)
        .expect("the resolver's names are the loader's names");

    let backend = trainer.backend_report().expect("backend report");
    assert!(backend.contains("loss_path: fused"), "{backend}");

    let preflight = trainer.train_preflight().expect("preflight the base graph");
    assert!(preflight.contains("loss_path: fused"), "{preflight}");
    assert!(preflight.contains("trainable_families:"), "{preflight}");
    assert!(
        preflight.contains(&format!(
            "norms: {} tensor(s), backward ready",
            selected.len()
        )),
        "{preflight}"
    );
}

#[test]
fn a_base_policy_refuses_to_train_before_its_set_is_declared() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    let error = trainer
        .train_preflight()
        .expect_err("preflight needs a declared set");
    assert!(error.to_string().contains("trainable set"), "{error}");
    let error = trainer
        .prepare_optimizer()
        .expect_err("an undeclared set is not an empty one");
    assert!(error.to_string().contains("trainable set"), "{error}");
}

#[test]
fn a_name_the_model_does_not_carry_is_refused_at_the_boundary() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    let error = trainer
        .set_trainable_base(&["blk.0.attn_nope.weight".to_string()])
        .expect_err("the runtime validates the resolver's answer against the model");
    assert!(error.to_string().contains("attn_nope"), "{error}");
}

#[test]
fn a_lora_run_takes_no_base_set() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Lora, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    let error = trainer
        .set_trainable_base(&["output_norm.weight".to_string()])
        .expect_err("a lora policy trains no base tensor");
    assert!(error.to_string().contains("no base tensor"), "{error}");
    // The counterpart of the base run's assertion: a LoRA run keeps the
    // read-only mapping, which is what makes it safe to share the page cache.
    let report_text = trainer.backend_report().expect("backend report");
    assert!(
        report_text.contains("weight_storage: mapped"),
        "a lora run paid for owned weight buffers:\n{report_text}"
    );
    // ... and the empty declaration every caller may make is not an error.
    trainer.set_trainable_base(&[]).expect("nothing to declare");
}

#[test]
fn a_base_set_must_be_nonempty_and_unique() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    let error = trainer.set_trainable_base(&[]).expect_err("empty base set");
    assert!(error.to_string().contains("non-empty"), "{error}");
    let name = names(&resolved_norms(&model))[0].clone();
    let error = trainer
        .set_trainable_base(&[name.clone(), name])
        .expect_err("duplicate base tensor");
    assert!(error.to_string().contains("duplicate"), "{error}");
}

#[test]
fn the_policy_checks_whether_an_adapter_belongs_to_the_trainable_set() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let selected = names(&resolved_norms(&model));
    for policy in [TrainablePolicy::Hybrid, TrainablePolicy::Partial] {
        let mut trainer =
            Trainer::new(&model, base_config(policy, OptimizerKind::AdamW)).expect("load trainer");
        trainer.set_trainable_base(&selected).expect("select norms");
        let error = trainer
            .with_reference_policy(|_| Ok(()))
            .expect_err("disabling LoRA cannot freeze trainable base weights");
        assert!(
            error.to_string().contains("separate frozen model"),
            "{error}"
        );
        if policy == TrainablePolicy::Partial {
            trainer.create_lora(&f32_lora()).expect("create adapter");
        }
        for _ in 0..2 {
            let error = trainer
                .prepare_optimizer()
                .expect_err("adapter and policy disagree");
            assert!(error.to_string().contains("hybrid"), "{error}");
        }
        if policy == TrainablePolicy::Hybrid {
            trainer
                .create_lora(&f32_lora())
                .expect("supply the missing adapter");
            trainer
                .prepare_optimizer()
                .expect("both parts can now train");
        }
    }
}
