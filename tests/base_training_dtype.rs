//! The dtype refusals: the kernel table, not the optimizer name, decides
//! whether an adapter's storage is writable - and the refusal follows the
//! owner of each parameter, not the run's default optimizer.

mod common;

use common::base_training::*;

use retrograd::{LoraDtype, OptimizerKind, TargetSet, TrainablePolicy, TrainableSelector, Trainer};

/// The kernel table, not the optimizer name, is what decides: the default
/// F16 adapter is refused for Muon at load time rather than by `GGML_ABORT`
/// in the middle of the first step. AdamW and SGD are not refused.
#[test]
fn an_f32_only_optimizer_refuses_an_adapter_its_update_step_cannot_write() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let mut config = base_config(TrainablePolicy::Lora, OptimizerKind::Muon);
    config.trainable.selector = TrainableSelector::default();
    let mut trainer = Trainer::new(&model, config).expect("load trainer");

    let mut f16 = f32_lora();
    f16.dtype = LoraDtype::F16;
    trainer.create_lora(&f16).expect("create an f16 adapter");
    let error = trainer
        .prepare_optimizer()
        .expect_err("the muon kernel carries no F16 path");
    let message = error.to_string();
    assert!(message.contains("F32-only"), "{message}");
    assert!(
        message.contains("lora_a") || message.contains("lora_b"),
        "{message}"
    );
    let retry = trainer
        .prepare_optimizer()
        .expect_err("retry must remain safe");
    assert!(retry.to_string().contains("F32-only"), "{retry}");
}

/// The other side of the same table: SGD's step rounds a half-precision
/// store, so the default F16 adapter is marked rather than refused.
#[test]
fn sgd_marks_the_default_f16_adapter() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let mut config = base_config(TrainablePolicy::Lora, OptimizerKind::Sgd);
    config.trainable.selector = TrainableSelector::default();
    let mut trainer = Trainer::new(&model, config).expect("load trainer");

    let mut f16 = f32_lora();
    f16.dtype = LoraDtype::F16;
    trainer.create_lora(&f16).expect("create an f16 adapter");
    trainer
        .prepare_optimizer()
        .expect("sgd writes an f16 adapter");
}

/// The dtype refusal follows the owner of each parameter: the run is AdamW,
/// but the refusal comes from the parameter assigned to Muon.
#[test]
fn the_dtype_refusal_follows_the_owner_of_each_parameter() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let mut config = base_config(TrainablePolicy::Lora, OptimizerKind::AdamW);
    config.trainable.selector = TrainableSelector::default();

    let mut trainer = Trainer::new(&model, config).expect("load trainer");
    let mut f16 = f32_lora();
    f16.dtype = LoraDtype::F16;
    f16.targets = TargetSet::Patterns(vec!["blk.0.attn_q.weight".to_string()]);
    trainer.create_lora(&f16).expect("create an f16 adapter");
    // Unassigned, the whole run is AdamW's and F16 is writable.
    trainer
        .prepare_optimizer()
        .expect("adamw writes an f16 adapter");
    drop(trainer);

    let mut config = base_config(TrainablePolicy::Lora, OptimizerKind::AdamW);
    config.trainable.selector = TrainableSelector::default();
    let mut trainer = Trainer::new(&model, config).expect("load trainer");
    trainer.create_lora(&f16).expect("create an f16 adapter");
    trainer
        .set_optimizer_assignment(&[(
            "blk.0.attn_q.weight.lora_a".to_string(),
            OptimizerKind::Muon,
        )])
        .expect("declare one factor onto muon");
    let error = trainer
        .prepare_optimizer()
        .expect_err("the muon kernel carries no F16 path");
    let message = error.to_string();
    assert!(message.contains("muon"), "{message}");
    assert!(message.contains("F32-only"), "{message}");
}
