//! Checkpoints and resume: what a base, hybrid or mixed-optimizer run carries,
//! and that a fresh trainer lands where the run left off.

mod common;

use common::base_training::*;

use retrograd::checkpoint::{self, Checkpoint};
use retrograd::{OptimizerKind, TrainablePolicy, TrainableSelector, Trainer};

#[test]
fn an_sgd_checkpoint_restores_its_schedule_into_a_fresh_trainer() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("sgd-resume");
    let root = tmp.path();

    let mut config = base_config(TrainablePolicy::Lora, OptimizerKind::Sgd);
    config.trainable.selector = TrainableSelector::default();
    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer.create_lora(&f32_lora()).expect("create lora");
    let step = train_once(&mut trainer);
    let state = root.join(format!("step-{step:012}.state"));
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("save");
    let saved = scores(&mut trainer);
    drop(trainer);

    let saved_record = Checkpoint::read(&state).expect("read");
    assert!(saved_record.scheduler.step > 0);

    let mut resumed = Trainer::new(&model, config).expect("load a fresh trainer");
    let expected = compatibility_for(&mut resumed, &model, "sgd");
    let info = resumed
        .load_checkpoint(&state, &expected)
        .expect("restore a zero-slot optimizer");
    // The adapter came back, so the scores do too - the assertion that the
    // restore reached the weights and not only the counters.
    assert!(info.had_optimizer_graph);
    assert_eq!(info.restored_optimizer_slots, 0);
    assert_eq!(deviation(&saved, &scores(&mut resumed)), 0.0);
    let restored_state = root.join("restored.state");
    resumed
        .save_checkpoint(&restored_state, &metadata(&model, step))
        .expect("save restored state");
    let restored = Checkpoint::read(&restored_state).expect("read restored state");
    assert_eq!(restored.optimizer, saved_record.optimizer);
    assert_eq!(restored.scheduler, saved_record.scheduler);
    assert_eq!(
        restored.rng.runtime_mt19937,
        saved_record.rng.runtime_mt19937
    );
}

/// The acceptance of the persistence half: train, save, resume, and land where
/// the run left off - not train alone.
///
/// A base run's result is the weights themselves, so the checkpoint carries a
/// trainable bundle of absolute values and no adapter, and a fresh trainer that
/// restores it reproduces the scores of the run that wrote it.
#[test]
fn a_partial_run_checkpoints_its_base_weights_and_resumes_where_it_stopped() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("partial-resume");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    let selected = names(&set.entries);

    let config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);
    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    let step = train_once(&mut trainer);
    let state = root.join(format!("step-{step:012}.state"));
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("a base run publishes its weights");
    let saved = scores(&mut trainer);
    drop(trainer);

    let record = Checkpoint::read(&state).expect("read the base checkpoint");
    assert_eq!(record.manifest.trainable_policy, "partial");
    // No adapter, and no sibling GGUF either: the name every helper reads as
    // "the adapter" must not resolve to a file no adapter loader accepts.
    assert!(record.manifest.adapter.is_none());
    assert!(!state.join(checkpoint::ADAPTER_FILE).exists());
    assert!(!root.join(format!("step-{step:012}.gguf")).exists());

    let bundle = record.manifest.trainable.as_ref().expect("a base bundle");
    assert!(!bundle.signature.is_empty());
    assert_eq!(
        bundle.bytes,
        std::fs::metadata(state.join(&bundle.file)).unwrap().len()
    );
    assert_eq!(
        bundle.fingerprint,
        checkpoint::fingerprint_file(&state.join(&bundle.file)).unwrap()
    );
    let mut declared: Vec<&str> = bundle.tensors.iter().map(|t| t.name.as_str()).collect();
    declared.sort();
    let mut expected_names: Vec<&str> = selected.iter().map(String::as_str).collect();
    expected_names.sort();
    assert_eq!(declared, expected_names);
    assert!(
        bundle
            .tensors
            .iter()
            .all(|t| t.role == "base" && t.dtype == "F32")
    );

    // The restore is the assertion: a fresh trainer holds the fixture's own
    // weights until the bundle is applied, so identical scores mean the values
    // travelled rather than the counters.
    let mut resumed = Trainer::new(&model, config).expect("load a fresh trainer");
    resumed
        .declare_trainable_set(&set)
        .expect("the same selection");
    let cold = scores(&mut resumed);
    assert!(
        deviation(&saved, &cold) > 0.0,
        "the fixture was already trained"
    );
    let expected = compatibility_for(&mut resumed, &model, "adamw");
    let info = resumed
        .load_checkpoint(&state, &expected)
        .expect("restore a base-weight checkpoint");
    assert_eq!(info.adapter, None);
    assert_eq!(info.trainable, Some(state.join(&bundle.file)));
    assert!(info.had_optimizer_graph);
    assert_eq!(info.restored_optimizer_slots, record.optimizer.slots.len());
    assert_eq!(deviation(&saved, &scores(&mut resumed)), 0.0);

    // And a different selection is refused rather than restored into: two
    // `partial` runs agree on the policy and can share nothing else.
    let mut narrowed = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load a third trainer");
    let mut narrower = set.clone();
    narrower.entries.truncate(1);
    narrowed
        .declare_trainable_set(&narrower)
        .expect("a narrower selection");
    let expected = compatibility_for(&mut narrowed, &model, "adamw");
    let error = narrowed
        .load_checkpoint(&state, &expected)
        .expect_err("a different resolved set is a different trajectory");
    assert!(error.to_string().contains("trainable set"), "{error}");
}

/// A hybrid run trains both halves, and its checkpoint carries both. The
/// adapter alone would be a file a loader cannot tell is incomplete.
#[test]
fn a_hybrid_checkpoint_carries_the_adapter_and_the_base_bundle() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("hybrid-checkpoint");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Hybrid);
    let selected = names(&set.entries);

    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Hybrid, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the norms");
    trainer.create_lora(&f32_lora()).expect("create adapter");
    let step = train_once(&mut trainer);
    let state = root.join("checkpoint.state");
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("a hybrid run publishes both halves");
    let saved = scores(&mut trainer);
    drop(trainer);

    let record = Checkpoint::read(&state).expect("read the hybrid checkpoint");
    assert_eq!(record.manifest.trainable_policy, "hybrid");
    assert!(record.manifest.adapter.is_some());
    assert!(record.manifest.trainable.is_some());
    assert!(state.join(checkpoint::ADAPTER_FILE).is_file());
    assert!(state.join(checkpoint::TRAINABLE_FILE).is_file());
    // The optimizer slots cover both families, which is what makes the
    // composite restore meaningful rather than an adapter reload beside it.
    let owners: Vec<&str> = record
        .optimizer
        .slots_in(checkpoint::SlotScope::Parameter)
        .map(|slot| slot.owner.as_str())
        .collect();
    assert!(owners.iter().any(|owner| owner.contains("lora")));
    assert!(
        owners
            .iter()
            .any(|owner| selected.iter().any(|name| name == owner))
    );

    let mut resumed = Trainer::new(
        &model,
        base_config(TrainablePolicy::Hybrid, OptimizerKind::AdamW),
    )
    .expect("load a fresh trainer");
    resumed
        .declare_trainable_set(&set)
        .expect("the same selection");
    let expected = compatibility_for(&mut resumed, &model, "adamw");
    let info = resumed
        .load_checkpoint(&state, &expected)
        .expect("restore both halves");
    assert!(info.adapter.is_some());
    assert!(info.trainable.is_some());
    assert_eq!(deviation(&saved, &scores(&mut resumed)), 0.0);
}

/// The mixed run's checkpoint, restored under the same assignment.
#[test]
fn a_mixed_run_checkpoints_both_owners_and_resumes_under_the_same_assignment() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("mixed-optimizers");
    let root = tmp.path();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    let config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);

    let assignment: Vec<(String, OptimizerKind)> = set
        .entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let optimizer = if index % 2 == 0 {
                OptimizerKind::Sgd
            } else {
                OptimizerKind::AdamW
            };
            (entry.name.clone(), optimizer)
        })
        .collect();

    let mut trainer = Trainer::new(&model, config.clone()).expect("load trainer");
    trainer.declare_trainable_set(&set).expect("select");
    trainer
        .set_optimizer_assignment(&assignment)
        .expect("declare the assignment");
    let step = train_once(&mut trainer);
    let state = root.join("mixed.state");
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("save a mixed checkpoint");
    let saved = scores(&mut trainer);
    drop(trainer);

    let record = Checkpoint::read(&state).expect("read the mixed checkpoint");
    let owners: Vec<&str> = record
        .optimizer
        .assignment
        .iter()
        .map(|row| row.optimizer.as_str())
        .collect();
    assert!(
        owners.contains(&"adamw") && owners.contains(&"sgd"),
        "{owners:?}"
    );
    assert!(
        record
            .optimizer
            .assignment
            .iter()
            .all(|row| row.layout_version == 1),
        "each row carries its own owner's layout, and both are 1 today"
    );
    // The state bytes are the AdamW half's alone.
    let adamw_rows = record
        .optimizer
        .assignment
        .iter()
        .filter(|row| row.optimizer == "adamw")
        .count();
    let slot_owners: Vec<&str> = record
        .optimizer
        .slots_in(checkpoint::SlotScope::Parameter)
        .map(|slot| slot.owner.as_str())
        .collect();
    assert_eq!(slot_owners.len(), adamw_rows * 2);

    let mut resumed = Trainer::new(&model, config.clone()).expect("load a fresh trainer");
    resumed
        .declare_trainable_set(&set)
        .expect("the same selection");
    resumed
        .set_optimizer_assignment(&assignment)
        .expect("the same assignment");
    let expected = compatibility_for(&mut resumed, &model, "adamw");
    resumed
        .load_checkpoint(&state, &expected)
        .expect("restore a mixed checkpoint");
    assert_eq!(deviation(&saved, &scores(&mut resumed)), 0.0);
    drop(resumed);

    // A different assignment is a different trajectory.
    let mut single = Trainer::new(&model, config).expect("load a third trainer");
    single
        .declare_trainable_set(&set)
        .expect("the same selection");
    let expected = compatibility_for(&mut single, &model, "adamw");
    let error = single
        .load_checkpoint(&state, &expected)
        .expect_err("an all-AdamW run cannot resume a mixed one");
    assert!(error.to_string().contains("assignment"), "{error}");
}
