//! The optimizer the configuration names, and its arithmetic.
//!
//! The optimizer named by the configuration is the one the graph builds. SGD is
//! the case worth running: its kernels exist on every backend, it keeps no
//! per-parameter state at all, and "keeps none" must not be read by a resume
//! as "was never initialized". The side-by-side case assigns two optimizers
//! in one run and requires each parameter to fail the other's equation.

mod common;

use common::base_training::*;

use retrograd::checkpoint::{self, Checkpoint};
use retrograd::{OptimizerKind, TargetSet, TrainablePolicy, TrainableSelector, Trainer};

#[test]
fn sgd_is_the_optimizer_the_graph_builds_and_the_checkpoint_records() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("sgd");
    let root = tmp.path();

    let mut config = base_config(TrainablePolicy::Lora, OptimizerKind::Sgd);
    config.trainable.selector = TrainableSelector::default();
    let mut trainer = Trainer::new(&model, config).expect("load trainer");
    trainer.create_lora(&f32_lora()).expect("create lora");

    let before = scores(&mut trainer);
    let step = train_once(&mut trainer);
    let after = scores(&mut trainer);
    assert!(
        deviation(&before, &after) > 0.0,
        "an SGD step left the adapter where it was"
    );

    let state = root.join(format!("step-{step:012}.state"));
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("save an SGD checkpoint");
    drop(trainer);

    let record = Checkpoint::read(&state).expect("read the SGD checkpoint");
    let mut reader = Trainer::new(
        &model,
        base_config(TrainablePolicy::Lora, OptimizerKind::Sgd),
    )
    .expect("a second trainer, only to sign the model");
    assert_eq!(record.optimizer.kind, "sgd");
    // Zero slots, and initialized all the same. A reader that concluded "no
    // moments, so nothing ran" would restart the schedule from zero.
    assert!(record.optimizer.slots.is_empty());
    assert_eq!(record.optimizer.state_bytes, 0);
    assert!(record.optimizer.graph_ready);
    // ... and the parameters are still enumerated, each naming its optimizer.
    // A table that only listed parameters carrying state would be empty here,
    // and a mixed run could not tell "SGD owns it" from "it was not selected".
    assert!(!record.optimizer.assignment.is_empty());
    assert!(
        record
            .optimizer
            .assignment
            .iter()
            .all(|row| row.optimizer == "sgd" && row.layout_version == 1)
    );
    assert!(record.rng.runtime_mt19937.is_some());

    // The recorded vector is SGD's own: SGD declares no coefficients, so
    // AdamW's betas are absent.
    assert_eq!(record.optimizer.layout_version, 1);
    assert_eq!(
        record.optimizer.hyperparameters,
        vec![
            "learning_rate=0.001",
            "weight_decay=0.0",
            "max_grad_norm=1.0"
        ]
    );
    assert_eq!(record.optimizer.hyperparameter("beta1"), None);

    // And the trajectory it names is checked: AdamW cannot resume it.
    let mut expected = compatibility_for(&mut reader, &model, "sgd");
    record
        .check_compatible(&expected)
        .expect("an SGD run resumes its own checkpoint");
    expected.optimizer_kind = "adamw".into();
    let error = record
        .check_compatible(&expected)
        .expect_err("AdamW moments mean nothing to an SGD step");
    assert!(error.to_string().contains("optimizer was sgd"), "{error}");
}

/// The update is the arithmetic it claims to be, checked on real weights and
/// a real gradient.
///
/// SGD is the interesting case: it keeps no persistent state, so without the
/// gradient its step could only be compared with itself. With the gradient
/// readable after the step, every input and the result are observable.
#[test]
fn an_sgd_step_is_the_arithmetic_it_claims_to_be() {
    let model = fixture!();
    let _guard = common::serialize_models();

    let mut config = base_config(TrainablePolicy::Partial, OptimizerKind::Sgd);
    // Non-zero, so the decay term is actually exercised.
    config.weight_decay = 0.1;
    // A ceiling no gradient reaches leaves the clipping scale at exactly one;
    // the norm is measured below rather than assumed.
    config.max_grad_norm = 1.0e9;

    let mut trainer = Trainer::new(&model, config).expect("load trainer");
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    trainer
        .prepare_optimizer()
        .expect("the marked set is the resolved set");

    let marked = trainer
        .marked_trainable_set()
        .expect("the marked parameters");
    assert!(!marked.entries.is_empty());
    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let before: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, sizes[index]))
        .collect();

    // Exactly one optimizer step: the equation below relates one gradient to
    // one update.
    let tokens = trainer.tokenize_text(&TEXT.repeat(12)).expect("tokenize");
    let step = trainer.train_tokens(&tokens).expect("train").global_step;
    assert_eq!(step, 1, "the equation below describes exactly one step");

    let after: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, sizes[index]))
        .collect();
    let gradients: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_gradient(&mut trainer, index))
        .collect();

    // The norm over every trainable gradient is what the clipping scale is
    // computed from; under the ceiling, the scale is one.
    let norm = gradients
        .iter()
        .flatten()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    assert!(norm > 0.0, "the backward produced no gradient at all");
    assert!(norm < 1.0e9, "the gradient was clipped: {norm}");

    let knobs = trainer
        .optimizer_hyperparameters()
        .expect("the values the update read");
    let scalar = |name: &str| match knobs.get(name) {
        Some(retrograd::HyperparameterValue::Scalar(value)) => value,
        other => panic!("{name} is {other:?}"),
    };
    let alpha = scalar("learning_rate");
    let decay = scalar("weight_decay");
    let keep = 1.0_f32 - alpha * decay;
    assert!(alpha > 0.0 && decay > 0.0 && keep < 1.0);

    let mut compared = 0_usize;
    let mut worst = 0.0_f32;
    // Each term is checked by dropping it: with small steps, an equation
    // satisfied by any small update would pass. Both rejections must fail the
    // tolerance the full expression passes.
    let mut without_gradient = 0.0_f32;
    let mut without_decay = 0.0_f32;
    for (index, entry) in marked.entries.iter().enumerate() {
        assert_eq!(before[index].len(), after[index].len(), "{}", entry.name);
        assert_eq!(
            before[index].len(),
            gradients[index].len(),
            "{}",
            entry.name
        );
        for ((w0, w1), g) in before[index]
            .iter()
            .zip(&after[index])
            .zip(&gradients[index])
        {
            let error =
                |expected: f32| (expected - w1).abs() / expected.abs().max(w1.abs()).max(1.0e-6);
            worst = worst.max(error(w0 * keep - alpha * g));
            without_gradient = without_gradient.max(error(w0 * keep));
            without_decay = without_decay.max(error(w0 - alpha * g));
            compared += 1;
        }
    }
    assert!(compared > 0);
    // Not bit-exact: the kernel may fuse the multiply and the subtract.
    const TOLERANCE: f32 = 1.0e-5;
    assert!(
        worst < TOLERANCE,
        "the step is not `w * (1 - lr * wd) - lr * g`: worst relative error {worst}"
    );
    assert!(
        without_gradient > TOLERANCE,
        "the gradient term changes nothing, so the comparison proves nothing"
    );
    assert!(
        without_decay > TOLERANCE,
        "the decay term changes nothing, so the comparison proves nothing"
    );
}

/// AdamW's update, on the same fixture and with the same method as SGD's.
///
/// On a cold optimizer's first step the bias correction cancels: `m` is the
/// gradient and `sqrt(v)` its magnitude, so the step reduces to
/// `-lr * g/(|g| + eps)` on top of the decay.
#[test]
fn an_adamw_step_is_the_arithmetic_it_claims_to_be() {
    let model = fixture!();
    let _guard = common::serialize_models();
    let tmp = common::scratch("adamw-arithmetic");
    let root = tmp.path();

    let mut config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);
    config.weight_decay = 0.1;
    config.max_grad_norm = 1.0e9;

    let mut trainer = Trainer::new(&model, config).expect("load trainer");
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    trainer
        .prepare_optimizer()
        .expect("the marked set is the resolved set");

    let marked = trainer
        .marked_trainable_set()
        .expect("the marked parameters");
    assert!(!marked.entries.is_empty());
    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let before: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, sizes[index]))
        .collect();

    let tokens = trainer.tokenize_text(&TEXT.repeat(12)).expect("tokenize");
    let step = trainer.train_tokens(&tokens).expect("train").global_step;
    assert_eq!(step, 1, "the arithmetic below is the first step's");

    let after: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, sizes[index]))
        .collect();
    let gradients: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_gradient(&mut trainer, index))
        .collect();
    let norm = gradients
        .iter()
        .flatten()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    assert!(norm > 0.0, "the backward produced no gradient at all");
    assert!(norm < 1.0e9, "the gradient was clipped: {norm}");

    // The state the step kept, read back the way a resume reads it.
    let state = root.join("step.state");
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("publish the state this step wrote");
    let knobs = trainer
        .optimizer_hyperparameters()
        .expect("the values the update read");
    drop(trainer);

    let record = Checkpoint::read(&state).expect("read the checkpoint");
    let mut reader = checkpoint::OptimizerStateReader::open(&state, &record.optimizer)
        .expect("open the payload");
    let mut slot_values = |slot: &checkpoint::StateSlot| -> Vec<f32> {
        let mut bytes = Vec::with_capacity(slot.n_bytes as usize);
        let mut staging = vec![0_u8; checkpoint::STAGING_CHUNK_BYTES];
        reader
            .stream(slot, &mut staging, |_, chunk| {
                bytes.extend_from_slice(chunk);
                Ok(())
            })
            .expect("read a slot payload");
        read_f32(&bytes)
    };

    let scalar = |name: &str| match knobs.get(name) {
        Some(retrograd::HyperparameterValue::Scalar(value)) => value,
        other => panic!("{name} is {other:?}"),
    };
    let alpha = scalar("learning_rate");
    let decay = scalar("weight_decay");
    let beta1 = scalar("beta1");
    let beta2 = scalar("beta2");
    let eps = scalar("eps");
    let keep = 1.0_f32 - alpha * decay;
    assert!(alpha > 0.0 && decay > 0.0 && keep < 1.0);
    assert!(beta1 > 0.0 && beta1 < 1.0 && beta2 > 0.0 && beta2 < 1.0 && eps > 0.0);

    let mut compared = 0_usize;
    let mut worst_moments = 0.0_f32;
    let mut worst = 0.0_f32;
    let mut without_gradient = 0.0_f32;
    let mut without_decay = 0.0_f32;
    let mut without_normalization = 0.0_f32;
    for (index, entry) in marked.entries.iter().enumerate() {
        let (m_slot, v_slot) = record
            .optimizer
            .adamw_moments(&entry.name)
            .expect("both moments of a marked parameter");
        let moment = slot_values(m_slot);
        let second = slot_values(v_slot);
        assert_eq!(moment.len(), before[index].len(), "{}", entry.name);
        assert_eq!(second.len(), before[index].len(), "{}", entry.name);

        for (position, ((w0, w1), g)) in before[index]
            .iter()
            .zip(&after[index])
            .zip(&gradients[index])
            .enumerate()
        {
            let error =
                |expected: f32| (expected - w1).abs() / expected.abs().max(w1.abs()).max(1.0e-6);
            // On a cold first step, m and v are the gradient and its square,
            // scaled by what the moving average keeps of a new sample.
            let relative = |expected: f32, actual: f32| {
                (expected - actual).abs() / expected.abs().max(actual.abs()).max(1.0e-12)
            };
            worst_moments = worst_moments
                .max(relative(g * (1.0 - beta1), moment[position]))
                .max(relative(g * g * (1.0 - beta2), second[position]));
            // Both bias corrections cancel, leaving a normalized step.
            worst = worst.max(error(w0 * keep - alpha * g / (g.abs() + eps)));
            without_gradient = without_gradient.max(error(w0 * keep));
            without_decay = without_decay.max(error(w0 - alpha * g / (g.abs() + eps)));
            // What separates this step from SGD's: AdamW steps along the
            // gradient's direction at a fixed size.
            without_normalization = without_normalization.max(error(w0 * keep - alpha * g));
            compared += 1;
        }
    }
    assert!(compared > 0);
    const TOLERANCE: f32 = 1.0e-5;
    assert!(
        worst_moments < 1.0e-4,
        "m and v are not the first step's moments: worst relative error {worst_moments}"
    );
    assert!(
        worst < TOLERANCE,
        "the step is not `w * (1 - lr * wd) - lr * g / (|g| + eps)`: worst relative error {worst}"
    );
    assert!(
        without_gradient > TOLERANCE,
        "the gradient term changes nothing, so the comparison proves nothing"
    );
    assert!(
        without_decay > TOLERANCE,
        "the decay term changes nothing, so the comparison proves nothing"
    );
    assert!(
        without_normalization > TOLERANCE,
        "the normalization changes nothing, so this passes for an SGD step"
    );
}

/// Two optimizers in one run, on a cold first step where both closed forms
/// are exact: AdamW's is `w * (1 - lr * wd) - lr * g / (|g| + eps)`, SGD's is
/// `w * (1 - lr * wd) - lr * g`. Each parameter has to *fail* the other
/// optimizer's, or the case would pass for a run that used one optimizer
/// twice.
#[test]
fn two_optimizers_side_by_side_each_keep_their_own_state_and_arithmetic() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();

    let mut config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);
    config.weight_decay = 0.1;
    config.max_grad_norm = 1.0e9;
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);
    assert!(set.entries.len() >= 4, "the fixture carries several norms");

    // Every other norm to SGD.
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

    let mut trainer = Trainer::new(&model, config).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("select the fixture's norms");
    trainer
        .set_optimizer_assignment(&assignment)
        .expect("two implemented optimizers can coexist");
    trainer
        .prepare_optimizer()
        .expect("the marked set is the resolved set");

    let marked = trainer
        .marked_trainable_set()
        .expect("the marked parameters");
    let owner_of = |name: &str| {
        assignment
            .iter()
            .find(|(assigned, _)| assigned == name)
            .map(|(_, optimizer)| *optimizer)
            .expect("every marked parameter was assigned")
    };

    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let before: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, sizes[index]))
        .collect();

    let step = train_one_row(&mut trainer, TINY_ONE_ROW_TOKENS);
    assert_eq!(step, 1, "the arithmetic below is the first step's");

    let after: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, sizes[index]))
        .collect();
    let gradients: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_gradient(&mut trainer, index))
        .collect();
    let norm = gradients
        .iter()
        .flatten()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    assert!(norm > 0.0 && norm < 1.0e9, "gradient norm {norm}");

    let knobs = trainer
        .optimizer_hyperparameters()
        .expect("the values the update read");
    let scalar = |name: &str| match knobs.get(name) {
        Some(retrograd::HyperparameterValue::Scalar(value)) => value,
        other => panic!("{name} is {other:?}"),
    };
    let alpha = scalar("learning_rate");
    let decay = scalar("weight_decay");
    let eps = scalar("eps");
    let keep = 1.0_f32 - alpha * decay;

    // The live slot table: two rows per AdamW-owned parameter, none for the
    // SGD-owned ones.
    let slots = trainer.state_slots().expect("the live slot table");
    assert_eq!(
        trainer
            .memory_report()
            .expect("memory report")
            .optimizer_state_bytes,
        slots.iter().map(|slot| slot.n_bytes).sum::<u64>(),
        "the memory report must price each parameter's actual owner"
    );
    for entry in &marked.entries {
        let owned: Vec<&str> = slots
            .iter()
            .filter(|slot| {
                slot.scope == checkpoint::SlotScope::Parameter && slot.owner == entry.name
            })
            .map(|slot| slot.slot.as_str())
            .collect();
        match owner_of(&entry.name) {
            OptimizerKind::AdamW => assert_eq!(owned, ["m", "v"], "{}", entry.name),
            OptimizerKind::Sgd => assert!(owned.is_empty(), "{}: {owned:?}", entry.name),
            other => panic!("{other} was not assigned"),
        }
    }

    const TOLERANCE: f32 = 1.0e-5;
    let mut checked = [0_usize; 2];
    for (index, entry) in marked.entries.iter().enumerate() {
        let mut own = 0.0_f32;
        let mut other = 0.0_f32;
        for ((w0, w1), g) in before[index]
            .iter()
            .zip(&after[index])
            .zip(&gradients[index])
        {
            let error =
                |expected: f32| (expected - w1).abs() / expected.abs().max(w1.abs()).max(1.0e-6);
            let adamw = error(w0 * keep - alpha * g / (g.abs() + eps));
            let sgd = error(w0 * keep - alpha * g);
            let (mine, theirs) = match owner_of(&entry.name) {
                OptimizerKind::AdamW => (adamw, sgd),
                _ => (sgd, adamw),
            };
            own = own.max(mine);
            other = other.max(theirs);
        }
        assert!(
            own < TOLERANCE,
            "'{}' did not take its own optimizer's step: worst relative error {own}",
            entry.name
        );
        assert!(
            other > TOLERANCE,
            "'{}' is indistinguishable from the other optimizer's step, so the \
             comparison proves nothing",
            entry.name
        );
        checked[usize::from(owner_of(&entry.name) == OptimizerKind::Sgd)] += 1;
    }
    assert!(
        checked[0] > 0 && checked[1] > 0,
        "the run has to carry both optimizers: {checked:?}"
    );
}

#[test]
fn mixed_adapter_memory_follows_assignment_before_and_after_preparation() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    for default in [OptimizerKind::AdamW, OptimizerKind::Sgd] {
        let mut config = base_config(TrainablePolicy::Lora, default);
        config.trainable.selector = TrainableSelector::default();
        let mut trainer = Trainer::new(&model, config).expect("load trainer");
        let mut lora = f32_lora();
        lora.targets = TargetSet::Patterns(vec!["blk.0.attn_q.weight".to_string()]);
        trainer.create_lora(&lora).expect("create adapter");
        let original = trainer.memory_report().expect("initial memory");
        let override_kind = if default == OptimizerKind::AdamW {
            OptimizerKind::Sgd
        } else {
            OptimizerKind::AdamW
        };
        trainer
            .set_optimizer_assignment(&[("blk.0.attn_q.weight.lora_a".into(), override_kind)])
            .expect("override one factor");
        let declared = trainer.memory_report().expect("declared memory");
        trainer
            .prepare_optimizer()
            .expect("prepare mixed optimizer");
        let slots = trainer.state_slots().expect("live slots");
        let expected = slots.iter().map(|slot| slot.n_bytes).sum::<u64>();
        assert!(expected > 0);
        assert_eq!(declared.optimizer_state_bytes, expected);
        assert_eq!(
            trainer
                .memory_report()
                .expect("prepared memory")
                .optimizer_state_bytes,
            expected
        );
        assert_eq!(
            i128::from(declared.host_bytes) - i128::from(original.host_bytes),
            i128::from(expected) - i128::from(original.optimizer_state_bytes),
            "the CPU host budget must track the changed slots"
        );
    }
}

/// An assignment row naming a parameter this run does not train is refused
/// once the marked set exists.
#[test]
fn an_assignment_row_that_names_no_trained_parameter_is_refused() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let set = resolved_norm_set(&model, TrainablePolicy::Partial);

    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    trainer.declare_trainable_set(&set).expect("select");
    trainer
        .set_optimizer_assignment(&[("blk.0.attn_q.weight".to_string(), OptimizerKind::Sgd)])
        .expect("the row is validated against the marked set, which does not exist yet");
    let error = trainer
        .prepare_optimizer()
        .expect_err("the row names a tensor this run does not train");
    assert!(error.to_string().contains("attn_q"), "{error}");
    drop(trainer);

    // Every declared optimizer has an update step, so a row naming one is a
    // row the allocator can honour; the refusal above is about the
    // *parameter*, which is the only thing an assignment can get wrong.
    let mut trainer = Trainer::new(
        &model,
        base_config(TrainablePolicy::Partial, OptimizerKind::AdamW),
    )
    .expect("load trainer");
    trainer.declare_trainable_set(&set).expect("select");
    trainer
        .set_optimizer_assignment(&[(set.entries[0].name.clone(), OptimizerKind::Muon)])
        .expect("a muon row is one the allocator can honour");
}
