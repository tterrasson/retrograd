//! Parity: one step on the same numbers at two storage precisions, per tensor
//! and per element, held to the tolerances the admitted row publishes.

mod common;

use common::f16_base_training::*;

use retrograd::{Device, OptimizerKind, TensorDtype, Trainer};

/// One step, twice: the same tokens, the same configuration and the same
/// weights, stored once as F32 and once at the storage under test. Per tensor
/// and per element, the gradient and the update are held to the tolerances the
/// row publishes, which come from the table so the row's combination has to
/// keep meeting them rather than describing a one-off measurement.
#[test]
fn a_half_precision_step_matches_the_f32_step_within_the_published_tolerance() {
    per_case(step_parity);
}

fn step_parity(storage: &Storage, optimizer: OptimizerKind, device: Device, master: bool) {
    let Some((stored_model, f32_model)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();

    let mut f32_trainer =
        Trainer::new(&f32_model, config(optimizer, device, master)).expect("load the F32 trainer");
    let Some(row) = row_for(&mut f32_trainer, &storage.dtype, optimizer, master) else {
        eprintln!("skipping: no row for this combination");
        return;
    };
    f32_trainer
        .declare_trainable_set(&resolved_set(&f32_model, device))
        .expect("the F32 selection");
    f32_trainer.prepare_optimizer().expect("mark the F32 set");

    let mut stored_trainer = Trainer::new(&stored_model, config(optimizer, device, master))
        .expect("load the half-precision trainer");
    stored_trainer
        .declare_trainable_set(&resolved_set(&stored_model, device))
        .expect("the half-precision selection");
    stored_trainer
        .prepare_optimizer()
        .expect("mark the half-precision set");

    let left = f32_trainer.marked_trainable_set().expect("marked F32");
    let right = stored_trainer
        .marked_trainable_set()
        .expect("marked half-precision");
    assert_eq!(left.entries.len(), right.entries.len());
    assert!(!left.entries.is_empty());

    let before_f32: Vec<Vec<f32>> = (0..left.entries.len())
        .map(|i| {
            parameter_values(
                &mut f32_trainer,
                i,
                &TensorDtype::F32,
                left.entries[i].n_bytes,
            )
        })
        .collect();
    let before_stored: Vec<Vec<f32>> = (0..right.entries.len())
        .map(|i| {
            parameter_values(
                &mut stored_trainer,
                i,
                &storage.dtype,
                right.entries[i].n_bytes,
            )
        })
        .collect();

    // The control, asserted before anything is compared against it: if the two
    // files did not hold the same numbers, every difference below would be a
    // difference in the draw.
    for (index, entry) in left.entries.iter().enumerate() {
        assert_eq!(
            before_f32[index], before_stored[index],
            "{} differs before the step: the fixtures are not one model",
            entry.name
        );
    }

    assert_eq!(train_one_row(&mut f32_trainer), 1);
    assert_eq!(train_one_row(&mut stored_trainer), 1);

    // Each optimizer's own bound on one step, so two trajectories are at most
    // twice that apart, plus the grid the stored result lands on. AdamW
    // normalizes its step: `|delta| <= alpha * (1 + wd)`, whatever the
    // gradient. SGD does not - its step *is* the gradient - so the bound is
    // read from the gradient of the element being compared, which the clipping
    // scale can only shrink.
    let knobs = stored_trainer
        .optimizer_hyperparameters()
        .expect("the values the update read");
    let scalar = |name: &str| match knobs.get(name) {
        Some(retrograd::HyperparameterValue::Scalar(value)) => value,
        other => panic!("{name} is {other:?}"),
    };
    let alpha = scalar("learning_rate");
    let decay = scalar("weight_decay");
    let step_ceiling = |gradient: f32, weight: f32| {
        let step = match optimizer {
            OptimizerKind::Sgd => alpha * (gradient.abs() + decay * weight.abs()),
            _ => alpha * (1.0 + decay),
        };
        2.0 * step + storage_ulp(&storage.dtype, weight)
    };
    assert!(alpha > 0.0);

    let mut worst_gradient = 0.0_f32;
    let mut worst_gradient_at = String::new();
    let mut worst_update_ulps = 0.0_f32;
    let mut worst_update_at = String::new();
    let mut compared = 0_usize;
    let mut over = 0_usize;
    let mut worst_divergence = 0.0_f32;
    // The divergence of the worst element as a fraction of what that element's
    // own step could move it: one number for a bound that is per element.
    let mut worst_excess = 0.0_f32;

    for (index, entry) in left.entries.iter().enumerate() {
        assert_eq!(entry.name, right.entries[index].name);
        let g32 = parameter_gradient(&mut f32_trainer, index);
        let g16 = parameter_gradient(&mut stored_trainer, index);
        assert_eq!(g32.len(), g16.len(), "{}", entry.name);

        let after_f32 = parameter_values(
            &mut f32_trainer,
            index,
            &TensorDtype::F32,
            left.entries[index].n_bytes,
        );
        let after_stored = parameter_values(
            &mut stored_trainer,
            index,
            &storage.dtype,
            right.entries[index].n_bytes,
        );

        // The gradient scale of this tensor, so an element at the tensor's
        // noise floor is not asked to agree relatively with a number that is
        // nearly zero.
        let scale = g32
            .iter()
            .fold(0.0_f32, |acc, value| acc.max(value.abs()))
            .max(f32::MIN_POSITIVE);

        for element in 0..g32.len() {
            assert!(
                g32[element].is_finite()
                    && g16[element].is_finite()
                    && after_f32[element].is_finite()
                    && after_stored[element].is_finite(),
                "{}[{element}] has a non-finite gradient or parameter",
                entry.name
            );
            let difference = (g32[element] - g16[element]).abs();
            let relative = difference / scale;
            if relative > worst_gradient {
                worst_gradient = relative;
                worst_gradient_at = format!("{}[{element}]", entry.name);
            }

            // The update, in units of the grid the parameter is stored on; a
            // half-precision run cannot land between two grid points.
            let delta32 = after_f32[element] - before_f32[index][element];
            let delta16 = after_stored[element] - before_stored[index][element];
            let scale = before_stored[index][element]
                .abs()
                .max(after_f32[element].abs());
            let ulps = (delta32 - delta16).abs() / storage_ulp(&storage.dtype, scale);
            if ulps > worst_update_ulps {
                worst_update_ulps = ulps;
                worst_update_at = format!("{}[{element}]", entry.name);
            }
            if ulps > row.update_tolerance {
                over += 1;
            }
            let divergence = (delta32 - delta16).abs();
            worst_divergence = worst_divergence.max(divergence);
            let ceiling = step_ceiling(
                g32[element].abs().max(g16[element].abs()),
                before_stored[index][element]
                    .abs()
                    .max(after_f32[element].abs()),
            );
            assert!(ceiling.is_finite() && ceiling > 0.0);
            worst_excess = worst_excess.max(divergence / ceiling);
            compared += 1;
        }
    }

    assert!(compared > 0);
    let outliers = over as f32 / compared as f32;
    let registry = backend_registry(&mut stored_trainer);
    eprintln!(
        "{} under {optimizer} parity on {registry} over {compared} elements: gradient \
         {worst_gradient:.3e} (at {worst_gradient_at}), update worst {worst_update_ulps:.1} ulp \
         (at {worst_update_at}), {over} over {:.1} ulp ({outliers:.2e} of the set), \
         largest divergence {worst_divergence:.3e} at {worst_excess:.2} of its own step \
         ceiling; the row publishes {:.3e} / {:.1} ulp / {:.2e}",
        storage.dtype,
        row.update_tolerance,
        row.gradient_tolerance,
        row.update_tolerance,
        row.update_outlier_fraction
    );
    assert!(
        worst_gradient <= row.gradient_tolerance,
        "the gradient parity the row publishes is not met: {worst_gradient:.3e} \
         at {worst_gradient_at}, allowed {:.3e}",
        row.gradient_tolerance
    );
    assert!(
        outliers <= row.update_outlier_fraction,
        "{outliers:.2e} of the elements take an update more than {:.1} grid point(s) from \
         the F32 trajectory (worst {worst_update_ulps:.1} ulp at {worst_update_at}), and the \
         row admits {:.2e}",
        row.update_tolerance,
        row.update_outlier_fraction
    );
    // The bound that holds for *every* element, outliers included: two
    // trajectories cannot be further apart than two of that element's steps
    // plus the grid the half-precision result is stored on.
    assert!(
        worst_excess <= 1.0,
        "an element diverged by {worst_divergence:.3e}, {worst_excess:.2} times its own \
         step ceiling: half-precision storage amplified the update rather than rounding it"
    );
    // Two bit-identical runs would prove nothing about precision.
    assert!(
        worst_update_ulps > 0.0,
        "the two runs were bit-identical: the {} fixture is not {}",
        storage.dtype,
        storage.dtype
    );
}

