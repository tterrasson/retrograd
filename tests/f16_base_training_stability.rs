//! Stability: the number of steps the row claims, run for real, with the
//! weights kept finite and bounded and the loss not diverged from the F32
//! control on identical data.

mod common;

use std::path::Path;

use common::f16_base_training::*;

use retrograd::{Device, OptimizerKind, TensorDtype, Trainer};

/// The row claims a number of steps; this runs them and asserts what a long
/// half-precision run can actually lose: finiteness, a weight that has not
/// walked out of the representable range, and a loss that has not diverged
/// from where it started.
///
/// `RETRO_F16_STABILITY_STEPS` shortens the run while iterating but cannot
/// lengthen the claim: the row is what the lane ran.
#[test]
fn half_precision_base_training_stays_finite_and_bounded_over_the_claimed_run() {
    per_case(stability);
}

fn stability(storage: &Storage, optimizer: OptimizerKind, device: Device, master: bool) {
    let Some((model, f32_model)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();

    let mut trainer =
        Trainer::new(&model, config(optimizer, device, master)).expect("load trainer");
    let Some(row) = row_for(&mut trainer, &storage.dtype, optimizer, master) else {
        eprintln!("skipping: no row for this combination");
        return;
    };
    let registry = backend_registry(&mut trainer);
    let steps = std::env::var("RETRO_F16_STABILITY_STEPS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(row.stability_steps)
        .min(row.stability_steps);
    assert!(
        steps > LATE,
        "RETRO_F16_STABILITY_STEPS must exceed the {LATE}-step late window"
    );
    drop(trainer);

    let f16 = run_stability(&model, steps, &storage.dtype, optimizer, device, master);
    // The control keeps no master copy: an F32 parameter is already its own,
    // and asking for one would price a slot the run cannot use.
    let f32 = run_stability(
        &f32_model,
        steps,
        &TensorDtype::F32,
        optimizer,
        device,
        false,
    );

    eprintln!(
        "{} under {optimizer} stability on {registry} over {steps} steps: loss {:.5} -> {:.5} \
         (F32: {:.5} -> {:.5}), \
         |w|max {:.5} -> {:.5} (F32: {:.5}), |w|rms {:.5} (F32: {:.5}), \
         {} of {} elements moved, last {LATE} steps moved {}",
        storage.dtype,
        f16.first_loss,
        f16.last_loss,
        f32.first_loss,
        f32.last_loss,
        f16.largest_initial,
        f16.largest_final,
        f32.largest_final,
        f16.rms_final,
        f32.rms_final,
        f16.moved,
        f16.elements,
        f16.moved_late
    );

    // Per-step finiteness is asserted inside `run_stability`; this is the end
    // state.
    assert!(f16.largest_final.is_finite() && f16.last_loss.is_finite());
    assert!(f16.moved > 0, "{steps} steps changed nothing");

    // How far the weights travelled, against the F32 control on identical
    // data. Bounded on the RMS over the whole set: a storage bias moves every
    // element, while the single largest is the noisiest summary of the run,
    // and the F32 controls alone spread over 20% between fixture and backend.
    let envelope = f32.rms_final * 1.02;
    assert!(
        f16.rms_final <= envelope,
        "the weights ended at an RMS of {} after {steps} steps against F32's {}: {} \
         storage inflated the drift rather than rounding it",
        f16.rms_final,
        f32.rms_final,
        storage.dtype
    );
    // And stayed far from where the storage stops being a number: 65504 is the
    // largest finite F16 (BF16 reaches F32's range, so this is the tighter of
    // the two), and within an order of magnitude of it is one bad step from
    // infinity.
    assert!(
        f16.largest_final < 6550.0,
        "the weights reached {}, within an order of magnitude of F16's ceiling",
        f16.largest_final
    );

    // An update smaller than half a grid point rounds away, so an F16 run can
    // stop moving *silently*. The late window is where it would show: by then
    // the weights have grown, their grid is coarser, and the step has not
    // changed.
    assert!(
        f16.moved_late > 0,
        "nothing moved in the last {LATE} steps: the updates rounded away"
    );

    // Against F32 on the same steps: not bit-parity, which a long normalized
    // run cannot have, but the same outcome. A run that quietly stopped
    // training looks identical on every check above and differs here.
    assert!(
        f16.last_loss < f16.first_loss,
        "the {} run did not train: {} -> {}",
        storage.dtype,
        f16.first_loss,
        f16.last_loss
    );
    let loss_gap =
        (f16.last_loss - f32.last_loss).abs() / f32.last_loss.abs().max(f32::MIN_POSITIVE);
    assert!(
        loss_gap <= row.stability_loss_tolerance,
        "after {steps} steps the {} run's loss is {} against F32's {} - a relative \
         gap of {loss_gap:.3e}, and the row admits {:.3e}",
        storage.dtype,
        f16.last_loss,
        f32.last_loss,
        row.stability_loss_tolerance
    );
}

/// Steps of the long run whose movement is checked on its own, at the end,
/// where an F16 update is most likely to have rounded away.
const LATE: u32 = 20;

struct StabilityRun {
    first_loss: f32,
    last_loss: f32,
    largest_initial: f32,
    largest_final: f32,
    rms_final: f32,
    moved: usize,
    moved_late: usize,
    elements: usize,
}

/// `steps` optimizer steps on one row, with everything the assertions above
/// read recorded as it goes. Run once per fixture: a claim about a storage
/// precision that is not also measured on F32 is a claim about this model, not
/// about the precision.
fn run_stability(
    model: &Path,
    steps: u32,
    dtype: &TensorDtype,
    optimizer: OptimizerKind,
    device: Device,
    master: bool,
) -> StabilityRun {
    let mut trainer = Trainer::new(model, config(optimizer, device, master)).expect("load trainer");
    trainer
        .declare_trainable_set(&resolved_set(model, device))
        .expect("the selected projections");
    trainer.prepare_optimizer().expect("mark the set");
    let marked = trainer.marked_trainable_set().expect("the marked set");
    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let values = |trainer: &mut Trainer| -> Vec<Vec<f32>> {
        (0..sizes.len())
            .map(|i| parameter_values(trainer, i, dtype, sizes[i]))
            .collect()
    };
    let largest = |values: &[Vec<f32>]| {
        values
            .iter()
            .flatten()
            .fold(0.0_f32, |acc, value| acc.max(value.abs()))
    };
    let rms = |values: &[Vec<f32>]| {
        let count = values.iter().flatten().count();
        let sum: f64 = values
            .iter()
            .flatten()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum();
        (sum / count.max(1) as f64).sqrt() as f32
    };

    let initial = values(&mut trainer);
    let mut tokens = trainer.tokenize_text(&TEXT.repeat(8)).expect("tokenize");
    tokens.truncate(ONE_ROW_TOKENS);

    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;
    let mut late_start: Vec<Vec<f32>> = Vec::new();
    for step in 0..steps {
        if step + LATE == steps {
            late_start = values(&mut trainer);
        }
        let metrics = trainer.train_tokens(&tokens).expect("a training step");
        assert!(
            metrics.train_loss.is_finite(),
            "{}: step {step} produced a non-finite loss",
            model.display()
        );
        if step == 0 {
            first_loss = metrics.train_loss;
        }
        last_loss = metrics.train_loss;
    }

    let final_values = values(&mut trainer);
    let mut moved = 0_usize;
    let mut elements = 0_usize;
    for (index, entry) in marked.entries.iter().enumerate() {
        for (before, after) in initial[index].iter().zip(&final_values[index]) {
            assert!(
                after.is_finite(),
                "{}: {} left the representable range after {steps} steps",
                model.display(),
                entry.name
            );
            elements += 1;
            if before != after {
                moved += 1;
            }
        }
    }
    let moved_late = late_start
        .iter()
        .zip(&final_values)
        .map(|(before, after)| {
            before
                .iter()
                .zip(after)
                .filter(|(before, after)| before != after)
                .count()
        })
        .sum();

    StabilityRun {
        first_loss,
        last_loss,
        largest_initial: largest(&initial),
        largest_final: largest(&final_values),
        rms_final: rms(&final_values),
        moved,
        moved_late,
        elements,
    }
}

