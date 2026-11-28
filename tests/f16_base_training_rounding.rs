//! The rounding of a half-precision store: an update below half a grid point
//! still accumulates stochastically through the probe, and the store cast
//! rounds to nearest-even exactly the way the reference row conversion does.

mod common;

use common::f16_base_training::*;

use retrograd::{Device, ProbeInputs, TensorDtype, probe_op};

/// The rounding on its own, without a model: an update below half a grid
/// point still has to accumulate, which is the reason the store is
/// stochastic. Run through the probe, which is also what a backend's kernel
/// is compared against.
#[test]
fn an_update_below_half_a_grid_point_still_accumulates() {
    const N: usize = 256;
    const STEPS: u32 = 300;
    const ALPHA: f32 = 1.0e-5;

    for storage in storages() {
        for optimizer in optimizers() {
            let grid = storage_ulp(&storage.dtype, 1.0);
            assert!(
                ALPHA < grid / 2.0,
                "{}: a step of {ALPHA} is not below half a grid point of {grid}",
                storage.dtype
            );
            let ne = [N as i64, 1, 1, 1];
            let gradients = vec![1.0_f32; N];
            let mut weights = vec![1.0_f32; N];
            for step in 0..STEPS {
                // Both optimizers move by ALPHA here: AdamW's moments reset
                // each probe call, and SGD's step is the gradient itself.
                // src2 carries {clipping scale, rounding seed}; the moving
                // seed mirrors a run's iteration counter.
                let scale_and_seed = [1.0_f32, step as f32];
                weights = probe_op(
                    storage.probe(optimizer),
                    false,
                    ProbeInputs::pair(ne, &weights, ne, &gradients)
                        .with_src2(Some(([2, 1, 1, 1], scale_and_seed.as_slice()))),
                    [ALPHA, 0.0],
                    N,
                )
                .expect("run one chained update through the probe");
            }

            assert!(
                weights.iter().all(|value| value.is_finite()),
                "{}: stochastic rounding manufactured a non-finite weight",
                storage.dtype
            );
            assert!(
                weights.iter().any(|value| *value != 1.0),
                "{}: every weight is still exactly 1.0, so the updates rounded away",
                storage.dtype
            );

            // Unbiased means the mean lands on the exact arithmetic, not merely
            // somewhere below where it started. The spread is one grid point over
            // the root of the population, which is what makes this a bound rather
            // than a fitted number.
            let mean = weights.iter().sum::<f32>() / N as f32;
            let expected = 1.0 - ALPHA * STEPS as f32;
            let spread = grid / (N as f32).sqrt();
            eprintln!(
                "{} under {optimizer} rounding over {N} elements and {STEPS} steps: mean \
             {mean:.6} against the exact {expected:.6}, one grid point being {grid:.3e}",
                storage.dtype
            );
            assert!(
                (mean - expected).abs() < 4.0 * spread,
                "{}: the mean drifted to {mean} from the unbiased {expected}, beyond \
             four times the {spread:.3e} spread one grid point allows",
                storage.dtype
            );
        }
    }
}

// --- the store cast -----------------------------------------------------------

/// The values the cast is asked about: grid points, the exact midpoints
/// between neighbouring ones, and an ordinary spread across several binades.
///
/// The midpoint is the whole question. Truncation, ties-away and
/// ties-to-nearest-even give three different answers there and agree almost
/// everywhere else, so a cast that is not round-to-nearest-even is visible
/// here and invisible on a draw of arbitrary values.
fn cast_inputs(dtype: &TensorDtype) -> Vec<f32> {
    let mut values = vec![0.0_f32, -0.0];
    for exponent in [-14_i32, -8, -3, 0, 3, 8] {
        let base = (exponent as f32).exp2();
        let grid = storage_ulp(dtype, base);
        for step in 0..8_u16 {
            // Still inside one binade, so every value below is exact in F32
            // and the midpoint is exactly half a grid point.
            let point = grid.mul_add(f32::from(step), base);
            values.push(point);
            values.push(point + grid / 2.0);
            values.push(-(point + grid / 2.0));
        }
    }
    // A deterministic spread on top, so the lane also covers the ordinary
    // case where every rounding mode but truncation agrees.
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    for _ in 0..128 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let unit = f32::from((seed >> 48) as u16) / 65_536.0;
        values.push((unit - 0.5) * 8.0);
    }
    values
}

/// The cast into a half-precision store, driven alone on the device and
/// compared with the reference row conversion **bit for bit**.
///
/// The master-copy step is an F32 update followed by this cast, so the cast is
/// the only arithmetic the store sees. A backend that truncates instead of
/// rounding to nearest-even puts half an ulp of bias on every weight at every
/// step; equality here is what keeps that from being discovered as a slow
/// drift in a long run.
#[test]
fn the_store_cast_rounds_the_way_the_reference_does() {
    per_device(cast_matches_reference);
}

fn cast_matches_reference(device: Device) {
    for storage in storages() {
        let values = cast_inputs(&storage.dtype);
        let n = values.len();
        let ne = [n as i64, 1, 1, 1];
        // src1 is unread and the ABI carries two inputs; the output is the
        // device result followed by the reference one.
        let both = probe_op(
            storage.cast_probe(),
            matches!(device, Device::Gpu),
            ProbeInputs::pair(ne, &values, ne, &values),
            [0.0, 0.0],
            2 * n,
        )
        .expect("run the store cast through the probe");
        let (measured, reference) = both.split_at(n);

        let mut differing = Vec::new();
        for (index, (device_value, reference_value)) in measured.iter().zip(reference).enumerate() {
            if device_value.to_bits() != reference_value.to_bits() {
                differing.push((values[index], *device_value, *reference_value));
            }
        }
        assert!(
            differing.is_empty(),
            "{} on {device:?}: {} of {n} values are stored differently than the \
             reference conversion stores them (first: {:e} became {:e}, not {:e}). A cast \
             that does not round to nearest-even is half an ulp of bias on every weight \
             and every step, and the master copy is written through exactly this cast",
            storage.dtype,
            differing.len(),
            differing[0].0,
            differing[0].1,
            differing[0].2,
        );
        eprintln!(
            "{} on {device:?}: {n} values stored exactly as the reference conversion \
             stores them",
            storage.dtype
        );
    }
}

