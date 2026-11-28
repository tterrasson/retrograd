//! Harness shared by the `metal_ops_*` integration binaries: the
//! deterministic-input/Metal-vs-CPU comparators every family test builds on.
//!
//! Each op is validated in isolation: identical random inputs are run once on
//! the CPU backend (reference) and once on Metal (our kernel), and the outputs
//! must match within a tight tolerance. New ops plug in by adding a case to the
//! relevant `metal_ops_*` binary.

#[cfg(retro_metal)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

// The helpers below serve only `#[cfg(retro_metal)]` tests, so they carry the
// same gate. A helper compiled without Metal is not dead code, it is off-topic
// code - gating it is what keeps a CPU-only build warning-free
// without a blanket `allow(dead_code)` that would also hide a real one.

#[cfg(retro_metal)]
pub use super::probe_inputs::{pseudo_random, softmax_rows};

/// Asserts elementwise closeness of two probe outputs and logs the max diff.
#[cfg(retro_metal)]
pub fn assert_close(op: ProbeOp, case: usize, cpu: &[f32], gpu: &[f32], tol: f32) {
    assert_eq!(cpu.len(), gpu.len(), "{op:?} case {case} output length");
    let mut max_abs = 0.0_f32;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let d = (c - g).abs();
        if d > max_abs {
            max_abs = d;
        }
        assert!(
            d <= tol,
            "{op:?} case {case} mismatch at {i}: cpu={c} metal={g} diff={d} (tol={tol})"
        );
    }
    eprintln!(
        "{op:?} case {case}: {} elems, max|cpu-metal| = {max_abs:e}",
        cpu.len()
    );
}

/// Runs a same-shape binary op on both backends and asserts closeness.
#[cfg(retro_metal)]
pub fn assert_metal_matches_cpu(
    op: ProbeOp,
    ne: [i64; 4],
    src0: &[f32],
    src1: &[f32],
    params: [f32; 2],
    tol: f32,
) {
    let n = ne.iter().product::<i64>() as usize;
    let cpu =
        probe_op(op, false, ProbeInputs::pair(ne, src0, ne, src1), params, n).expect("cpu probe");
    let gpu =
        probe_op(op, true, ProbeInputs::pair(ne, src0, ne, src1), params, n).expect("metal probe");
    assert_close(op, 0, &cpu, &gpu, tol);
}

/// `ggml_type` id of BF16, the `params[0]` of an `OutProdQuant` probe.
#[cfg(retro_metal)]
pub const GGML_TYPE_BF16: f32 = 30.0;
