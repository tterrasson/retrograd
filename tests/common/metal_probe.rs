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

/// Deterministic pseudo-random f32s in [-range, range] (no rand dependency).
#[cfg(retro_metal)]
pub fn pseudo_random(n: usize, seed: u64, range: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            // xorshift64*
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545F4914F6CDD1D) >> 40; // 24 bits
            let unit = (bits as f32) / ((1u32 << 24) as f32); // [0,1)
            (unit * 2.0 - 1.0) * range
        })
        .collect()
}

/// Normalises each `width`-wide row of `v` to sum to 1 (a valid softmax output /
/// label distribution). Inputs are shifted to positive via exp first.
#[cfg(retro_metal)]
pub fn softmax_rows(v: &[f32], width: usize) -> Vec<f32> {
    assert_eq!(v.len() % width, 0);
    let mut out = Vec::with_capacity(v.len());
    for row in v.chunks(width) {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        out.extend(exps.iter().map(|e| e / sum));
    }
    out
}

/// Asserts elementwise closeness of two probe outputs and logs the max diff.
#[cfg(retro_metal)]
pub fn assert_close(op: ProbeOp, case: usize, cpu: &[f32], gpu: &[f32], tol: f32) {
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
