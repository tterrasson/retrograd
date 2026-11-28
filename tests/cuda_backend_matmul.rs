//! OUT_PROD on CUDA against the CPU reference: F32 and the quantized src0 variants, plus the native kernel's independence of the dequant budget.

mod common;

#[cfg(retro_cuda)]
use common::cuda_probe::*;
#[cfg(retro_cuda)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

// dst[i0,i1] = Sum_k src0[i0,k] * src1[i1,k]; src0 is [ne00,k], src1 is [ne10,k].
#[cfg(retro_cuda)]
fn compare_out_prod(ne00: i64, k: i64, ne10: i64, tolerance: f32) {
    let ne_src0 = [ne00, k, 1, 1];
    let ne_src1 = [ne10, k, 1, 1];
    let src0 = pseudo_random((ne00 * k) as usize, 0x0a11, 1.0);
    let src1 = pseudo_random((ne10 * k) as usize, 0xb0b0, 1.0);
    let out_len = (ne00 * ne10) as usize;
    let cpu = probe_op(
        ProbeOp::OutProd,
        false,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("CPU out_prod probe");
    let cuda = probe_op(
        ProbeOp::OutProd,
        true,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("CUDA out_prod probe");
    assert_close(ProbeOp::OutProd, &cpu, &cuda, tolerance);
}

#[cfg(retro_cuda)]
#[test]
fn out_prod_f32_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // ggml-cuda routes F32 OUT_PROD through cuBLAS SGEMM, compiled with
    // -use_fast_math; its fused-multiply-add accumulation order differs from the
    // scalar CPU reference, so a k=48 reduction lands ~2e-3 away on the worst
    // element (relative error ~1e-3). A per-op tolerance of 5e-3 covers that
    // without hiding a real kernel regression.
    compare_out_prod(64, 48, 32, 5.0e-3);
}

// dst[i0,i1] = Sum_k dequant(src0[i0,k]) * src1[i1,k]; `op` selects the quantized
// src0 kernel. src0 is passed as F32 and quantized internally, so both backends
// dequantize identical blocks (J4.3: quantized weight gradient during LoRA).
#[cfg(retro_cuda)]
fn compare_out_prod_quant(op: ProbeOp, ne_src0: [i64; 4], ne_src1: [i64; 4], tolerance: f32) {
    let src0 = pseudo_random(
        ne_src0.iter().product::<i64>() as usize,
        0x0a11 ^ op as u64 ^ ne_src0[0] as u64,
        1.0,
    );
    let src1 = pseudo_random(
        ne_src1.iter().product::<i64>() as usize,
        0xb0b0 ^ op as u64 ^ ne_src1[2] as u64,
        1.0,
    );
    let out_len = (ne_src0[0] * ne_src1[0] * ne_src1[2] * ne_src1[3]) as usize;
    let cpu = probe_op(
        op,
        false,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("CPU quantized out_prod probe");
    let cuda = probe_op(
        op,
        true,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("CUDA quantized out_prod probe");
    assert_close(op, &cpu, &cuda, tolerance);
}

#[cfg(retro_cuda)]
#[test]
fn out_prod_q8_0_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // ne00 must be a multiple of the Q8_0 block size (32).
    compare_out_prod_quant(ProbeOp::OutProdQ80, [64, 40, 1, 1], [16, 40, 1, 1], 2.0e-3);
}

/// Small OUT_PROD reductions still decode into the shared-memory tile. The
/// scratch budget must remain inert there, even when the weight is large enough
/// that dequantize+SGEMM would split it.
#[cfg(retro_cuda)]
#[test]
fn out_prod_quant_cuda_native_is_independent_of_the_dequant_budget() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    common::assert_out_prod_quant_budget_independent(true, "cuda");
}

#[cfg(retro_cuda)]
#[test]
fn out_prod_k_quants_cuda_match_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    for op in [
        ProbeOp::OutProdQ2K,
        ProbeOp::OutProdQ3K,
        ProbeOp::OutProdQ4K,
        ProbeOp::OutProdQ5K,
        ProbeOp::OutProdQ6K,
    ] {
        // One partial output tile, then two 256-value K blocks over two batches.
        compare_out_prod_quant(op, [256, 7, 1, 1], [11, 7, 1, 1], 2.0e-3);
        compare_out_prod_quant(op, [512, 9, 2, 1], [5, 9, 2, 1], 2.0e-3);
    }
}

/// Every type in the fork's decodable-types table, not a hand-picked subset. See
/// `common::assert_out_prod_all_dequant_types_match_cpu`. F16 is the entry worth
/// watching: it is neither F32 nor `ggml_is_quantized`, so a gate on either
/// would send every `out_prod` of a plain F16 GGUF back to the CPU.
#[cfg(retro_cuda)]
#[test]
fn out_prod_all_dequant_types_cuda_match_cpu() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    common::assert_out_prod_all_dequant_types_match_cpu("cuda");
    common::assert_out_prod_extra_types_match_cpu(true, "cuda");
}

