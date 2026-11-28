//! OUT_PROD on Vulkan against the CPU reference: F32 and every quantized src0 variant, tile boundaries, and the native kernel's independence of the dequant budget.

mod common;

#[cfg(retro_vulkan)]
use common::vulkan_probe::*;
#[cfg(retro_vulkan)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

// dst[i0,i1] = Sum_k src0[i0,k] * src1[i1,k]; src0 is [ne00,k], src1 is [ne10,k],
// so the output is [ne00, ne10]. `op` selects the F32 or a quantized-src0 kernel.
#[cfg(retro_vulkan)]
fn compare_out_prod_shapes(op: ProbeOp, ne_src0: [i64; 4], ne_src1: [i64; 4], tolerance: f32) {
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
    .expect("CPU out_prod probe");
    let vulkan = probe_op(
        op,
        true,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("Vulkan out_prod probe");
    assert_close(op, &cpu, &vulkan, tolerance);
}

#[cfg(retro_vulkan)]
fn compare_out_prod(op: ProbeOp, ne00: i64, k: i64, ne10: i64, tolerance: f32) {
    compare_out_prod_shapes(op, [ne00, k, 1, 1], [ne10, k, 1, 1], tolerance);
}

#[cfg(retro_vulkan)]
#[test]
fn out_prod_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    compare_out_prod(ProbeOp::OutProd, 64, 48, 32, 1.0e-4);
}

/// Shapes that exercise the boundaries of the tiled `out_prod` shader.
///
/// The shader computes a 64x16 dst tile per workgroup with a 16-deep reduction
/// slice. That puts a boundary everywhere: dst rows do not align to the tile, dst
/// columns below 16 leave part
/// of the tile inactive, and a reduction length that is not a multiple of the slice
/// depth relies on the padded lanes contributing exactly zero.
///
/// `ne10 = 8` is the case that matters most in practice - it is the nominal
/// `n_ubatch`, so it is the shape the training graph actually dispatches.
///
/// Tolerances are deliberately the same as the aligned cases above: the rewrite
/// preserves the summation order exactly, so it has no licence to be less accurate.
/// A widened tolerance here would mean the rewrite changed the arithmetic.
#[cfg(retro_vulkan)]
#[test]
fn out_prod_vulkan_matches_cpu_on_tile_boundaries() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // (ne00, k, ne10): thin dst, unaligned rows, reduction shorter/longer than a
    // slice, and a single row/column degenerate case.
    for (ne00, k, ne10) in [
        (64, 16, 8),   // nominal ubatch: half the tile's columns are inactive
        (130, 17, 8),  // dst rows unaligned to the 64-row tile, k unaligned to 16
        (64, 1, 1),    // reduction and dst of length one
        (33, 5, 3),    // every dimension below its tile extent
        (256, 129, 8), // several full row tiles, reduction just past a slice
        (64, 48, 40),  // more dst columns than one tile
    ] {
        compare_out_prod(ProbeOp::OutProd, ne00, k, ne10, 1.0e-4);
    }
    // Batched, including src0 broadcast over the batch dimension.
    compare_out_prod_shapes(ProbeOp::OutProd, [96, 33, 2, 1], [8, 33, 2, 1], 1.0e-4);
    compare_out_prod_shapes(ProbeOp::OutProd, [96, 33, 1, 1], [8, 33, 2, 1], 1.0e-4);
}

/// The same boundary sweep on a quantized `src0`, where the tiling also moved the
/// per-element block/`iqs` selection into the cooperative load.
///
/// Q8_0 and Q4_K cover both `QUANT_R` branches of that selection, which is the part
/// of the shader most likely to break under retiling: for `QUANT_R == 2` the two
/// values a `dequantize()` call returns are half a block apart rather than adjacent.
#[cfg(retro_vulkan)]
#[test]
fn out_prod_quant_vulkan_matches_cpu_on_tile_boundaries() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    for op in [ProbeOp::OutProdQ80, ProbeOp::OutProdQ4K] {
        // ne00 must stay a multiple of the block size (32 for Q8_0, 256 for K).
        let block = if op == ProbeOp::OutProdQ4K { 256 } else { 32 };
        for (rows, k, ne10) in [(2, 17, 8), (1, 5, 3), (3, 129, 8), (2, 16, 40)] {
            compare_out_prod(op, rows * block, k, ne10, 2.0e-3);
        }
        // Batched, but *not* src0-broadcast over the batch: the F32 CPU out_prod
        // accepts a broadcast src0 (it asserts ne2 % ne02 == 0 and derives dps2, as
        // the F32 case above exercises), while the quantized CPU out_prod asserts
        // ne02 == ne12 outright. So [.., 1, 1] x [.., 2, 1] has no CPU oracle to
        // compare against for a quantized src0 -- it aborts in the reference, not in
        // the shader. Matching ne02 to ne12 still covers what the retiling moved
        // here, since the batch is a dispatch dimension and the tile decomposition
        // is per-plane either way.
        compare_out_prod_shapes(op, [2 * block, 33, 2, 1], [8, 33, 2, 1], 2.0e-3);
    }
}

#[cfg(retro_vulkan)]
#[test]
fn out_prod_q8_0_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // ne00 must be a multiple of the Q8_0 block size (32).
    compare_out_prod(ProbeOp::OutProdQ80, 64, 40, 16, 1.0e-3);
}

#[cfg(retro_vulkan)]
#[test]
fn out_prod_q5_0_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // ne00 must be a multiple of the Q5_0 block size (32).
    compare_out_prod(ProbeOp::OutProdQ50, 64, 40, 16, 1.0e-3);
}

#[cfg(retro_vulkan)]
#[test]
fn out_prod_q4_q5_legacy_quants_vulkan_match_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    for op in [
        ProbeOp::OutProdQ40,
        ProbeOp::OutProdQ41,
        ProbeOp::OutProdQ51,
    ] {
        compare_out_prod(op, 64, 40, 17, 2.0e-3);
    }
}

#[cfg(retro_vulkan)]
#[test]
fn out_prod_k_quants_vulkan_match_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let ops = [
        ProbeOp::OutProdQ2K,
        ProbeOp::OutProdQ3K,
        ProbeOp::OutProdQ4K,
        ProbeOp::OutProdQ5K,
        ProbeOp::OutProdQ6K,
    ];
    for op in ops {
        // One partial output tile, then two K blocks over two batch planes.
        compare_out_prod_shapes(op, [256, 7, 1, 1], [11, 7, 1, 1], 2.0e-3);
        compare_out_prod_shapes(op, [512, 9, 2, 1], [5, 9, 2, 1], 2.0e-3);
    }
}

/// Every type in the fork's decodable-types table, not a hand-picked subset. See
/// `common::assert_out_prod_all_dequant_types_match_cpu`.
#[cfg(retro_vulkan)]
#[test]
fn out_prod_all_dequant_types_vulkan_match_cpu() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    common::assert_out_prod_all_dequant_types_match_cpu("vulkan");
    common::assert_out_prod_extra_types_match_cpu(true, "vulkan");
}

#[cfg(retro_vulkan)]
#[test]
fn out_prod_quant_vulkan_native_is_independent_of_the_cuda_budget() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    common::assert_out_prod_quant_budget_independent(true, "vulkan");
}

