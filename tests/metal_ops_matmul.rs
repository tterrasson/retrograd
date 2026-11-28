//! The `out_prod` family - F32, Q8_0/Q5_0/K-quant and BF16 `src0` - plus the ACC
//! rejoinder of fused QKV views: aligned shapes, the tiled-kernel boundary
//! sweeps, and the `#[ignore]`d timing benchmarks.

mod common;

#[cfg(retro_metal)]
use common::metal_probe::*;
#[cfg(retro_metal)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_metal)]
#[test]
fn out_prod_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // out_prod(a, b): a=[M,K], b=[N,K] -> dst=[M,N]; dst[m,n] = Σ_k a[m,k]*b[n,k].
    // Test a plain matrix, a batched case (ne2>1), and the rank-1 LoRA shape.
    struct Case {
        ne_a: [i64; 4],
        ne_b: [i64; 4],
        out_len: usize,
    }
    let cases = [
        Case {
            ne_a: [4, 3, 1, 1],
            ne_b: [5, 3, 1, 1],
            out_len: 4 * 5,
        },
        Case {
            ne_a: [8, 7, 2, 1],
            ne_b: [6, 7, 2, 1],
            out_len: 8 * 6 * 2,
        },
        Case {
            ne_a: [1024, 16, 1, 1],
            ne_b: [1, 16, 1, 1],
            out_len: 1024,
        }, // rank-1 LoRA
    ];
    for (i, c) in cases.iter().enumerate() {
        let na = c.ne_a.iter().product::<i64>() as usize;
        let nb = c.ne_b.iter().product::<i64>() as usize;
        let a = pseudo_random(na, 0x71 + i as u64, 1.0);
        let b = pseudo_random(nb, 0x91 + i as u64, 1.0);
        let cpu = probe_op(
            ProbeOp::OutProd,
            false,
            ProbeInputs::pair(c.ne_a, &a, c.ne_b, &b),
            [0.0, 0.0],
            c.out_len,
        )
        .expect("cpu out_prod");
        let gpu = probe_op(
            ProbeOp::OutProd,
            true,
            ProbeInputs::pair(c.ne_a, &a, c.ne_b, &b),
            [0.0, 0.0],
            c.out_len,
        )
        .expect("metal out_prod");
        assert_close(ProbeOp::OutProd, i, &cpu, &gpu, 1e-3);
    }
}

/// ACC is how the backward of fused QKV views rejoins Q/K/V gradients.
/// Its initial copy must cover the whole row, including elements outside the
/// slice being added and rows wider than a Metal threadgroup (Julia: 1152).
#[cfg(retro_metal)]
#[test]
fn acc_preserves_wide_rows_metal_matches_cpu() {
    assert!(common::gpu_device_present(), "Metal device required");
    // All extents are positive, products fit usize, and offsets <= 4096 are
    // exactly representable as F32 in the probe's parameter slot.
    for (case, width) in [192, 1024, 1152, 2305, 4096].into_iter().enumerate() {
        for offset in [0, width / 3, width - 64] {
            let ne_a = [width, 7, 2, 2];
            let ne_b = [64, 6, 2, 2];
            let a = pseudo_random((width * 7 * 2 * 2) as usize, 0xac01, 1.0);
            let b = pseudo_random(64 * 6 * 2 * 2, 0xac02, 1.0);
            let inputs = || ProbeInputs::pair(ne_a, &a, ne_b, &b);
            let cpu = probe_op(ProbeOp::Acc, false, inputs(), [offset as f32, 0.0], a.len())
                .expect("CPU ACC");
            let gpu = probe_op(ProbeOp::Acc, true, inputs(), [offset as f32, 0.0], a.len())
                .expect("Metal ACC");
            assert_close(ProbeOp::Acc, case, &cpu, &gpu, 1.0e-6);
        }
    }
}

#[cfg(retro_metal)]
#[test]
fn out_prod_q8_0_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // Same contraction as OutProd but src0 is quantized to Q8_0 inside the
    // probe (both backends dequantize identical blocks). ne_a[0] must be a
    // multiple of 32. Cover: single block, several blocks per row, a batched
    // case, and the real activation-gradient shape dx = out_prod(W, dy) with a
    // weight-sized src0 and a skinny src1.
    struct Case {
        ne_a: [i64; 4],
        ne_b: [i64; 4],
        out_len: usize,
    }
    let cases = [
        Case {
            ne_a: [32, 3, 1, 1],
            ne_b: [5, 3, 1, 1],
            out_len: 32 * 5,
        },
        Case {
            ne_a: [96, 7, 1, 1],
            ne_b: [6, 7, 1, 1],
            out_len: 96 * 6,
        },
        Case {
            ne_a: [64, 5, 2, 1],
            ne_b: [4, 5, 2, 1],
            out_len: 64 * 4 * 2,
        },
        Case {
            ne_a: [1024, 512, 1, 1],
            ne_b: [16, 512, 1, 1],
            out_len: 1024 * 16,
        },
    ];
    for (i, c) in cases.iter().enumerate() {
        let na = c.ne_a.iter().product::<i64>() as usize;
        let nb = c.ne_b.iter().product::<i64>() as usize;
        let a = pseudo_random(na, 0xd1 + i as u64, 1.0);
        let b = pseudo_random(nb, 0xe1 + i as u64, 1.0);
        let cpu = probe_op(
            ProbeOp::OutProdQ80,
            false,
            ProbeInputs::pair(c.ne_a, &a, c.ne_b, &b),
            [0.0, 0.0],
            c.out_len,
        )
        .expect("cpu out_prod q8_0");
        let gpu = probe_op(
            ProbeOp::OutProdQ80,
            true,
            ProbeInputs::pair(c.ne_a, &a, c.ne_b, &b),
            [0.0, 0.0],
            c.out_len,
        )
        .expect("metal out_prod q8_0");
        assert!(
            cpu.iter().any(|v| v.abs() > 1e-3),
            "OutProdQ80 case {i}: CPU output unexpectedly all ~0"
        );
        assert_close(ProbeOp::OutProdQ80, i, &cpu, &gpu, 1e-3);
    }
}

#[cfg(retro_metal)]
#[test]
fn out_prod_q5_0_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // Q5_0 is the quantization used by gemma-3-270m's activation-gradient
    // OUT_PROD nodes. Include multiple blocks, batches, and a skinny dy.
    let cases = [
        ([32, 3, 1, 1], [5, 3, 1, 1]),
        ([96, 7, 2, 1], [6, 7, 2, 1]),
        ([640, 128, 1, 1], [32, 128, 1, 1]),
    ];
    for (i, (ne_a, ne_b)) in cases.into_iter().enumerate() {
        let a = pseudo_random(ne_a.iter().product::<i64>() as usize, 0xf1 + i as u64, 1.0);
        let b = pseudo_random(ne_b.iter().product::<i64>() as usize, 0x101 + i as u64, 1.0);
        let out_len = (ne_a[0] * ne_b[0] * ne_b[2] * ne_b[3]) as usize;
        let cpu = probe_op(
            ProbeOp::OutProdQ50,
            false,
            ProbeInputs::pair(ne_a, &a, ne_b, &b),
            [0.0, 0.0],
            out_len,
        )
        .expect("cpu out_prod q5_0");
        let gpu = probe_op(
            ProbeOp::OutProdQ50,
            true,
            ProbeInputs::pair(ne_a, &a, ne_b, &b),
            [0.0, 0.0],
            out_len,
        )
        .expect("metal out_prod q5_0");
        assert_close(ProbeOp::OutProdQ50, i, &cpu, &gpu, 1e-3);
    }
}

#[cfg(retro_metal)]
#[test]
fn out_prod_k_quants_metal_match_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    let quant_ops = [
        ProbeOp::OutProdQ2K,
        ProbeOp::OutProdQ3K,
        ProbeOp::OutProdQ4K,
        ProbeOp::OutProdQ5K,
        ProbeOp::OutProdQ6K,
    ];
    // Exercise two K-blocks, a partial output-row tile, and batched planes.
    let cases = [
        ([256, 7, 1, 1], [11, 7, 1, 1]),
        ([512, 9, 2, 1], [5, 9, 2, 1]),
    ];
    for (op_index, op) in quant_ops.into_iter().enumerate() {
        for (case_index, (ne_a, ne_b)) in cases.into_iter().enumerate() {
            let a = pseudo_random(
                ne_a.iter().product::<i64>() as usize,
                0x120 + 17 * op_index as u64 + case_index as u64,
                1.0,
            );
            let b = pseudo_random(
                ne_b.iter().product::<i64>() as usize,
                0x220 + 17 * op_index as u64 + case_index as u64,
                1.0,
            );
            let out_len = (ne_a[0] * ne_b[0] * ne_b[2] * ne_b[3]) as usize;
            let cpu = probe_op(
                op,
                false,
                ProbeInputs::pair(ne_a, &a, ne_b, &b),
                [0.0, 0.0],
                out_len,
            )
            .expect("cpu K-quant out_prod");
            let gpu = probe_op(
                op,
                true,
                ProbeInputs::pair(ne_a, &a, ne_b, &b),
                [0.0, 0.0],
                out_len,
            )
            .expect("metal K-quant out_prod");
            assert_close(op, case_index, &cpu, &gpu, 2e-3);
        }
    }
}

/// Every type the fork claims a training kernel can decode in place must produce
/// the CPU's `out_prod` on Metal -- not a hand-picked subset. See
/// `common::assert_out_prod_all_dequant_types_match_cpu` for why this is driven by
/// the fork's own table and why it is not vacuous.
#[cfg(retro_metal)]
#[test]
fn out_prod_all_dequant_types_metal_match_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    common::assert_out_prod_all_dequant_types_match_cpu("metal");
}

/// The other half of the sweep above: a type the table does not list must be refused,
/// not aborted on. See `common::assert_out_prod_rejects_unlisted_type`.
#[test]
fn out_prod_quant_rejects_a_type_outside_the_table() {
    common::assert_out_prod_rejects_unlisted_type(false);
    if common::gpu_device_present() {
        common::assert_out_prod_rejects_unlisted_type(true);
    }
}

/// Runs one `out_prod` shape on both backends and asserts closeness. Shared by
/// the tile-boundary sweeps below; `op` selects the F32 or a quantized-src0
/// kernel, which differ only in how the tile is filled.
#[cfg(retro_metal)]
fn compare_out_prod_shapes(op: ProbeOp, ne_a: [i64; 4], ne_b: [i64; 4], tolerance: f32) {
    compare_out_prod_with(op, [0.0, 0.0], ne_a, ne_b, tolerance);
}

/// [`compare_out_prod_shapes`] with the probe parameters spelled out, for
/// `OutProdQuant`, whose `src0` type is `params[0]`.
#[cfg(retro_metal)]
fn compare_out_prod_with(
    op: ProbeOp,
    params: [f32; 2],
    ne_a: [i64; 4],
    ne_b: [i64; 4],
    tolerance: f32,
) {
    let a = pseudo_random(
        ne_a.iter().product::<i64>() as usize,
        0x0a11 ^ op as u64 ^ ne_a[0] as u64,
        1.0,
    );
    let b = pseudo_random(
        ne_b.iter().product::<i64>() as usize,
        0xb0b0 ^ op as u64 ^ ne_b[2] as u64,
        1.0,
    );
    let out_len = (ne_a[0] * ne_b[0] * ne_b[2] * ne_b[3]) as usize;
    let cpu = probe_op(
        op,
        false,
        ProbeInputs::pair(ne_a, &a, ne_b, &b),
        params,
        out_len,
    )
    .expect("cpu out_prod");
    let gpu = probe_op(
        op,
        true,
        ProbeInputs::pair(ne_a, &a, ne_b, &b),
        params,
        out_len,
    )
    .expect("metal out_prod");
    assert_close(op, 0, &cpu, &gpu, tolerance);
}

#[cfg(retro_metal)]
fn compare_out_prod(op: ProbeOp, ne00: i64, k: i64, ne10: i64, tolerance: f32) {
    compare_out_prod_shapes(op, [ne00, k, 1, 1], [ne10, k, 1, 1], tolerance);
}

/// Shapes that exercise the boundaries of the tiled `out_prod` kernel (ported
/// from the Vulkan shader).
///
/// The kernel computes a 64x16 dst tile per threadgroup with a 16-deep
/// reduction slice. That puts a boundary everywhere: dst rows do not align to
/// the tile, dst columns below 16
/// leave part of the tile inactive, and a reduction length that is not a
/// multiple of the slice depth relies on the padded lanes contributing exactly
/// zero.
///
/// `ne10 = 8` is the case that matters most in practice - it is the nominal
/// `n_ubatch`, so it is the shape the training graph actually dispatches.
///
/// Tolerances are deliberately those of the aligned cases above: the rewrite
/// preserves the summation order exactly, so it has no licence to be less
/// accurate. Widening one here would mean the arithmetic changed.
#[cfg(retro_metal)]
#[test]
fn out_prod_metal_matches_cpu_on_tile_boundaries() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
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
    // Batched, including src0 broadcast over the batch dimension (dps2 > 1).
    compare_out_prod_shapes(ProbeOp::OutProd, [96, 33, 2, 1], [8, 33, 2, 1], 1.0e-4);
    compare_out_prod_shapes(ProbeOp::OutProd, [96, 33, 1, 1], [8, 33, 2, 1], 1.0e-4);
}

/// The same boundary sweep on a quantized `src0`, where the tiling also moved
/// the block/lane selection into the cooperative load.
///
/// Q8_0 and Q4_K cover the two shapes that selection takes: Q8_0 decodes one
/// element per thread, while the K-quants decode a whole 16-value chunk per
/// thread - the branch most likely to break under retiling, since it is the one
/// that assumes a chunk never straddles the tensor end or a QK_K block.
#[cfg(retro_metal)]
#[test]
fn out_prod_quant_metal_matches_cpu_on_tile_boundaries() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    for op in [ProbeOp::OutProdQ80, ProbeOp::OutProdQ4K] {
        // ne00 must stay a multiple of the block size (32 for Q8_0, 256 for K).
        let block = if op == ProbeOp::OutProdQ4K { 256 } else { 32 };
        for (rows, k, ne10) in [(2, 17, 8), (1, 5, 3), (3, 129, 8), (2, 16, 40)] {
            compare_out_prod(op, rows * block, k, ne10, 2.0e-3);
        }
        // Batched with ne02 == ne12: the quantized CPU out_prod asserts that
        // equality outright (unlike the F32 one, which derives a broadcast
        // factor), so a src0-broadcast case would abort in the oracle rather
        // than test the kernel.
        compare_out_prod_shapes(op, [2 * block, 33, 2, 1], [8, 33, 2, 1], 2.0e-3);
    }
}

/// The boundary sweep on a BF16 `src0`: `dx = out_prod(W, dy)` for every
/// projection of a BF16 checkpoint, frozen or trained.
///
/// BF16 decodes exactly - the stored word is the top half of the F32 - so the
/// CPU and Metal sum the very same F32 operands and the bound is the F32
/// kernel's, not a quantized one. Row widths are multiples of 16, the chunk a
/// thread decodes; the batched case keeps `ne02 == ne12`, which the CPU's
/// non-F32 `out_prod` asserts.
#[cfg(retro_metal)]
#[test]
fn out_prod_bf16_metal_matches_cpu_on_tile_boundaries() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    let params = [GGML_TYPE_BF16, 0.0];
    for (ne00, k, ne10) in [
        (64, 16, 8),   // nominal ubatch: half the tile's columns are inactive
        (144, 17, 8),  // dst rows unaligned to the 64-row tile, k unaligned to 16
        (16, 1, 1),    // one chunk, reduction and dst of length one
        (48, 5, 3),    // every dimension below its tile extent
        (256, 129, 8), // several full row tiles, reduction just past a slice
        (64, 48, 40),  // more dst columns than one tile
        (1024, 64, 8), // a hidden-state-wide row
    ] {
        compare_out_prod_with(
            ProbeOp::OutProdQuant,
            params,
            [ne00, k, 1, 1],
            [ne10, k, 1, 1],
            1.0e-4,
        );
    }
    compare_out_prod_with(
        ProbeOp::OutProdQuant,
        params,
        [96, 33, 2, 1],
        [8, 33, 2, 1],
        1.0e-4,
    );
}

/// A BF16 row whose width is not a whole number of 16-value chunks is refused by
/// the Metal gate - the training graph then places the node elsewhere - rather
/// than read past the tensor or abort. The CPU still computes it.
#[cfg(retro_metal)]
#[test]
fn out_prod_bf16_metal_refuses_a_row_that_is_not_whole_chunks() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    let ne_a = [24_i64, 5, 1, 1];
    let ne_b = [3_i64, 5, 1, 1];
    let a = pseudo_random(24 * 5, 0x0b16, 1.0);
    let b = pseudo_random(3 * 5, 0x0b17, 1.0);
    let params = [GGML_TYPE_BF16, 0.0];
    let cpu = probe_op(
        ProbeOp::OutProdQuant,
        false,
        ProbeInputs::pair(ne_a, &a, ne_b, &b),
        params,
        24 * 3,
    )
    .expect("the CPU decodes BF16 at any row width");
    assert!(cpu.iter().any(|v| v.abs() > 1e-6));
    let error = probe_op(
        ProbeOp::OutProdQuant,
        true,
        ProbeInputs::pair(ne_a, &a, ne_b, &b),
        params,
        24 * 3,
    )
    .expect_err("a 24-wide BF16 row is not whole chunks");
    assert!(
        error.to_string().contains("BF16"),
        "the refusal should name the type, got: {error}"
    );
}

/// BF16 against F16 through the same chunked loader, on the input-gradient
/// shapes of a 1024-wide model with a 3584-wide FFN. A measurement, not a test:
/// `#[ignore]`d, run it with
/// `cargo test --release --test metal_ops_matmul -- --ignored --nocapture out_prod_bf16_metal_timing`.
#[cfg(retro_metal)]
#[test]
#[ignore]
fn out_prod_bf16_metal_timing() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    const GGML_TYPE_F16: f32 = 1.0;
    for (ne00, k, ne10) in [(1024_i64, 3584_i64, 256_i64), (3584, 1024, 256)] {
        let a = pseudo_random((ne00 * k) as usize, 0x61, 1.0);
        let b = pseudo_random((ne10 * k) as usize, 0x62, 1.0);
        let ne_a = [ne00, k, 1, 1];
        let ne_b = [ne10, k, 1, 1];
        let out_len = (ne00 * ne10) as usize;
        for (name, type_id) in [("f16", GGML_TYPE_F16), ("bf16", GGML_TYPE_BF16)] {
            let run = || {
                probe_op(
                    ProbeOp::OutProdQuant,
                    true,
                    ProbeInputs::pair(ne_a, &a, ne_b, &b),
                    [type_id, 0.0],
                    out_len,
                )
                .expect("out_prod run")
            };
            // Pipeline compilation stays out of the measurement.
            run();
            let runs = 20;
            let start = std::time::Instant::now();
            for _ in 0..runs {
                run();
            }
            let elapsed = start.elapsed();
            eprintln!(
                "out_prod metal {name} [{ne00}x{k}] x [{ne10}x{k}]: {:.3} ms/run over {runs} runs \
                 (host conversion and upload included)",
                elapsed.as_secs_f64() * 1000.0 / runs as f64
            );
        }
    }
}

/// Wall-clock smoke benchmark for the tiled `out_prod`, not a correctness test:
/// `#[ignore]`d so no lane pays for it. Run it with
/// `cargo test --release --test metal_ops_matmul -- --ignored --nocapture out_prod_metal_timing`.
///
/// The shape is deliberately reduction-heavy (the axis a per-k kernel
/// synchronizes on, two threadgroup barriers per k) and thin in dst columns (the
/// training regime, where an 8x8 tile leaves most of itself idle).
#[cfg(retro_metal)]
#[test]
#[ignore]
fn out_prod_metal_timing() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    for (ne00, k, ne10) in [(4096_i64, 4096_i64, 8_i64), (1024, 1024, 16)] {
        let a = pseudo_random((ne00 * k) as usize, 0x51, 1.0);
        let b = pseudo_random((ne10 * k) as usize, 0x52, 1.0);
        let ne_a = [ne00, k, 1, 1];
        let ne_b = [ne10, k, 1, 1];
        let out_len = (ne00 * ne10) as usize;
        // One warm-up run so pipeline compilation is not in the measurement.
        probe_op(
            ProbeOp::OutProd,
            true,
            ProbeInputs::pair(ne_a, &a, ne_b, &b),
            [0.0, 0.0],
            out_len,
        )
        .expect("warm-up");

        let runs = 20;
        let start = std::time::Instant::now();
        for _ in 0..runs {
            probe_op(
                ProbeOp::OutProd,
                true,
                ProbeInputs::pair(ne_a, &a, ne_b, &b),
                [0.0, 0.0],
                out_len,
            )
            .expect("timed run");
        }
        let elapsed = start.elapsed();
        eprintln!(
            "out_prod metal [{ne00}x{k}] x [{ne10}x{k}]: {:.3} ms/run over {runs} runs",
            elapsed.as_secs_f64() * 1000.0 / runs as f64
        );
    }
}

