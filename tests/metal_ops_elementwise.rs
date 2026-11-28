//! Elementwise and row-wise backward ops - SiLU, RMS norm, L2 norm, softmax,
//! get_rows and repeat gradients - each run on identical inputs on the CPU
//! (reference) and on Metal, outputs matched within a tight tolerance.

mod common;

#[cfg(retro_metal)]
use common::metal_probe::*;
#[cfg(retro_metal)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_metal)]
#[test]
fn silu_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // A few shapes: a flat vector, a 2D matrix, and a non-power-of-two size that
    // forces a partial final threadgroup.
    let shapes: [[i64; 4]; 3] = [[4096, 1, 1, 1], [512, 33, 1, 1], [1000, 1, 1, 1]];
    for (k, ne) in shapes.iter().enumerate() {
        let n = ne.iter().product::<i64>() as usize;
        let dy = pseudo_random(n, 0x1234 + k as u64, 1.0);
        let x = pseudo_random(n, 0x9999 + k as u64, 6.0); // wide range exercises the sigmoid tails
        assert_metal_matches_cpu(ProbeOp::SiluBack, *ne, &dy, &x, [0.0, 0.0], 1e-5);
    }
}

#[cfg(retro_metal)]
#[test]
fn rms_norm_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // [ne0 (row width), nrows,...]. Include non-multiple-of-32 row widths to
    // exercise the partial simdgroup reduction (33 is the regression case for
    // the nth-clamp dispatch bug), and multiple rows/batches.
    let shapes: [[i64; 4]; 4] = [
        [1024, 8, 1, 1],
        [100, 4, 1, 1],
        [256, 3, 2, 1],
        [33, 5, 1, 1],
    ];
    let eps = 1e-5_f32;
    for (k, ne) in shapes.iter().enumerate() {
        let n = ne.iter().product::<i64>() as usize;
        let dy = pseudo_random(n, 0x2222 + k as u64, 1.0);
        let x = pseudo_random(n, 0x5555 + k as u64, 2.0);
        // Reduction order differs from CPU -> looser tolerance.
        assert_metal_matches_cpu(ProbeOp::RmsNormBack, *ne, &dy, &x, [eps, 0.0], 2e-4);
    }
}

#[cfg(retro_metal)]
#[test]
fn l2_norm_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    let ne = [100_i64, 4, 1, 1];
    let n = ne.iter().product::<i64>() as usize;
    let dy = pseudo_random(n, 0x2244, 1.0);
    let x = pseudo_random(n, 0x6688, 2.0);
    assert_metal_matches_cpu(ProbeOp::L2NormBack, ne, &dy, &x, [1e-5, 0.0], 2e-4);

    // Exercise the forward norm clamp and its constant-scale derivative.
    let tiny_x = vec![1e-9_f32; n];
    assert_metal_matches_cpu(ProbeOp::L2NormBack, ne, &dy, &tiny_x, [0.1, 0.0], 2e-4);
}

#[cfg(retro_metal)]
#[test]
fn soft_max_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // y must be a valid softmax output (rows sum to 1). Sweep the attention
    // scale, and include non-multiple-of-32 row widths (33 exercises the
    // partial-simdgroup reduction path).
    let shapes: [[i64; 4]; 4] = [
        [128, 128, 4, 1],
        [512, 16, 1, 1],
        [100, 7, 1, 1],
        [33, 5, 1, 1],
    ];
    let scales = [1.0_f32, 0.088_388_35]; // 1/sqrt(128) is the Qwen3 head scale
    for (k, ne) in shapes.iter().enumerate() {
        let n = ne.iter().product::<i64>() as usize;
        let width = ne[0] as usize;
        let dy = pseudo_random(n, 0x3333 + k as u64, 1.0);
        let y = softmax_rows(&pseudo_random(n, 0x7777 + k as u64, 3.0), width);
        for &scale in &scales {
            assert_metal_matches_cpu(ProbeOp::SoftMaxBack, *ne, &dy, &y, [scale, 0.0], 1e-5);
        }
    }
}

#[cfg(retro_metal)]
#[test]
fn get_rows_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // src0 = grad rows [n_embd, n_rows], src1 = row indices (with deliberate
    // duplicates, so the atomic scatter-add accumulation is exercised),
    // src2 = shape template [n_embd, n_vocab] (data unused).
    struct Case {
        n_embd: i64,
        n_rows: i64,
        n_vocab: i64,
        indices: Vec<f32>,
    }
    let cases = [
        Case {
            n_embd: 64,
            n_rows: 16,
            n_vocab: 100,
            // duplicates: rows 3 and 42 are hit multiple times
            indices: vec![
                3.0, 42.0, 0.0, 99.0, 3.0, 17.0, 42.0, 3.0, 55.0, 42.0, 1.0, 98.0, 3.0, 0.0, 77.0,
                42.0,
            ],
        },
        Case {
            n_embd: 33, // non-multiple-of-32 row width
            n_rows: 4,
            n_vocab: 10,
            indices: vec![7.0, 7.0, 7.0, 7.0], // all rows collapse into one
        },
    ];
    for (k, c) in cases.iter().enumerate() {
        assert_eq!(c.indices.len(), c.n_rows as usize);
        let ne_a: [i64; 4] = [c.n_embd, c.n_rows, 1, 1];
        let ne_b: [i64; 4] = [c.n_rows, 1, 1, 1];
        let ne_c: [i64; 4] = [c.n_embd, c.n_vocab, 1, 1];
        let n_out = (c.n_embd * c.n_vocab) as usize;
        let grads = pseudo_random((c.n_embd * c.n_rows) as usize, 0xbbbb + k as u64, 1.0);
        let template: Vec<f32> = Vec::new(); // shape-only input, never read
        let cpu = probe_op(
            ProbeOp::GetRowsBack,
            false,
            ProbeInputs::pair(ne_a, &grads, ne_b, &c.indices)
                .with_src2(Some((ne_c, template.as_slice()))),
            [0.0, 0.0],
            n_out,
        )
        .expect("cpu get_rows_back");
        let gpu = probe_op(
            ProbeOp::GetRowsBack,
            true,
            ProbeInputs::pair(ne_a, &grads, ne_b, &c.indices)
                .with_src2(Some((ne_c, template.as_slice()))),
            [0.0, 0.0],
            n_out,
        )
        .expect("metal get_rows_back");
        assert!(
            cpu.iter().any(|v| v.abs() > 1e-6),
            "GetRowsBack case {k}: CPU output unexpectedly all ~0"
        );
        assert_close(ProbeOp::GetRowsBack, k, &cpu, &gpu, 1e-5);
    }
}

#[cfg(retro_metal)]
#[test]
fn silu_back_is_not_all_zero() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    // Guards against a kernel that "matches" only because both sides are zero.
    let ne = [256_i64, 1, 1, 1];
    let dy = pseudo_random(256, 7, 1.0);
    let x = pseudo_random(256, 11, 3.0);
    let out = probe_op(
        ProbeOp::SiluBack,
        true,
        ProbeInputs::pair(ne, &dy, ne, &x),
        [0.0, 0.0],
        256,
    )
    .expect("metal probe");
    assert!(
        out.iter().any(|v| v.abs() > 1e-4),
        "SILU_BACK output is unexpectedly all near-zero"
    );
}

/// `REPEAT_BACK` is the gradient of a broadcast `ADD`/`MUL`/`REPEAT` input: it
/// sums the destination-sized tiles of the incoming gradient. Metal had no
/// kernel for it, so any graph emitting one fell back to the CPU silently.
///
/// The cases below cover each axis broadcasting on its own and all four at
/// once, because the kernel walks the outer axes by stride and the inner one by
/// thread - a transposed pair of loop bounds only shows up when the axes differ.
#[cfg(retro_metal)]
#[test]
fn repeat_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    // (grad shape, shape it reduces onto)
    let cases = [
        ([8_i64, 1, 1, 1], [4_i64, 1, 1, 1]), // dim 0 only
        ([4, 6, 1, 1], [4, 3, 1, 1]),         // dim 1 only
        ([4, 3, 4, 1], [4, 3, 1, 1]),         // dim 2 only
        ([4, 3, 2, 6], [4, 3, 2, 2]),         // dim 3 only
        ([8, 6, 4, 2], [2, 3, 2, 1]),         // every axis at once
        ([37, 5, 1, 1], [37, 5, 1, 1]),       // no broadcast: a plain copy
        ([1024, 4, 1, 1], [1024, 1, 1, 1]),   // a realistic bias-gradient row
    ];
    for (case, (ne_a, ne_b)) in cases.into_iter().enumerate() {
        let a = pseudo_random(
            ne_a.iter().product::<i64>() as usize,
            0x5e + case as u64,
            1.0,
        );
        let b = vec![0.0_f32; ne_b.iter().product::<i64>() as usize];
        let out_len = b.len();
        let cpu = probe_op(
            ProbeOp::RepeatBack,
            false,
            ProbeInputs::pair(ne_a, &a, ne_b, &b),
            [0.0, 0.0],
            out_len,
        )
        .expect("cpu repeat_back");
        let gpu = probe_op(
            ProbeOp::RepeatBack,
            true,
            ProbeInputs::pair(ne_a, &a, ne_b, &b),
            [0.0, 0.0],
            out_len,
        )
        .expect("metal repeat_back");
        assert!(
            cpu.iter().any(|v| v.abs() > 1.0e-6),
            "case {case}: the CPU reference is all ~0, the comparison proves nothing"
        );
        assert_close(ProbeOp::RepeatBack, case, &cpu, &gpu, 1.0e-6);
    }
}

