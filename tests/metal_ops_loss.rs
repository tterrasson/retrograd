//! Loss ops: cross-entropy forward and backward, and the fused sparse
//! cross-entropy over a BF16 head, Metal against the CPU reference.

mod common;

#[cfg(retro_metal)]
use common::metal_probe::*;
#[cfg(retro_metal)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_metal)]
#[test]
fn cross_entropy_loss_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // Logits random, labels a valid distribution per row (softmax of noise,
    // close to one-hot for a wide range). Vocab-sized rows exercise the strided
    // per-row reduction; 33 the partial-simdgroup path. Output is one scalar.
    let shapes: [[i64; 4]; 3] = [[4096, 7, 1, 1], [151, 3, 1, 1], [33, 2, 1, 1]];
    for (k, ne) in shapes.iter().enumerate() {
        let n = ne.iter().product::<i64>() as usize;
        let width = ne[0] as usize;
        let logits = pseudo_random(n, 0x4444 + k as u64, 4.0);
        let labels = softmax_rows(&pseudo_random(n, 0x8888 + k as u64, 8.0), width);
        let cpu = probe_op(
            ProbeOp::CrossEntropyLoss,
            false,
            ProbeInputs::pair(*ne, &logits, *ne, &labels),
            [0.0, 0.0],
            1,
        )
        .expect("cpu cross_entropy_loss");
        let gpu = probe_op(
            ProbeOp::CrossEntropyLoss,
            true,
            ProbeInputs::pair(*ne, &logits, *ne, &labels),
            [0.0, 0.0],
            1,
        )
        .expect("metal cross_entropy_loss");
        assert!(
            cpu[0].abs() > 1e-3,
            "CrossEntropyLoss case {k}: CPU loss unexpectedly ~0 ({})",
            cpu[0]
        );
        assert_close(ProbeOp::CrossEntropyLoss, k, &cpu, &gpu, 1e-4);
    }
}

#[cfg(retro_metal)]
#[test]
fn cross_entropy_loss_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // src0 = grad of the loss (scalar), src1 = logits, src2 = labels.
    let shapes: [[i64; 4]; 3] = [[4096, 7, 1, 1], [151, 3, 1, 1], [33, 2, 1, 1]];
    let ne_grad: [i64; 4] = [1, 1, 1, 1];
    for (k, ne) in shapes.iter().enumerate() {
        let n = ne.iter().product::<i64>() as usize;
        let width = ne[0] as usize;
        let grad = [0.5_f32 + k as f32]; // non-trivial upstream gradient
        let logits = pseudo_random(n, 0x6666 + k as u64, 4.0);
        let labels = softmax_rows(&pseudo_random(n, 0xaaaa + k as u64, 8.0), width);
        let cpu = probe_op(
            ProbeOp::CrossEntropyLossBack,
            false,
            ProbeInputs::pair(ne_grad, &grad, *ne, &logits)
                .with_src2(Some((*ne, labels.as_slice()))),
            [0.0, 0.0],
            n,
        )
        .expect("cpu cross_entropy_loss_back");
        let gpu = probe_op(
            ProbeOp::CrossEntropyLossBack,
            true,
            ProbeInputs::pair(ne_grad, &grad, *ne, &logits)
                .with_src2(Some((*ne, labels.as_slice()))),
            [0.0, 0.0],
            n,
        )
        .expect("metal cross_entropy_loss_back");
        assert!(
            cpu.iter().any(|v| v.abs() > 1e-6),
            "CrossEntropyLossBack case {k}: CPU grad unexpectedly all ~0"
        );
        assert_close(ProbeOp::CrossEntropyLossBack, k, &cpu, &gpu, 1e-5);
    }
}

/// The fused sparse cross-entropy, forward and backward, over a BF16 head - a
/// tied `token_embd` in a BF16 checkpoint. The full path runs on the CPU over
/// the decoded head; the fused one on Metal over the BF16 bytes, so the bound
/// is the F32 one of `tests/fused_ce.rs`.
#[cfg(retro_metal)]
#[test]
fn fused_sparse_ce_bf16_metal_matches_cpu() {
    use retrograd::{
        FusedCeProbeInputs, FusedCeProbeShape, FusedCeWeightType, fused_sparse_ce_probe,
    };
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    const NE: usize = 64;
    const NT: usize = 5;
    const NV: usize = 300;
    let h = pseudo_random(NE * NT, 0x0ce1, 1.0);
    let w = pseudo_random(NE * NV, 0x0ce2, 1.0);
    let targets = vec![3, -1, 17, 8, 299];
    let weights = vec![1.0_f32, 0.9, 0.0, -0.6, 1.4];
    for n_tiles in [1, 3] {
        let probe = fused_sparse_ce_probe(
            FusedCeProbeShape {
                n_embd: NE,
                n_tokens: NT,
                n_vocab: NV,
                n_tiles,
                seq_chunk: 0,
                w_type: FusedCeWeightType::Ggml(GGML_TYPE_BF16 as i32),
            },
            true,
            FusedCeProbeInputs {
                h: &h,
                w: &w,
                targets: &targets,
                weights: &weights,
                bias: None,
            },
            1.5,
        )
        .expect("fused CE over a BF16 head on Metal");
        assert!(
            (probe.loss_full - probe.loss_fused).abs() < 2.0e-4,
            "C={n_tiles}: loss full {} != fused {}",
            probe.loss_full,
            probe.loss_fused
        );
        assert!(probe.grad_h_full.iter().any(|v| v.abs() > 1e-6));
        for (i, (&full, &fused)) in probe
            .grad_h_full
            .iter()
            .zip(&probe.grad_h_fused)
            .enumerate()
        {
            assert!(
                (full - fused).abs() < 2.0e-4 + 1.0e-3 * full.abs(),
                "C={n_tiles}: grad_h[{i}] full {full} != fused {fused}"
            );
        }
    }
}

