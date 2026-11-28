//! Losses on CUDA against the CPU reference: cross-entropy forward and backward, and the fused sparse cross-entropy for float and quantized heads.

mod common;

#[cfg(retro_cuda)]
use common::cuda_probe::*;
#[cfg(retro_cuda)]
use retrograd::{
    FusedCeProbeInputs, FusedCeProbeShape, FusedCeWeightType, ProbeInputs, ProbeOp,
    fused_sparse_ce_probe, probe_op,
};

#[cfg(retro_cuda)]
#[test]
fn cross_entropy_loss_forward_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let nc = 128_i64;
    let nr = 8_i64;
    let logits = pseudo_random((nc * nr) as usize, 0xce10, 3.0);
    let mut labels = vec![0.0_f32; (nc * nr) as usize];
    for row in 0..nr {
        let hot = (row as usize * 11 + 5) % nc as usize;
        labels[row as usize * nc as usize + hot] = 1.0;
    }
    let shape = [nc, nr, 1, 1];
    let cpu = probe_op(
        ProbeOp::CrossEntropyLoss,
        false,
        ProbeInputs::pair(shape, &logits, shape, &labels),
        [0.0, 0.0],
        1,
    )
    .expect("CPU cross_entropy_loss forward probe");
    let cuda = probe_op(
        ProbeOp::CrossEntropyLoss,
        true,
        ProbeInputs::pair(shape, &logits, shape, &labels),
        [0.0, 0.0],
        1,
    )
    .expect("CUDA cross_entropy_loss forward probe");
    assert_close(ProbeOp::CrossEntropyLoss, &cpu, &cuda, 1.0e-4);
}

#[cfg(retro_cuda)]
#[test]
fn cross_entropy_loss_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let nc = 64_i64;
    let nr = 4_i64;
    let logits = pseudo_random((nc * nr) as usize, 0xce11, 3.0);
    let mut labels = vec![0.0_f32; (nc * nr) as usize];
    for row in 0..nr {
        let hot = (row as usize * 7 + 3) % nc as usize;
        labels[row as usize * nc as usize + hot] = 1.0;
    }
    let grad = [1.5_f32];
    let out_len = (nc * nr) as usize;
    let cpu = probe_op(
        ProbeOp::CrossEntropyLossBack,
        false,
        ProbeInputs::pair([1, 1, 1, 1], &grad, [nc, nr, 1, 1], &logits)
            .with_src2(Some(([nc, nr, 1, 1], &labels))),
        [0.0, 0.0],
        out_len,
    )
    .expect("CPU cross_entropy_loss_back probe");
    let cuda = probe_op(
        ProbeOp::CrossEntropyLossBack,
        true,
        ProbeInputs::pair([1, 1, 1, 1], &grad, [nc, nr, 1, 1], &logits)
            .with_src2(Some(([nc, nr, 1, 1], &labels))),
        [0.0, 0.0],
        out_len,
    )
    .expect("CUDA cross_entropy_loss_back probe");
    assert_close(ProbeOp::CrossEntropyLossBack, &cpu, &cuda, 1.0e-5);
}

#[cfg(retro_cuda)]
#[test]
fn fused_sparse_ce_cuda_matches_cpu_for_float_and_quant_heads() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let _guard = common::serialize_models();
    const NE: usize = 256;
    const NT: usize = 5;
    const NV: usize = 300;
    let h = pseudo_random(NE * NT, 0xCE01, 1.2);
    let w = pseudo_random(NE * NV, 0xCE02, 0.8);
    let targets = [3, -1, 17, 8, 299];
    let weights = [1.0_f32, 0.9, 0.0, -0.6, 1.4];

    for w_type in [
        FusedCeWeightType::F32,
        FusedCeWeightType::F16,
        FusedCeWeightType::Q8_0,
        FusedCeWeightType::Q4K,
        FusedCeWeightType::Q5K,
        FusedCeWeightType::Q6K,
    ] {
        let probe = fused_sparse_ce_probe(
            FusedCeProbeShape {
                n_embd: NE,
                n_tokens: NT,
                n_vocab: NV,
                n_tiles: 8,
                seq_chunk: 0,
                w_type,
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
        .expect("CUDA fused sparse CE probe");
        let loss_gap = (probe.loss_full - probe.loss_fused).abs();
        assert!(
            loss_gap < 5.0e-4,
            "{w_type:?}: loss gap {loss_gap}: CPU={} CUDA={}",
            probe.loss_full,
            probe.loss_fused,
        );
        let max_grad_gap = probe
            .grad_h_full
            .iter()
            .zip(&probe.grad_h_fused)
            .map(|(cpu, cuda)| (cpu - cuda).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_grad_gap < 3.0e-3,
            "{w_type:?}: max grad_h gap {max_grad_gap}"
        );
        eprintln!(
            "FUSED_SPARSE_CE {w_type:?}: loss gap={loss_gap:e}, max grad gap={max_grad_gap:e}"
        );
    }
}

/// The in-kernel decode of a quantized head is a second numerical regime for the
/// same operator: the dot products are accumulated in F32 by a shared-memory tile
/// instead of by cuBLAS, so the summation order differs and the gaps are pinned
/// here rather than by weakening the default path's case above. `n_embd` is a
/// whole number of 256-element tiles, which is the path's own precondition - a
/// head that is not falls back and would silently measure the default path.
///
/// The second half is the output that matters: with no logits and no
/// F32 view of the head, `chunked_ce_tiles` and `chunked_ce_seq_chunk` size
/// nothing, so the result must be *identical* across them, not merely close.
#[cfg(retro_cuda)]
#[test]
fn fused_sparse_ce_cuda_decodes_a_quantized_head_in_kernel() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let _guard = common::serialize_models();
    const NE: usize = 256;
    const NT: usize = 5;
    const NV: usize = 300;
    let h = pseudo_random(NE * NT, 0xCE11, 1.2);
    let w = pseudo_random(NE * NV, 0xCE12, 0.8);
    let targets = [3, -1, 17, 8, 299];
    let weights = [1.0_f32, 0.9, 0.0, -0.6, 1.4];
    let inputs = FusedCeProbeInputs {
        h: &h,
        w: &w,
        targets: &targets,
        weights: &weights,
        bias: None,
    };
    let shape = |n_tiles: usize, seq_chunk: usize, w_type: FusedCeWeightType| FusedCeProbeShape {
        n_embd: NE,
        n_tokens: NT,
        n_vocab: NV,
        n_tiles,
        seq_chunk,
        w_type,
    };

    for w_type in [
        FusedCeWeightType::F16,
        FusedCeWeightType::Q4_0,
        FusedCeWeightType::Q8_0,
        FusedCeWeightType::Q4K,
        FusedCeWeightType::Q5K,
        FusedCeWeightType::Q6K,
    ] {
        let _mode = common::EnvGuard::set("GGML_CUDA_CE_QHEAD", "1");
        let probe = fused_sparse_ce_probe(shape(8, 0, w_type), true, inputs, 1.5)
            .expect("CUDA in-kernel decode fused sparse CE probe");
        let loss_gap = (probe.loss_full - probe.loss_fused).abs();
        assert!(
            loss_gap < 5.0e-4,
            "{w_type:?}: loss gap {loss_gap}: full={} decode={}",
            probe.loss_full,
            probe.loss_fused,
        );
        let max_grad_gap = probe
            .grad_h_full
            .iter()
            .zip(&probe.grad_h_fused)
            .map(|(full, decode)| (full - decode).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_grad_gap < 3.0e-3,
            "{w_type:?}: max grad_h gap {max_grad_gap}"
        );

        // Every tiling knob of the default path is inert on this one.
        for (n_tiles, seq_chunk) in [(1, 0), (32, 0), (8, 1), (8, 2)] {
            let other = fused_sparse_ce_probe(shape(n_tiles, seq_chunk, w_type), true, inputs, 1.5)
                .expect("CUDA in-kernel decode fused sparse CE probe");
            assert_eq!(
                other.loss_fused, probe.loss_fused,
                "{w_type:?}: loss moved with n_tiles={n_tiles} seq_chunk={seq_chunk}"
            );
            assert_eq!(
                other.grad_h_fused, probe.grad_h_fused,
                "{w_type:?}: grad_h moved with n_tiles={n_tiles} seq_chunk={seq_chunk}"
            );
        }
        eprintln!(
            "FUSED_SPARSE_CE decode {w_type:?}: loss gap={loss_gap:e}, max grad gap={max_grad_gap:e}"
        );
    }
}

// ---------------------------------------------------------------------------
// Model-dependent placement/training tests. They require a small GGUF fixture
// (RETRO_CUDA_TEST_MODEL, defaulting to the in-repo CPU fixture) and skip when
// it is not present.
