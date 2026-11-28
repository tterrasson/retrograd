//! SSM backward on CUDA against the CPU oracle: conv, conv-rs gather, scan, and the gated delta net across gate, chunk and beta geometries.

mod common;

#[cfg(retro_cuda)]
use common::cuda_probe::*;
#[cfg(retro_cuda)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

// SSM backward (J4.2) for recurrent models, validated against the CPU oracle.
#[cfg(retro_cuda)]
#[test]
fn ssm_conv_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let d_conv = 4_i64;
    let n_t = 6_i64;
    let ncs = d_conv - 1 + n_t;
    let d_inner = 5_i64;
    let n_s = 2_i64;
    let ne_sx = [ncs, d_inner, n_s, 1];
    let ne_c = [d_conv, d_inner, 1, 1];
    let ne_dy = [d_inner, n_t, n_s, 1];
    let sx = pseudo_random((ncs * d_inner * n_s) as usize, 0x5c04, 1.0);
    let c = pseudo_random((d_conv * d_inner) as usize, 0x5c05, 1.0);
    let dy = pseudo_random((d_inner * n_t * n_s) as usize, 0x5c06, 1.0);
    let out_len = (ncs * d_inner * n_s + d_conv * d_inner) as usize;
    let cpu = probe_op(
        ProbeOp::SsmConvBack,
        false,
        ProbeInputs::pair(ne_sx, &sx, ne_c, &c).with_src2(Some((ne_dy, &dy))),
        [0.0, 0.0],
        out_len,
    )
    .expect("CPU ssm_conv_back probe");
    let cuda = probe_op(
        ProbeOp::SsmConvBack,
        true,
        ProbeInputs::pair(ne_sx, &sx, ne_c, &c).with_src2(Some((ne_dy, &dy))),
        [0.0, 0.0],
        out_len,
    )
    .expect("CUDA ssm_conv_back probe");
    assert_close(ProbeOp::SsmConvBack, &cpu, &cuda, 1.0e-5);
}

#[cfg(retro_cuda)]
#[test]
fn ssm_scan_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // n_a0 == 1 is Mamba2's scalar per-head A; n_a0 == nc is Mamba1's per-channel
    // A. They are separate branches in the kernel, so both must be exercised.
    ssm_scan_back_case(1);
    ssm_scan_back_case(16);
}

#[cfg(retro_cuda)]
fn conv_rs_gather_case(kernel_m1: i64, n_seq_tokens: i64, k: i64) {
    let n_channels = 5_i64;
    let n_seqs = 3_i64;
    let ne0 = kernel_m1 + n_seq_tokens;
    let ne_src0 = [ne0, n_channels, n_seqs, 1];
    let src0 = pseudo_random((ne0 * n_channels * n_seqs) as usize, 0x5c07, 1.0);
    // src1 is ignored by the op but the probe ABI requires a non-null buffer.
    let ne_src1 = [1_i64, 1, 1, 1];
    let src1 = vec![0.0_f32];
    let out_len = (kernel_m1 * n_channels * n_seqs * k) as usize;
    let params = [kernel_m1 as f32, k as f32];
    let cpu = probe_op(
        ProbeOp::ConvRsGather,
        false,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        params,
        out_len,
    )
    .expect("CPU conv_rs_gather probe");
    let cuda = probe_op(
        ProbeOp::ConvRsGather,
        true,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        params,
        out_len,
    )
    .expect("CUDA conv_rs_gather probe");
    // A pure gather: the two backends must agree bit for bit.
    assert_close(ProbeOp::ConvRsGather, &cpu, &cuda, 0.0);
}

#[cfg(retro_cuda)]
#[test]
fn conv_rs_gather_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // K == 1 is the single-snapshot case; K > 1 walks the overlapping windows.
    conv_rs_gather_case(3, 8, 1);
    conv_rs_gather_case(3, 8, 5);
    // n_seq_tokens < K exercises the clamp that collapses the trailing slots
    // onto slot 0's window.
    conv_rs_gather_case(3, 2, 6);
}

#[cfg(retro_cuda)]
fn ssm_scan_back_case(n_a0: i64) {
    let (nc, nr, nh, nslot) = (16_i64, 8_i64, 4_i64, 2_i64);
    // Forty tokens cross the 32-token chunk boundary of the two-pass reference.
    let (ng, nt, ns) = (2_i64, 40_i64, 2_i64);
    assert!(n_a0 == 1 || n_a0 == nc);
    let ne_src0 = [nc, nr, nh, nslot];
    let ne_src1 = [ng, nt, ns, n_a0];

    let n_s = nc * nr * nh * nslot;
    let n_x = nr * nh * nt * ns;
    let n_dt = nh * nt * ns;
    let n_a = n_a0 * nh;
    let n_b = nc * ng * nt * ns;
    let n_c = nc * ng * nt * ns;
    let n_ds = nr * nh * nt * ns + nc * nr * nh * ns;

    let mut packed = Vec::new();
    packed.extend(pseudo_random(n_s as usize, 0x5501, 0.5));
    packed.extend(pseudo_random(n_x as usize, 0x5502, 0.5));
    packed.extend(pseudo_random(n_dt as usize, 0x5503, 0.5));
    packed.extend(
        pseudo_random(n_a as usize, 0x5504, 0.5)
            .iter()
            .map(|v| -v.abs()),
    );
    packed.extend(pseudo_random(n_b as usize, 0x5505, 0.5));
    packed.extend(pseudo_random(n_c as usize, 0x5506, 0.5));
    packed.extend((0..ns).map(|i| i as f32));
    packed.extend(pseudo_random(n_ds as usize, 0x5507, 0.5));

    let out_len = (n_x + n_dt + n_a + n_b + n_c + n_s) as usize;
    let dummy_src1 = vec![0.0_f32; (ng * nt * ns * n_a0) as usize];
    let cpu = probe_op(
        ProbeOp::SsmScanBack,
        false,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy_src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("CPU ssm_scan_back probe");
    let cuda = probe_op(
        ProbeOp::SsmScanBack,
        true,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy_src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("CUDA ssm_scan_back probe");
    assert_close(ProbeOp::SsmScanBack, &cpu, &cuda, 5.0e-3);
}

/// One gated-delta-net backward shape. `gate` scales the log-gate, which is the
/// input that decides what the chunkwise CUDA path actually does: it
/// normalises by the cumulative decay, so a gate
/// strong enough to put a chunk's cumulative decay past the F32 bound sends that
/// (chunk, unit) pair to the per-token fallback instead. Every case is therefore
/// a gate case as much as a shape case.
///
/// `spike` overrides the gate of a chosen head, in the *first* half of the
/// tokens only, with a value nothing can normalise. That is how a node gets a
/// mixed layout -- some (chunk, unit) pairs on the batched path, some on the
/// fallback, in both directions of the state chain.
#[cfg(retro_cuda)]
#[derive(Clone, Copy, Debug)]
struct GdnCase {
    kda: bool,
    k: i64,
    s_v: i64,
    h: i64,
    n_tokens: i64,
    n_seqs: i64,
    gate: f32,
    /// (head, log-gate) forced on the first half of that head's tokens.
    spike: Option<(i64, f32)>,
    beta: Option<f32>,
}

#[cfg(retro_cuda)]
impl GdnCase {
    fn new(n_tokens: i64) -> Self {
        Self {
            kda: false,
            k: 1,
            s_v: 32,
            h: 4,
            n_tokens,
            n_seqs: 2,
            gate: 0.3,
            spike: None,
            beta: None,
        }
    }

    fn packed(&self) -> (Vec<f32>, [i64; 4], [i64; 4], Vec<(&'static str, usize)>) {
        let Self {
            kda,
            k,
            s_v,
            h,
            n_tokens,
            n_seqs,
            gate,
            spike,
            beta,
        } = *self;
        let n_qkv = s_v * h * n_tokens * n_seqs;
        let n_g = (if kda { s_v } else { 1 }) * h * n_tokens * n_seqs;
        let n_beta = h * n_tokens * n_seqs;
        let n_state = s_v * s_v * h * n_seqs;
        let n_grad = n_qkv + k * n_state;

        let mut packed = Vec::new();
        packed.extend(pseudo_random(n_qkv as usize, 0x6601, 0.5)); // q
        packed.extend(pseudo_random(n_qkv as usize, 0x6602, 0.5)); // k
        packed.extend(pseudo_random(n_qkv as usize, 0x6603, 0.5)); // v
        let g_width = if kda { s_v } else { 1 };
        let mut gates: Vec<f32> = pseudo_random(n_g as usize, 0x6604, 1.0)
            .iter()
            .map(|v| -v.abs() * gate - 0.02 * gate) // log-gate, decaying
            .collect();
        if let Some((spike_head, spike_gate)) = spike {
            // g is [g_width, h, n_tokens, n_seqs].
            for i_seq in 0..n_seqs {
                for t in 0..n_tokens / 2 {
                    let row = (i_seq * n_tokens + t) * h + spike_head;
                    for c in 0..g_width {
                        gates[(row * g_width + c) as usize] = spike_gate;
                    }
                }
            }
        }
        packed.extend(gates);
        packed.extend(
            pseudo_random(n_beta as usize, 0x6605, 0.5)
                .iter()
                .map(|v| beta.unwrap_or(v.abs())), // non-negative mixing coefficient
        );
        packed.extend(pseudo_random(n_state as usize, 0x6606, 0.5)); // s0
        packed.extend(pseudo_random(n_grad as usize, 0x6607, 0.5)); // upstream grad

        let blocks = vec![
            ("grad_q", n_qkv as usize),
            ("grad_k", n_qkv as usize),
            ("grad_v", n_qkv as usize),
            ("grad_g", n_g as usize),
            ("grad_beta", n_beta as usize),
            ("grad_state", n_state as usize),
        ];
        (
            packed,
            [s_v, h, n_tokens, n_seqs],
            [k, if kda { 1 } else { 0 }, 1, 1],
            blocks,
        )
    }
}

/// `chunk` pins the formulation, exactly as `ggml_gated_delta_net_back_chunked`
/// documents it: negative for the sequential scan, positive for the chunkwise
/// form with that chunk length, zero for the backend default.
#[cfg(retro_cuda)]
fn gdn_probe(case: &GdnCase, cuda: bool, chunk: f32) -> Vec<f32> {
    let (packed, ne_src0, ne_src1, blocks) = case.packed();
    let out_len = blocks.iter().map(|(_, n)| n).sum();
    let dummy_src1 = vec![0.0_f32; 1];
    probe_op(
        ProbeOp::GatedDeltaNetBack,
        cuda,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy_src1),
        [chunk, 0.0],
        out_len,
    )
    .expect("gated_delta_net_back probe")
}

/// Compares gradient block by gradient block, scaled by the reference's own
/// magnitude. The two formulations group the same sums differently and cuBLAS
/// picks its own order on top of that, so the contract is relative agreement;
/// reporting per block is what turns a failure into a diagnosis, since a wrong
/// adjoint lands in one gradient and a wrong chunk layout in `grad_state`.
#[cfg(retro_cuda)]
fn gdn_assert_agrees(case: &GdnCase, reference: &[f32], actual: &[f32], tolerance: f32) {
    let (_, _, _, blocks) = case.packed();
    assert_eq!(reference.len(), actual.len());
    let mut offset = 0;
    let mut worst = 0.0_f32;
    let mut worst_block = "";
    for (name, count) in blocks {
        let mut scale = 0.0_f32;
        let mut max_diff = 0.0_f32;
        let mut where_at = 0;
        for index in 0..count {
            let expected = reference[offset + index];
            let got = actual[offset + index];
            assert!(
                got.is_finite(),
                "{case:?}: {name}[{index}] is not finite: {got}"
            );
            scale = scale.max(expected.abs());
            if (expected - got).abs() > max_diff {
                max_diff = (expected - got).abs();
                where_at = index;
            }
        }
        let relative = max_diff / scale.max(1.0e-3);
        assert!(
            relative <= tolerance,
            "{case:?}: {name} differs at {where_at}: reference={}, actual={}, \
             |diff|={max_diff:e}, scale={scale:e}, relative={relative:e} > {tolerance:e}",
            reference[offset + where_at],
            actual[offset + where_at],
        );
        if relative > worst {
            worst = relative;
            worst_block = name;
        }
        offset += count;
    }
    eprintln!("{case:?}: worst relative diff {worst:e} ({worst_block})");
}

/// The CPU sequential scan is the oracle for both CUDA formulations; the CUDA
/// sequential kernel has to stay reachable and correct because it is also the
/// chunkwise path's numerical fallback.
#[cfg(retro_cuda)]
fn gdn_case(case: &GdnCase, tolerance: f32) {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let cpu = gdn_probe(case, false, -1.0);
    gdn_assert_agrees(case, &cpu, &gdn_probe(case, true, 0.0), tolerance);
}

#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_matches_cpu_scalar_gate_k1() {
    let mut case = GdnCase::new(20);
    case.gate = 2.0;
    gdn_case(&case, 1.0e-4);
}

#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_matches_cpu_kda_gate_with_snapshots() {
    let mut case = GdnCase::new(20);
    case.kda = true;
    case.k = 3;
    case.gate = 2.0;
    gdn_case(&case, 1.0e-4);
}

/// The default CUDA path is now the chunkwise one, so the whole-sequence
/// sequential kernel would rot unnoticed -- and both formulations now share the
/// same two per-token steps, so a break in it is a break in the chunkwise
/// path's numerical fallback too. `GGML_CUDA_GDN_BACK_CHUNK=0` selects it in
/// production; a negative chunk parameter is the same switch from a test.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_sequential_kernel_stays_a_tested_path() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let case = GdnCase::new(70);
    let cpu = gdn_probe(&case, false, -1.0);
    gdn_assert_agrees(&case, &cpu, &gdn_probe(&case, true, -1.0), 1.0e-4);
    // And the two CUDA formulations against each other, which is the comparison
    // that isolates the chunking from everything else about the backend.
    let sequential = gdn_probe(&case, true, -1.0);
    gdn_assert_agrees(&case, &sequential, &gdn_probe(&case, true, 64.0), 1.0e-4);
}

/// Token counts around the chunk length: a partial tail chunk is the first thing
/// a chunkwise kernel drops, and a single token is the degenerate layout.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_covers_chunk_boundaries() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    for n_tokens in [1, 2, 63, 64, 65, 127, 129] {
        let case = GdnCase::new(n_tokens);
        let cpu = gdn_probe(&case, false, -1.0);
        gdn_assert_agrees(&case, &cpu, &gdn_probe(&case, true, 64.0), 1.0e-4);
    }
    // A chunk longer than the sequence, and chunks of one token.
    for chunk in [4096.0, 1.0] {
        let case = GdnCase::new(40);
        let cpu = gdn_probe(&case, false, -1.0);
        gdn_assert_agrees(&case, &cpu, &gdn_probe(&case, true, chunk), 1.0e-4);
    }
}

/// One head and one sequence: the grid collapses to a single unit, so every
/// batched GEMM has batch 1 and every head/sequence stride is exercised at its
/// boundary value.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_handles_a_degenerate_grid() {
    let mut case = GdnCase::new(65);
    case.h = 1;
    case.n_seqs = 1;
    gdn_case(&case, 1.0e-4);
}

/// The gate regimes, from mildest to worst: no decay at all, decay the chunkwise
/// normalisation absorbs, and decay past the F32 bound, which sends every
/// (chunk, unit) pair to the per-token fallback. The last two are where a
/// missing guard would not produce a small error but an infinity.
/// `GGML_CUDA_GDN_BACK_DEBUG=1` shows which regime each case actually hit.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_survives_adverse_gates() {
    for gate in [0.0, 1.0, 4.0, 200.0] {
        let mut case = GdnCase::new(96);
        case.gate = gate;
        gdn_case(&case, 1.0e-4);
        let mut kda = case;
        kda.kda = true;
        gdn_case(&kda, 1.0e-4);
    }
}

/// A gate spike confined to one head and to the first half of the sequence: the
/// layout is global to the node, so those tokens shorten every unit's chunks
/// while the rest stay long, and the same node therefore carries both short and
/// full-length chunks. `gated_delta_net_back_cuda_survives_adverse_gates` only
/// ever makes the whole node uniform.
///
/// This is also the shape that rules out a device-side variant of the guard:
/// a per-unit check cannot shorten a chunk, only fall back.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_handles_a_gate_spike_on_one_head() {
    for kda in [false, true] {
        for n_tokens in [96, 129] {
            let mut case = GdnCase::new(n_tokens);
            case.kda = kda;
            case.spike = Some((2, -80.0));
            gdn_case(&case, 1.0e-4);
        }
    }
}

/// `beta = 0` freezes the state, making the `(I+T)` solve the identity; `beta = 1`
/// replaces the state outright, which is where that system is worst conditioned.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_covers_the_extremes_of_beta() {
    for beta in [0.0, 1.0] {
        let mut case = GdnCase::new(96);
        case.beta = Some(beta);
        gdn_case(&case, 1.0e-4);
    }
}

/// The shape the production profile was taken on:
/// `S_v = 128`, 16 value heads, 128 tokens per sequence. This is the only case
/// that runs the kernel at the head dimension production uses, where one gate
/// channel per thread fills half a block.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_matches_cpu_at_the_production_head_dim() {
    let mut case = GdnCase::new(128);
    case.s_v = 128;
    case.h = 16;
    case.n_seqs = 2;
    gdn_case(&case, 1.0e-4);
}

/// O3's BF16-input/F32-accumulator GEMMs are an explicitly different numerical
/// regime. Pin the accepted relative error here instead of weakening the F32
/// oracle cases above: 3e-2 is the mode's contract, while F32 stays at 1e-4.
/// The first sweep covers the 16/32/64/128-unit batches the optimization targets;
/// the second covers every supported chunk size. Pre-Ampere NVIDIA devices keep
/// the F32 path, so the same test remains valid there without pretending they
/// executed BF16 tensor-core instructions.
#[cfg(retro_cuda)]
#[test]
fn gated_delta_net_back_cuda_bf16_gemm_mode_has_bounded_error() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }

    const TOLERANCE: f32 = 3.0e-2;
    for n_seqs in [1, 2, 4, 8] {
        let mut case = GdnCase::new(33);
        case.s_v = 32;
        case.h = 16;
        case.n_seqs = n_seqs;
        let f32 = {
            let _mode = common::EnvGuard::set("GGML_CUDA_GDN_BACK_MMA", "0");
            gdn_probe(&case, true, 64.0)
        };
        let bf16 = {
            let _mode = common::EnvGuard::set("GGML_CUDA_GDN_BACK_MMA", "1");
            gdn_probe(&case, true, 64.0)
        };
        gdn_assert_agrees(&case, &f32, &bf16, TOLERANCE);
    }

    let mut case = GdnCase::new(65);
    case.s_v = 128;
    case.h = 16;
    case.n_seqs = 1;
    for chunk in [16.0, 32.0, 64.0, 128.0] {
        let f32 = {
            let _mode = common::EnvGuard::set("GGML_CUDA_GDN_BACK_MMA", "0");
            gdn_probe(&case, true, chunk)
        };
        let bf16 = {
            let _mode = common::EnvGuard::set("GGML_CUDA_GDN_BACK_MMA", "1");
            gdn_probe(&case, true, chunk)
        };
        gdn_assert_agrees(&case, &f32, &bf16, TOLERANCE);
    }
}

