//! SSM backward on Vulkan against the CPU reference: conv, conv-rs gather, scan, and the gated delta net across gate and chunk geometries.

mod common;

#[cfg(retro_vulkan)]
use common::vulkan_probe::*;
#[cfg(retro_vulkan)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_vulkan)]
#[test]
fn ssm_conv_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let d_conv = 4_i64;
    let n_t = 6_i64;
    let ncs = d_conv - 1 + n_t; // 9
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
    let vulkan = probe_op(
        ProbeOp::SsmConvBack,
        true,
        ProbeInputs::pair(ne_sx, &sx, ne_c, &c).with_src2(Some((ne_dy, &dy))),
        [0.0, 0.0],
        out_len,
    )
    .expect("Vulkan ssm_conv_back probe");
    assert_close(ProbeOp::SsmConvBack, &cpu, &vulkan, 1.0e-5);
}

#[cfg(retro_vulkan)]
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
    let vulkan = probe_op(
        ProbeOp::ConvRsGather,
        true,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &src1),
        params,
        out_len,
    )
    .expect("Vulkan conv_rs_gather probe");
    // A pure gather: the two backends must agree bit for bit.
    assert_close(ProbeOp::ConvRsGather, &cpu, &vulkan, 0.0);
}

#[cfg(retro_vulkan)]
#[test]
fn conv_rs_gather_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // K == 1 is the single-snapshot case; K > 1 walks the overlapping windows.
    conv_rs_gather_case(3, 8, 1);
    conv_rs_gather_case(3, 8, 5);
    // n_seq_tokens < K exercises the clamp that collapses the trailing slots
    // onto slot 0's window.
    conv_rs_gather_case(3, 2, 6);
}

#[cfg(retro_vulkan)]
#[test]
fn ssm_scan_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // dims: nc=d_state, nr=head_dim, nh=n_head, nslot; ng=n_group, nt, ns, nA0
    let (nc, nr, nh, nslot) = (16_i64, 8_i64, 4_i64, 2_i64);
    // Forty tokens cross the 32-token chunk boundary of the two-pass kernel.
    let (ng, nt, ns, n_a0) = (2_i64, 40_i64, 2_i64, 1_i64);
    let ne_src0 = [nc, nr, nh, nslot];
    let ne_src1 = [ng, nt, ns, n_a0];

    let n_s = nc * nr * nh * nslot;
    let n_x = nr * nh * nt * ns;
    let n_dt = nh * nt * ns;
    let n_a = n_a0 * nh;
    let n_b = nc * ng * nt * ns;
    let n_c = nc * ng * nt * ns;
    let n_ds = nr * nh * nt * ns + nc * nr * nh * ns;

    // packed src0: [ s | x | dt | A | B | C | ids | ds ]
    let mut packed = Vec::new();
    packed.extend(pseudo_random(n_s as usize, 0x5501, 0.5));
    packed.extend(pseudo_random(n_x as usize, 0x5502, 0.5));
    packed.extend(pseudo_random(n_dt as usize, 0x5503, 0.5));
    // keep A negative for a stable decay exp(softplus(dt)*A)
    packed.extend(
        pseudo_random(n_a as usize, 0x5504, 0.5)
            .iter()
            .map(|v| -v.abs()),
    );
    packed.extend(pseudo_random(n_b as usize, 0x5505, 0.5));
    packed.extend(pseudo_random(n_c as usize, 0x5506, 0.5));
    packed.extend((0..ns).map(|i| i as f32)); // ids: one slot per sequence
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
    let vulkan = probe_op(
        ProbeOp::SsmScanBack,
        true,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy_src1),
        [0.0, 0.0],
        out_len,
    )
    .expect("Vulkan ssm_scan_back probe");
    assert_close(ProbeOp::SsmScanBack, &cpu, &vulkan, 5.0e-3);
}

#[cfg(retro_vulkan)]
#[derive(Clone, Copy, Debug)]
struct GdnCase {
    kda: bool,
    k: i64,
    s_v: i64,
    h: i64,
    n_tokens: i64,
    n_seqs: i64,
    gate: f32,
    beta: Option<f32>,
}

// The production-shape case reserves a sizeable Vulkan scratch buffer. Running
// all GDN cases concurrently creates and destroys several backend devices at
// once and can exhaust/tear down the driver's test contexts. Other Vulkan tests
// already serialize model-owning cases; keep this op family serialized too.
#[cfg(retro_vulkan)]
static GDN_VULKAN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(retro_vulkan)]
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
            beta: None,
        }
    }

    fn packed(&self) -> (Vec<f32>, [i64; 4], [i64; 4], Vec<(&'static str, usize)>) {
        let n_qkv = self.s_v * self.h * self.n_tokens * self.n_seqs;
        let n_g = (if self.kda { self.s_v } else { 1 }) * self.h * self.n_tokens * self.n_seqs;
        let n_beta = self.h * self.n_tokens * self.n_seqs;
        let n_state = self.s_v * self.s_v * self.h * self.n_seqs;
        let n_grad = n_qkv + self.k * n_state;
        let mut packed = Vec::new();
        packed.extend(pseudo_random(n_qkv as usize, 0x6601, 0.5));
        packed.extend(pseudo_random(n_qkv as usize, 0x6602, 0.5));
        packed.extend(pseudo_random(n_qkv as usize, 0x6603, 0.5));
        packed.extend(
            pseudo_random(n_g as usize, 0x6604, 1.0)
                .iter()
                .map(|v| -v.abs() * self.gate - 0.02 * self.gate),
        );
        packed.extend(
            pseudo_random(n_beta as usize, 0x6605, 0.5)
                .iter()
                .map(|v| self.beta.unwrap_or(v.abs())),
        );
        packed.extend(pseudo_random(n_state as usize, 0x6606, 0.5));
        packed.extend(pseudo_random(n_grad as usize, 0x6607, 0.5));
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
            [self.s_v, self.h, self.n_tokens, self.n_seqs],
            [self.k, if self.kda { 1 } else { 0 }, 1, 1],
            blocks,
        )
    }
}

#[cfg(retro_vulkan)]
fn gdn_probe(case: &GdnCase, vulkan: bool, chunk: f32) -> Vec<f32> {
    let (packed, ne_src0, ne_src1, blocks) = case.packed();
    let dummy = [0.0_f32];
    probe_op(
        ProbeOp::GatedDeltaNetBack,
        vulkan,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy),
        [chunk, 0.0],
        blocks.iter().map(|(_, n)| n).sum(),
    )
    .expect("gated_delta_net_back probe")
}

#[cfg(retro_vulkan)]
fn gdn_assert_agrees(case: &GdnCase, reference: &[f32], actual: &[f32], tolerance: f32) {
    let (_, _, _, blocks) = case.packed();
    assert_eq!(reference.len(), actual.len());
    let mut offset = 0;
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
            "{case:?}: {name}[{where_at}] differs: reference={}, actual={}, relative={relative:e} > {tolerance:e}",
            reference[offset + where_at],
            actual[offset + where_at],
        );
        offset += count;
    }
}

#[cfg(retro_vulkan)]
fn gated_delta_net_back_case(case: &GdnCase, tolerance: f32) {
    let _guard = GDN_VULKAN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let cpu = gdn_probe(case, false, -1.0);
    gdn_assert_agrees(case, &cpu, &gdn_probe(case, true, 0.0), tolerance);
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_matches_cpu_scalar_gate_k1() {
    let mut case = GdnCase::new(20);
    case.gate = 2.0;
    gated_delta_net_back_case(&case, 1.0e-4);
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_matches_cpu_kda_gate_with_snapshots() {
    let mut case = GdnCase::new(20);
    case.kda = true;
    case.k = 3;
    case.gate = 2.0;
    gated_delta_net_back_case(&case, 1.0e-4);
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_keeps_the_sequential_path() {
    let _guard = GDN_VULKAN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !vulkan_available() {
        return;
    }
    let case = GdnCase::new(70);
    let cpu = gdn_probe(&case, false, -1.0);
    let sequential = gdn_probe(&case, true, -1.0);
    gdn_assert_agrees(&case, &cpu, &sequential, 1.0e-4);
    gdn_assert_agrees(&case, &sequential, &gdn_probe(&case, true, 64.0), 1.0e-4);
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_covers_chunk_boundaries() {
    let _guard = GDN_VULKAN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !vulkan_available() {
        return;
    }
    for n_tokens in [1, 2, 63, 64, 65, 129] {
        let case = GdnCase::new(n_tokens);
        let cpu = gdn_probe(&case, false, -1.0);
        gdn_assert_agrees(&case, &cpu, &gdn_probe(&case, true, 64.0), 1.0e-4);
    }
    let case = GdnCase::new(40);
    let cpu = gdn_probe(&case, false, -1.0);
    for chunk in [1.0, 4096.0] {
        gdn_assert_agrees(&case, &cpu, &gdn_probe(&case, true, chunk), 1.0e-4);
    }
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_survives_adverse_gates() {
    for gate in [0.0, 1.0, 4.0, 200.0] {
        let mut case = GdnCase::new(96);
        case.gate = gate;
        gated_delta_net_back_case(&case, 1.0e-4);
        case.kda = true;
        gated_delta_net_back_case(&case, 1.0e-4);
    }
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_covers_beta_and_degenerate_grid() {
    for beta in [0.0, 1.0] {
        let mut case = GdnCase::new(65);
        case.h = 1;
        case.n_seqs = 1;
        case.beta = Some(beta);
        gated_delta_net_back_case(&case, 1.0e-4);
    }
}

#[cfg(retro_vulkan)]
#[test]
fn gated_delta_net_back_vulkan_matches_cpu_at_production_head_dim() {
    let mut case = GdnCase::new(128);
    case.s_v = 128;
    case.h = 16;
    case.n_seqs = 2;
    gated_delta_net_back_case(&case, 1.0e-4);
}

