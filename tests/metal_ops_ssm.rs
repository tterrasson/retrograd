//! State-space backward ops - `ssm_conv_back`, `ssm_scan_back`, `conv_rs_gather`
//! and the gated delta net backward over several grid geometries, plus its
//! `#[ignore]`d timing benchmark.

mod common;

#[cfg(retro_metal)]
use common::metal_probe::*;
#[cfg(retro_metal)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_metal)]
#[test]
fn ssm_conv_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // [ncs,d_inner,n_s], [d_conv,d_inner], [d_inner,n_t,n_s]. Cover multiple
    // sequences and both short and Falcon-H1-like 4-tap kernels.
    let cases = [(3_i64, 4_i64, 5_i64, 1_i64), (4, 7, 16, 2)];
    for (i, (d_conv, d_inner, n_t, n_s)) in cases.into_iter().enumerate() {
        let ncs = d_conv - 1 + n_t;
        let ne_sx = [ncs, d_inner, n_s, 1];
        let ne_c = [d_conv, d_inner, 1, 1];
        let ne_dy = [d_inner, n_t, n_s, 1];
        let sx = pseudo_random(
            ne_sx.iter().product::<i64>() as usize,
            0x121 + i as u64,
            1.0,
        );
        let c = pseudo_random(ne_c.iter().product::<i64>() as usize, 0x141 + i as u64, 1.0);
        let dy = pseudo_random(
            ne_dy.iter().product::<i64>() as usize,
            0x161 + i as u64,
            1.0,
        );
        let out_len = sx.len() + c.len();
        let cpu = probe_op(
            ProbeOp::SsmConvBack,
            false,
            ProbeInputs::pair(ne_sx, &sx, ne_c, &c).with_src2(Some((ne_dy, &dy))),
            [0.0, 0.0],
            out_len,
        )
        .expect("cpu ssm_conv_back");
        let gpu = probe_op(
            ProbeOp::SsmConvBack,
            true,
            ProbeInputs::pair(ne_sx, &sx, ne_c, &c).with_src2(Some((ne_dy, &dy))),
            [0.0, 0.0],
            out_len,
        )
        .expect("metal ssm_conv_back");
        assert_close(ProbeOp::SsmConvBack, i, &cpu, &gpu, 2e-4);
    }
}

#[cfg(retro_metal)]
#[test]
fn ssm_scan_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }

    // Mamba-1 uses A=[d_state,n_head]; Mamba-2/Falcon-H1 uses A=[1,n_head].
    // Small dimensions keep this test quick, while grouped heads and permuted
    // state slots exercise every accumulator. The third case crosses the
    // 32-token chunk boundary of the two-pass Metal kernel (checkpoint replay
    // and lambda carry between chunk dispatches).
    let cases = [
        (3_i64, 1_i64, 2_i64, 1_i64, 3_i64, 2_i64, 3_i64),
        (4, 2, 4, 2, 4, 2, 1),
        (4, 2, 4, 2, 40, 2, 1),
    ];
    for (case, (nc, nr, nh, ng, nt, ns, n_a0)) in cases.into_iter().enumerate() {
        let nslot = ns;
        let n_s = (nc * nr * nh * nslot) as usize;
        let n_x = (nr * nh * nt * ns) as usize;
        let n_dt = (nh * nt * ns) as usize;
        let n_a = (n_a0 * nh) as usize;
        let n_bc = (nc * ng * nt * ns) as usize;
        let n_ds = n_x + (nc * nr * nh * ns) as usize;

        let mut packed = Vec::new();
        packed.extend(pseudo_random(n_s, 0x201 + case as u64, 0.3));
        packed.extend(pseudo_random(n_x, 0x221 + case as u64, 0.3));
        packed.extend(pseudo_random(n_dt, 0x241 + case as u64, 1.0));
        let mut a = pseudo_random(n_a, 0x261 + case as u64, 0.5);
        for v in &mut a {
            *v = -v.abs() - 0.05;
        }
        packed.extend(a);
        packed.extend(pseudo_random(n_bc, 0x281 + case as u64, 0.3));
        packed.extend(pseudo_random(n_bc, 0x2a1 + case as u64, 0.3));
        for i in 0..ns {
            packed.push((ns - 1 - i) as f32);
        }
        packed.extend(pseudo_random(n_ds, 0x2c1 + case as u64, 0.3));

        let out_len = n_x + n_dt + n_a + 2 * n_bc + n_s;
        let dims = [nc, nr, nh, nslot];
        let meta = [ng, nt, ns, n_a0];
        let dummy = [0.0_f32];
        let cpu = probe_op(
            ProbeOp::SsmScanBack,
            false,
            ProbeInputs::pair(dims, &packed, meta, &dummy),
            [0.0, 0.0],
            out_len,
        )
        .expect("cpu ssm_scan_back");
        let gpu = probe_op(
            ProbeOp::SsmScanBack,
            true,
            ProbeInputs::pair(dims, &packed, meta, &dummy),
            [0.0, 0.0],
            out_len,
        )
        .expect("metal ssm_scan_back");
        // Atomic accumulation changes summation order relative to CPU.
        assert_close(ProbeOp::SsmScanBack, case, &cpu, &gpu, 5e-4);
    }
}

/// `geometry` is `(state_width, heads, tokens, sequences)`. The Metal grid's x
/// axis is `ceil(state_width / GDN_BACK_COLS)` column blocks, so the geometry
/// decides whether grad_q/grad_k/grad_g/grad_beta accumulate in one threadgroup
/// or across several via device atomics: pass a geometry that yields several
/// blocks to cover the atomic path.
/// Returns the packed `[q|k|v|g|beta|state|grad]` input the probe takes, the two
/// shape vectors that describe it, and the length of the packed gradient it
/// produces. Shared by the comparison cases and the timing benchmark.
#[cfg(retro_metal)]
fn gated_delta_net_back_inputs(
    kda: bool,
    snapshots: i64,
    geometry: (i64, i64, i64, i64),
) -> ([i64; 4], [i64; 4], Vec<f32>, usize) {
    let (state_width, heads, tokens, sequences) = geometry;
    let ne_src0 = [state_width, heads, tokens, sequences];
    let ne_src1 = [snapshots, if kda { 1 } else { 0 }, 1, 1];
    let n_qkv = state_width * heads * tokens * sequences;
    let n_gate = (if kda { state_width } else { 1 }) * heads * tokens * sequences;
    let n_beta = heads * tokens * sequences;
    let n_state = state_width * state_width * heads * sequences;
    let n_grad = n_qkv + snapshots * n_state;

    let mut packed = Vec::new();
    packed.extend(pseudo_random(n_qkv as usize, 0x6601, 0.5)); // q
    packed.extend(pseudo_random(n_qkv as usize, 0x6602, 0.5)); // k
    packed.extend(pseudo_random(n_qkv as usize, 0x6603, 0.5)); // v
    packed.extend(
        pseudo_random(n_gate as usize, 0x6604, 2.0)
            .iter()
            .map(|v| -v.abs() - 0.1),
    );
    packed.extend(
        pseudo_random(n_beta as usize, 0x6605, 0.5)
            .iter()
            .map(|v| v.abs()),
    );
    packed.extend(pseudo_random(n_state as usize, 0x6606, 0.5));
    packed.extend(pseudo_random(n_grad as usize, 0x6607, 0.5));

    let out_len = (3 * n_qkv + n_gate + n_beta + n_state) as usize;
    (ne_src0, ne_src1, packed, out_len)
}

#[cfg(retro_metal)]
fn gated_delta_net_back_case(kda: bool, snapshots: i64, geometry: (i64, i64, i64, i64)) {
    let (ne_src0, ne_src1, packed, out_len) = gated_delta_net_back_inputs(kda, snapshots, geometry);
    let dummy = [0.0_f32];
    let cpu = probe_op(
        ProbeOp::GatedDeltaNetBack,
        false,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy),
        [0.0, 0.0],
        out_len,
    )
    .expect("cpu gated_delta_net_back");
    let metal = probe_op(
        ProbeOp::GatedDeltaNetBack,
        true,
        ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy),
        [0.0, 0.0],
        out_len,
    )
    .expect("metal gated_delta_net_back");
    assert_close(
        ProbeOp::GatedDeltaNetBack,
        snapshots as usize,
        &cpu,
        &metal,
        5.0e-4,
    );
}

#[cfg(retro_metal)]
#[test]
fn gated_delta_net_back_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    gated_delta_net_back_case(false, 1, (32, 4, 20, 2));
    gated_delta_net_back_case(true, 3, (32, 4, 20, 2));
}

/// The head dimension Qwen3.5 and Qwen3-Next train at, and the widest column
/// split the kernel takes: 128 columns over blocks of `GDN_BACK_COLS`, so every
/// cross-column output is accumulated by 32 threadgroups at once.
#[cfg(retro_metal)]
#[test]
fn gated_delta_net_back_metal_matches_cpu_at_the_production_head_dim() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    gated_delta_net_back_case(false, 1, (128, 4, 12, 1));
    gated_delta_net_back_case(true, 2, (128, 4, 12, 1));
}

/// A state width the split does not divide, so the last column block is short.
/// 17 columns become four blocks of `GDN_BACK_COLS` and a tail of one: that
/// tail is the only place where a thread can walk past the end of its slice.
#[cfg(retro_metal)]
#[test]
fn gated_delta_net_back_metal_matches_cpu_on_a_ragged_column_block() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    gated_delta_net_back_case(false, 1, (17, 3, 9, 2));
    gated_delta_net_back_case(true, 3, (17, 3, 9, 2));
}

/// A state too narrow to split, which is the pre-split kernel: one threadgroup
/// owns every column, and the atomics on grad_g/grad_beta have a single
/// contributor. Keeps that path tested now that it is no longer the only one.
#[cfg(retro_metal)]
#[test]
fn gated_delta_net_back_metal_keeps_the_unsplit_path() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    gated_delta_net_back_case(false, 1, (4, 3, 9, 2));
    gated_delta_net_back_case(true, 2, (4, 3, 9, 2));
}

/// Wall-clock smoke benchmark for the backward scan, not a correctness test:
/// `#[ignore]`d so no lane pays for it. Run it with
/// `cargo test --release --test metal_ops_ssm -- --ignored --nocapture gated_delta_net_back_metal_timing`.
///
/// The shapes are the two a Qwen3.5 optimizer step dispatches: one sequence
/// (the model cannot pack) and four (the packed case). They differ only on the
/// grid's second axis. The one-sequence row is what `GDN_BACK_COLS` was sized
/// for: without the column split its grid is 16 threadgroups.
#[cfg(retro_metal)]
#[test]
#[ignore]
fn gated_delta_net_back_metal_timing() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    // (state width, heads, tokens, sequences): Qwen3.5 at ctx 512.
    for geometry in [(128_i64, 16_i64, 512_i64, 1_i64), (128, 16, 512, 4)] {
        let (ne_src0, ne_src1, packed, out_len) = gated_delta_net_back_inputs(false, 1, geometry);
        let dummy = [0.0_f32];
        let run = || {
            probe_op(
                ProbeOp::GatedDeltaNetBack,
                true,
                ProbeInputs::pair(ne_src0, &packed, ne_src1, &dummy),
                [0.0, 0.0],
                out_len,
            )
            .expect("metal gated_delta_net_back")
        };
        // One warm-up run so pipeline compilation is not in the measurement.
        run();

        let runs = 5;
        let start = std::time::Instant::now();
        for _ in 0..runs {
            run();
        }
        let elapsed = start.elapsed();
        let (s_v, h, t, n) = geometry;
        eprintln!(
            "gated_delta_net_back metal [S_v={s_v} H={h} tokens={t} seqs={n}]: \
             {:.1} ms/run over {runs} runs",
            elapsed.as_secs_f64() * 1000.0 / f64::from(runs)
        );
    }
}

#[cfg(retro_metal)]
fn conv_rs_gather_case(kernel_m1: i64, n_seq_tokens: i64, snapshots: i64) {
    let (channels, sequences) = (5_i64, 3_i64);
    let ne0 = kernel_m1 + n_seq_tokens;
    let ne_src0 = [ne0, channels, sequences, 1];
    let src0 = pseudo_random((ne0 * channels * sequences) as usize, 0x5c07, 1.0);
    let ne_src1 = [1_i64, 1, 1, 1];
    let dummy = [0.0_f32];
    let out_len = (kernel_m1 * channels * sequences * snapshots) as usize;
    let params = [kernel_m1 as f32, snapshots as f32];
    let cpu = probe_op(
        ProbeOp::ConvRsGather,
        false,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &dummy),
        params,
        out_len,
    )
    .expect("cpu conv_rs_gather");
    let metal = probe_op(
        ProbeOp::ConvRsGather,
        true,
        ProbeInputs::pair(ne_src0, &src0, ne_src1, &dummy),
        params,
        out_len,
    )
    .expect("metal conv_rs_gather");
    assert_close(ProbeOp::ConvRsGather, snapshots as usize, &cpu, &metal, 0.0);
}

#[cfg(retro_metal)]
#[test]
fn conv_rs_gather_metal_matches_cpu() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    conv_rs_gather_case(3, 8, 1);
    conv_rs_gather_case(3, 8, 5);
    conv_rs_gather_case(3, 2, 6);
}

