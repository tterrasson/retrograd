//! Flash-attention backward on Vulkan against the CPU reference: LSE regimes, attention sinks, head-dim and KV-gradient-window coverage, plus the fused-LSE timing path.

mod common;

#[cfg(retro_vulkan)]
use common::vulkan_probe::*;
#[cfg(retro_vulkan)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_vulkan)]
fn compare_flash_attn_back(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    tolerance: f32,
) {
    compare_flash_attn_back_window(hsk, hsv, nq, nkv, nhead, nhead_kv, nbatch, None, tolerance);
}

// `kv_f32` stores K/V as F32 rather than F16, selecting the other shader variant.
// Both matter: `cap_flash_attn_back` is probed with an F32 cache, and clearing
// that gate is the precondition for `kv_dtype = "f16"` engaging at all (see
// retro_backend.cpp).
#[cfg(retro_vulkan)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back_kv_f32(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    window: Option<(usize, usize)>,
    tolerance: f32,
) {
    compare_flash_attn_back_impl(
        hsk, hsv, nq, nkv, nhead, nhead_kv, nbatch, window, true, false, tolerance,
    );
}

// `window`, when Some((nwin, kv_off)), exercises the KV gradient window: dK/dV
// cover `nwin` cache rows starting at `kv_off` (per batch), instead of all
// `nkv` -- the n_kv > n_window case the dense tests never reach.
#[cfg(retro_vulkan)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back_window(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    window: Option<(usize, usize)>,
    tolerance: f32,
) {
    compare_flash_attn_back_impl(
        hsk, hsv, nq, nkv, nhead, nhead_kv, nbatch, window, false, false, tolerance,
    );
}

// Attention sinks: one extra logit per head in the softmax denominator, with no
// V row of its own. Vulkan is the only backend that accepts them in
// FLASH_ATTN_BACK (CUDA and Metal refuse, commented) -- so per the project rule
// that a `supports_op` only advertises what a probe exercises, this is the probe
// that entitles Vulkan to keep saying yes.
#[cfg(retro_vulkan)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back_sinks(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    kv_f32: bool,
    tolerance: f32,
) {
    compare_flash_attn_back_impl(
        hsk, hsv, nq, nkv, nhead, nhead_kv, nbatch, None, kv_f32, true, tolerance,
    );
}

#[cfg(retro_vulkan)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back_impl(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    window: Option<(usize, usize)>,
    kv_f32: bool,
    sinks: bool,
    tolerance: f32,
) {
    let n_q = hsk * nq * nhead * nbatch;
    let n_k = hsk * nkv * nhead_kv * nbatch;
    let n_v = hsv * nkv * nhead_kv * nbatch;
    let n_do = hsv * nhead * nq * nbatch;

    let mut packed = Vec::with_capacity(n_q + n_k + n_v + n_do);
    packed.extend(pseudo_random(n_q, 0xf1a5_0001, 0.4));
    packed.extend(pseudo_random(n_k, 0xf1a5_0002, 0.4));
    packed.extend(pseudo_random(n_v, 0xf1a5_0003, 0.4));
    packed.extend(pseudo_random(n_do, 0xf1a5_0004, 0.7));
    if sinks {
        // One sink logit per head, appended after dO (see the probe). Spread
        // around the score scale so the sink genuinely takes softmax mass: a sink
        // far below every score would leave the probabilities untouched and the
        // test would pass whether or not the shader reads it at all.
        packed.extend(pseudo_random(nhead, 0xf1a5_0005, 1.5));
    }

    let dims = [hsk as i64, hsv as i64, nq as i64, nkv as i64];
    let layout = [nhead as i64, nhead_kv as i64, nbatch as i64, 1];
    let layout_data = [0.0f32; 4];
    let params = [1.0 / (hsk as f32).sqrt(), 0.0];

    // src2 carries the window: ne_src2[0] = nwin, data = per-batch cache rows
    // (row r of batch ib maps to index r + nkv*ib; see the probe). ne_src2[1] is
    // the F32-KV flag, so a src2 of [0, 1, 0, 0] with no data means "no window,
    // F32 K/V".
    let (nwin, idx_data) = match window {
        Some((nwin, kv_off)) => {
            let mut idxs = Vec::with_capacity(nwin * nbatch);
            for ib in 0..nbatch {
                for j in 0..nwin {
                    idxs.push((kv_off + j + nkv * ib) as f32);
                }
            }
            (nwin, idxs)
        }
        None => (nkv, Vec::new()),
    };
    let out_len = n_q + hsk * nwin * nhead_kv * nbatch + hsv * nwin * nhead_kv * nbatch;
    let ne_src2 = [
        if window.is_some() { nwin as i64 } else { 0 },
        kv_f32 as i64,
        sinks as i64,
        0,
    ];
    let src2 = if window.is_some() || kv_f32 || sinks {
        Some((ne_src2, idx_data.as_slice()))
    } else {
        None
    };

    let cpu = probe_op(
        ProbeOp::FlashAttnBack,
        false,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("streaming CPU Flash Attention backward reference");
    let vulkan = probe_op(
        ProbeOp::FlashAttnBack,
        true,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("Vulkan Flash Attention backward probe");
    assert_close(ProbeOp::FlashAttnBack, &cpu, &vulkan, tolerance);

    let scalar = {
        let _env = common::EnvGuard::set("GGML_VK_FA_BACK_MMA", "0");
        probe_op(
            ProbeOp::FlashAttnBack,
            true,
            ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
            params,
            out_len,
        )
        .expect("scalar Vulkan Flash Attention backward probe")
    };
    assert_close(ProbeOp::FlashAttnBack, &scalar, &vulkan, tolerance);

    // The kernel rounds Q/dO to F16 before cooperative-matrix products, so
    // repeated execution is validated by the same numerical tolerance as the
    // CPU oracle. Each gradient KV tile still has one workgroup.
    let repeated = probe_op(
        ProbeOp::FlashAttnBack,
        true,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("repeated Vulkan Flash Attention backward probe");
    assert_close(ProbeOp::FlashAttnBack, &vulkan, &repeated, tolerance);
}

/// The folded log-sum-exp is the same algebra in a different summation order,
/// so the two regimes are held to a tolerance against each other and not to a
/// bit-for-bit equality. `GGML_VK_FA_BACK_FUSED_LSE=1` selects the single sweep
/// on the same build -- which is also what makes a before/after timing possible
/// in one session. The default stays the two-sweep form until a measurement
/// clears the other one.
#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_lse_regimes_agree() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    for (window, sinks) in [(None, false), (Some((4, 2)), false), (None, true)] {
        let two_pass = fa_back_vulkan_probe(FaBackTimingShape::small(), window, sinks);
        let fused = {
            let _env = common::EnvGuard::set("GGML_VK_FA_BACK_FUSED_LSE", "1");
            fa_back_vulkan_probe(FaBackTimingShape::small(), window, sinks)
        };
        assert_close(ProbeOp::FlashAttnBack, &two_pass, &fused, 7.5e-4);
    }
}

/// The shape a timing run uses, and the one the parity case above reuses so the
/// two cannot drift apart.
#[cfg(retro_vulkan)]
#[derive(Clone, Copy)]
struct FaBackTimingShape {
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
}

#[cfg(retro_vulkan)]
impl FaBackTimingShape {
    fn small() -> Self {
        Self {
            hsk: 32,
            hsv: 32,
            nq: 5,
            nkv: 8,
            nhead: 4,
            nhead_kv: 2,
            nbatch: 1,
        }
    }
}

#[cfg(retro_vulkan)]
fn fa_back_vulkan_probe(
    shape: FaBackTimingShape,
    window: Option<(usize, usize)>,
    sinks: bool,
) -> Vec<f32> {
    fa_back_probe(shape, window, sinks, true)
}

#[cfg(retro_vulkan)]
fn fa_back_probe(
    shape: FaBackTimingShape,
    window: Option<(usize, usize)>,
    sinks: bool,
    use_gpu: bool,
) -> Vec<f32> {
    let FaBackTimingShape {
        hsk,
        hsv,
        nq,
        nkv,
        nhead,
        nhead_kv,
        nbatch,
    } = shape;
    let n_q = hsk * nq * nhead * nbatch;
    let n_k = hsk * nkv * nhead_kv * nbatch;
    let n_v = hsv * nkv * nhead_kv * nbatch;
    let n_do = hsv * nhead * nq * nbatch;
    let mut packed = Vec::with_capacity(n_q + n_k + n_v + n_do);
    packed.extend(pseudo_random(n_q, 0xf1a5_0001, 0.4));
    packed.extend(pseudo_random(n_k, 0xf1a5_0002, 0.4));
    packed.extend(pseudo_random(n_v, 0xf1a5_0003, 0.4));
    packed.extend(pseudo_random(n_do, 0xf1a5_0004, 0.7));
    if sinks {
        packed.extend(pseudo_random(nhead, 0xf1a5_0005, 1.5));
    }
    let (nwin, idx_data) = match window {
        Some((nwin, kv_off)) => {
            let mut idxs = Vec::with_capacity(nwin * nbatch);
            for ib in 0..nbatch {
                for j in 0..nwin {
                    idxs.push((kv_off + j + nkv * ib) as f32);
                }
            }
            (nwin, idxs)
        }
        None => (nkv, Vec::new()),
    };
    let ne_src2 = [
        if window.is_some() { nwin as i64 } else { 0 },
        0,
        sinks as i64,
        0,
    ];
    let src2 = (window.is_some() || sinks).then_some((ne_src2, idx_data.as_slice()));
    let out_len = n_q + hsk * nwin * nhead_kv * nbatch + hsv * nwin * nhead_kv * nbatch;
    probe_op(
        ProbeOp::FlashAttnBack,
        use_gpu,
        ProbeInputs::pair(
            [hsk as i64, hsv as i64, nq as i64, nkv as i64],
            &packed,
            [nhead as i64, nhead_kv as i64, nbatch as i64, 1],
            &[0.0f32; 4],
        )
        .with_src2(src2),
        [1.0 / (hsk as f32).sqrt(), 0.0],
        out_len,
    )
    .expect("Vulkan Flash Attention backward probe")
}

/// The before/after of a schedule change has to be taken in one
/// session, on one machine, without a rebuild. Gated by `RETRO_FA_TIME=1` the way
/// the RIR loop is gated by `RIR_TIME`, because it is a measurement and not an
/// assertion: it prints, it does not decide.
///
/// What it does *not* separate is the dQ dispatch from the dK/dV one -- the probe
/// always asks for all three gradients. The two dispatches are named
/// (`flash_attn_back_{q,kv}_*`), so a GPU profiler splits them without new code;
/// splitting them here would mean extending the probe ABI with a gradient mask.
#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_lse_regime_timing() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    if std::env::var("RETRO_FA_TIME").is_err() {
        eprintln!("skipping: set RETRO_FA_TIME=1 to time the two log-sum-exp regimes");
        return;
    }
    let shapes = [
        FaBackTimingShape {
            hsk: 128,
            hsv: 128,
            nq: 256,
            nkv: 256,
            nhead: 8,
            nhead_kv: 2,
            nbatch: 1,
        },
        FaBackTimingShape {
            hsk: 128,
            hsv: 128,
            nq: 128,
            nkv: 1024,
            nhead: 8,
            nhead_kv: 2,
            nbatch: 1,
        },
        FaBackTimingShape {
            hsk: 64,
            hsv: 64,
            nq: 512,
            nkv: 512,
            nhead: 8,
            nhead_kv: 8,
            nbatch: 1,
        },
    ];
    let median = |mut samples: Vec<f64>| {
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    };
    for shape in shapes {
        // The floor this harness cannot see under: `probe_op` computes its own
        // analytic CPU reference on every call, GPU or not, so a run's wall clock
        // is that reference plus the graph plus the two dispatches. Printed rather
        // than hidden -- a regime delta far below it is not a measurement.
        let oracle = median(
            (0..3)
                .map(|_| {
                    let start = std::time::Instant::now();
                    let _ = fa_back_probe(shape, None, false, false);
                    start.elapsed().as_secs_f64() * 1.0e3
                })
                .collect(),
        );
        let mut medians = Vec::new();
        for fused in [false, true] {
            let _env = fused.then(|| common::EnvGuard::set("GGML_VK_FA_BACK_FUSED_LSE", "1"));
            let mut samples = Vec::new();
            for run in 0..6 {
                let start = std::time::Instant::now();
                let _ = fa_back_vulkan_probe(shape, None, false);
                if run > 0 {
                    samples.push(start.elapsed().as_secs_f64() * 1.0e3);
                }
            }
            medians.push(median(samples));
        }
        eprintln!(
            "fa_back timing hsk={} nq={} nkv={} nhead={}/{}: oracle={:.2} ms two-pass={:.2} ms fused={:.2} ms ({:+.1} % of the run)",
            shape.hsk,
            shape.nq,
            shape.nkv,
            shape.nhead,
            shape.nhead_kv,
            oracle,
            medians[0],
            medians[1],
            (medians[1] - medians[0]) / medians[0] * 100.0,
        );
    }
}

#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_matches_streaming_cpu_reference() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    compare_flash_attn_back(32, 32, 5, 8, 4, 2, 1, 7.5e-4);
}

// The probe that entitles the Vulkan `supports_op` to accept attention sinks.
// `flash_attn_back_q.comp` folds the sink into the
// row's `lse` and `flash_attn_back_kv.comp` re-reads that `lse`, so a sink read
// on only one of the two sides shows up as a dQ/dK mismatch rather than a
// uniformly scaled gradient. Both KV element types run: the sink lives in the F32
// score domain, but the two variants reduce differently.
#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_matches_cpu_with_attention_sinks() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    compare_flash_attn_back_sinks(32, 32, 5, 8, 4, 2, 1, false, 7.5e-4);
    compare_flash_attn_back_sinks(32, 32, 5, 8, 4, 2, 1, true, 5.0e-5);
    // Grouped heads over two batches: the sink is indexed by head, not by KV head,
    // so a shader reading it at the KV-head index diverges here and not above.
    compare_flash_attn_back_sinks(64, 64, 3, 6, 8, 2, 2, false, 1.5e-3);
}

#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_covers_wide_head_dims() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // Head dim 256 (Qwen3.5/GDN, Gemma2) selects the deeper shader variant; 128
    // stays on the shallow one. See the bucket table in ggml-vulkan.cpp.
    compare_flash_attn_back(128, 128, 4, 10, 8, 2, 1, 1.5e-3);
    compare_flash_attn_back(256, 256, 4, 8, 4, 2, 1, 2.0e-3);
}

// Head dim 512: Gemma-4's global-attention layers (`key_length = 512` against
// `key_length_swa = 256`), the FA_BACK_BUCKET_512 shader variant. Without it a
// single such layer failed the model-wide capability probe and cost the whole
// model the fused path and the F16 KV cache. Unlike CUDA, the Vulkan forward has
// no alignment precondition at this head dimension, so the shapes stay small.
#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_covers_xwide_head_dims() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // Dense, then Gemma-4's own 16:1 head ratio, then the F32 cache variant and
    // an offset gradient window at this head dimension. Tolerance steps once more
    // from the 256 bucket: twice the head dimension is twice the accumulated
    // subgroup-reduction error per dot product.
    compare_flash_attn_back(512, 512, 4, 8, 4, 2, 1, 3.0e-3);
    compare_flash_attn_back(512, 512, 3, 6, 16, 1, 2, 3.0e-3);
    compare_flash_attn_back_kv_f32(512, 512, 4, 8, 4, 2, 1, None, 5.0e-5);
    compare_flash_attn_back_window(512, 512, 4, 24, 4, 2, 1, Some((4, 8)), 3.0e-3);
}

// KV gradient window: dK/dV cover only the rows written at this step, so n_kv
// (what the forward reads) exceeds n_window (what receives a gradient). This is
// the shape production hits at a long context and the dense tests never do,
// including kv_off > 0 which catches a window indexed off by a row.
#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_covers_kv_gradient_window() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    // Window strictly inside a larger cache, with and without an offset.
    compare_flash_attn_back_window(32, 32, 4, 24, 4, 2, 1, Some((4, 0)), 7.5e-4);
    compare_flash_attn_back_window(32, 32, 4, 24, 4, 2, 1, Some((4, 8)), 7.5e-4);
    // Multi-stream (nbatch > 1) offset window, wide head dim.
    compare_flash_attn_back_window(256, 256, 5, 40, 4, 2, 2, Some((5, 7)), 2.0e-3);
    // Degenerate case: window == whole cache must match the dense path.
    compare_flash_attn_back_window(32, 32, 5, 5, 4, 2, 1, Some((5, 0)), 7.5e-4);
}

// F32 K/V selects the other shader variant, and it is the one the capability probe
// actually builds (retro_backend.cpp probes with GGML_TYPE_F32), so the F16 path is
// only reachable once this one is correct. No F16 rounding in the operands, so the
// tolerance is ~15x tighter than the F16 cases above -- but not arbitrarily so:
// measured diffs here are 5e-6..2.1e-5, i.e. the driver's own accumulation order is
// the floor, not the cache dtype. (Metal, same cases, lands at ~2e-7.)
#[cfg(retro_vulkan)]
#[test]
fn flash_attn_back_vulkan_covers_f32_kv_cache() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    compare_flash_attn_back_kv_f32(32, 32, 5, 8, 4, 2, 1, None, 5.0e-5);
    compare_flash_attn_back_kv_f32(128, 128, 4, 10, 8, 2, 1, None, 5.0e-5);
    compare_flash_attn_back_kv_f32(256, 256, 4, 8, 4, 2, 1, None, 5.0e-5);
    // Offset gradient window, multi-stream.
    compare_flash_attn_back_kv_f32(128, 128, 4, 24, 4, 2, 2, Some((4, 8)), 5.0e-5);
}

