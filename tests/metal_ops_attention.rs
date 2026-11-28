//! Streaming Flash Attention backward: wide head dims, the KV gradient window,
//! and the F32-KV kernel variant, each against the streaming CPU reference.

mod common;

#[cfg(retro_metal)]
use common::metal_probe::*;
#[cfg(retro_metal)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

// Streaming Flash Attention backward - the kernel that makes an F16 KV cache
// differentiable (`kv_dtype = "f16"`). `window`, when Some((nwin, kv_off)),
// exercises the KV gradient window: dK/dV cover `nwin` cache rows starting at
// `kv_off` (per batch) instead of all `nkv` - the n_kv > n_window case the dense
// tests never reach. Mirrors the Vulkan/CUDA cases in tests/{vulkan,cuda}_backend.rs.
#[cfg(retro_metal)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back(
    case: usize,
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
    compare_flash_attn_back_kv(
        case, hsk, hsv, nq, nkv, nhead, nhead_kv, nbatch, window, false, tolerance,
    );
}

// `kv_f32` stores K/V as F32 rather than F16, selecting the other kernel variant.
// Both matter: `cap_flash_attn_back` is probed with an F32 cache, and clearing
// that gate is the precondition for `kv_dtype = "f16"` engaging at all (see
// retro_backend.cpp).
#[cfg(retro_metal)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back_kv(
    case: usize,
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    window: Option<(usize, usize)>,
    kv_f32: bool,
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
        0,
        0,
    ];
    let src2 = if window.is_some() || kv_f32 {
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
    let metal = probe_op(
        ProbeOp::FlashAttnBack,
        true,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("Metal Flash Attention backward probe");
    assert_close(ProbeOp::FlashAttnBack, case, &cpu, &metal, tolerance);
}

#[cfg(retro_metal)]
#[test]
fn flash_attn_back_metal_matches_streaming_cpu_reference() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    compare_flash_attn_back(0, 32, 32, 5, 8, 4, 2, 1, None, 7.5e-4);
}

#[cfg(retro_metal)]
#[test]
fn flash_attn_back_metal_covers_wide_head_dims() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    // Head dim 256 (Qwen3.5/GDN, Gemma2) selects the deeper kernel variant; 128
    // stays on the shallow one. See ggml_metal_fa_back_bucket_suffix().
    compare_flash_attn_back(1, 128, 128, 4, 10, 8, 2, 1, None, 1.5e-3);
    compare_flash_attn_back(2, 256, 256, 4, 8, 4, 2, 1, None, 2.0e-3);
}

// KV gradient window: dK/dV cover only the rows written at this step, so n_kv
// (what the forward reads) exceeds n_window (what receives a gradient). This is
// the shape production hits at a long context and the dense tests never do,
// including kv_off > 0 which catches a window indexed off by a row.
#[cfg(retro_metal)]
#[test]
fn flash_attn_back_metal_covers_kv_gradient_window() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    // Window strictly inside a larger cache, with and without an offset.
    compare_flash_attn_back(3, 32, 32, 4, 24, 4, 2, 1, Some((4, 0)), 7.5e-4);
    compare_flash_attn_back(4, 32, 32, 4, 24, 4, 2, 1, Some((4, 8)), 7.5e-4);
    // Multi-stream (nbatch > 1) offset window, wide head dim.
    compare_flash_attn_back(5, 256, 256, 5, 40, 4, 2, 2, Some((5, 7)), 2.0e-3);
    // Degenerate case: window == whole cache must match the dense path.
    compare_flash_attn_back(6, 32, 32, 5, 5, 4, 2, 1, Some((5, 0)), 7.5e-4);
}

// F32 K/V selects the other kernel variant, and it is the one the capability
// probe actually builds (retro_backend.cpp probes with GGML_TYPE_F32), so the F16
// path is only reachable once this one is correct. No F16 rounding anywhere in the
// operands, hence a much tighter tolerance than the F16 cases above.
#[cfg(retro_metal)]
#[test]
fn flash_attn_back_metal_covers_f32_kv_cache() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    compare_flash_attn_back_kv(7, 32, 32, 5, 8, 4, 2, 1, None, true, 1.0e-5);
    compare_flash_attn_back_kv(8, 128, 128, 4, 10, 8, 2, 1, None, true, 2.0e-5);
    compare_flash_attn_back_kv(9, 256, 256, 4, 8, 4, 2, 1, None, true, 2.0e-5);
    // Offset gradient window, multi-stream.
    compare_flash_attn_back_kv(10, 128, 128, 4, 24, 4, 2, 2, Some((4, 8)), true, 2.0e-5);
}

