//! Flash-attention backward on CUDA against the streaming CPU reference: causal GQA, head dims, KV-gradient window and KV tile boundaries.

mod common;

#[cfg(retro_cuda)]
use common::cuda_probe::*;
#[cfg(retro_cuda)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

// Differentiable Flash Attention backward (J4.1): packed dQ/dK/dV against the
// streaming CPU reference. K/V are rounded to F16 as in production.
#[cfg(retro_cuda)]
fn compare_flash_attn_back(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    causal: bool,
    tolerance: f32,
) {
    compare_flash_attn_back_window(
        hsk, hsv, nq, nkv, nhead, nhead_kv, nbatch, causal, None, tolerance,
    );
}

// `window`, when Some((nwin, kv_off)), exercises the KV gradient window: dK/dV
// cover `nwin` cache rows starting at `kv_off` (per batch), instead of all
// `nkv`. This is the case n_kv > n_window that the dense tests never reach.
#[cfg(retro_cuda)]
#[allow(clippy::too_many_arguments)]
fn compare_flash_attn_back_window(
    hsk: usize,
    hsv: usize,
    nq: usize,
    nkv: usize,
    nhead: usize,
    nhead_kv: usize,
    nbatch: usize,
    causal: bool,
    window: Option<(usize, usize)>,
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
    let layout = [nhead as i64, nhead_kv as i64, nbatch as i64, causal as i64];
    let layout_data = [0.0f32; 4];
    let params = [1.0 / (hsk as f32).sqrt(), 0.0];

    // src2 carries the window: ne_src2[0] = nwin, data = per-batch cache rows.
    // stride == nkv, stream0 == 0 (see the probe), so row r of batch ib maps to
    // index r + nkv*ib.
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
    let src2 = window.map(|(nwin, _)| ([nwin as i64, 0, 0, 0], idx_data.as_slice()));

    let cpu = probe_op(
        ProbeOp::FlashAttnBack,
        false,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("streaming CPU Flash Attention backward reference");
    let cuda = probe_op(
        ProbeOp::FlashAttnBack,
        true,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("CUDA Flash Attention backward probe");
    assert_close(ProbeOp::FlashAttnBack, &cpu, &cuda, tolerance);

    // The retained scalar F32-accumulation path is the comparison/recovery
    // switch for F2 even when the production cache itself is F16.
    let scalar = {
        let _env = common::EnvGuard::set("GGML_CUDA_FA_BACK_MMA", "0");
        probe_op(
            ProbeOp::FlashAttnBack,
            true,
            ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
            params,
            out_len,
        )
        .expect("scalar CUDA Flash Attention backward probe")
    };
    assert_close(ProbeOp::FlashAttnBack, &scalar, &cuda, tolerance);

    // The kernel rounds Q/dO to F16 before MMA, so repeated execution is a
    // tolerance contract rather than a bit-level one. Every dK/dV row still has
    // one owner, which avoids atomic-order drift.
    let repeated = probe_op(
        ProbeOp::FlashAttnBack,
        true,
        ProbeInputs::pair(dims, &packed, layout, &layout_data).with_src2(src2),
        params,
        out_len,
    )
    .expect("repeated CUDA Flash Attention backward probe");
    assert_close(ProbeOp::FlashAttnBack, &cuda, &repeated, tolerance);
}

#[cfg(retro_cuda)]
#[test]
fn flash_attn_back_cuda_matches_streaming_cpu_reference() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // Non-causal, GQA (nhead != nhead_kv), nq != nkv. Head dim 64: the probe
    // builds a real ggml_flash_attn_ext forward dependency, and CUDA's FA forward
    // supports head dims 64/128 (not 32), so we exercise the backward on the head
    // dimensions used in production rather than the Vulkan test's 32.
    compare_flash_attn_back(64, 64, 5, 8, 4, 2, 1, false, 1.0e-3);
}

#[cfg(retro_cuda)]
#[test]
fn flash_attn_back_cuda_covers_causal_gqa_and_head_dims() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // causal, multi-head/batch, head dims 64 and 128, MHA and GQA.
    compare_flash_attn_back(64, 64, 6, 6, 4, 4, 2, true, 1.0e-3);
    compare_flash_attn_back(128, 128, 4, 10, 8, 2, 1, true, 1.5e-3);
    compare_flash_attn_back(64, 64, 8, 8, 6, 3, 1, false, 1.0e-3);
}

#[cfg(retro_cuda)]
#[test]
fn flash_attn_back_cuda_covers_wide_head_dims() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // Head dim 256 (Qwen3.5/GDN, Gemma2) selects the deeper register bucket in
    // flash-attn-back.cu. Before the bucket dispatch the supports check rejected
    // anything above 128, so these models silently trained on the materialized
    // F32 backward graph and `kv_dtype = "f16"` was a no-op for them.
    compare_flash_attn_back(256, 256, 4, 8, 4, 2, 1, true, 2.0e-3);
    compare_flash_attn_back(256, 256, 5, 5, 2, 2, 2, false, 2.0e-3);
}

// Head dim 512: Gemma-4's global-attention layers (1 in 6, `key_length = 512`
// against `key_length_swa = 256`). The FA_BACK_REGS_XWIDE bucket covers them;
// without it a single such layer failed the model-wide capability probe and cost
// Gemma-4 the fused path *and* the F16 KV cache on every layer.
//
// The shapes here are constrained by the *forward* pass this probe builds as a
// dependency, not by the backward kernel: CUDA only offers head dims above 256
// when its `gqa_opt_applies` holds, i.e. n_head/n_head_kv >= 2 and
// n_kv % FATTN_KQ_STRIDE (256) == 0. Gemma-4's global layers are 16 heads over 1
// KV head against a cache padded to 256, so they satisfy it; a test at
// nkv = 8 would abort in the forward instead of exercising this bucket.
#[cfg(retro_cuda)]
#[test]
fn flash_attn_back_cuda_covers_xwide_head_dims() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // Causal GQA, then Gemma-4's own 16:1 head ratio over two streams. Tolerance
    // steps once more from the 256 bucket: twice the head dimension is twice the
    // accumulated warp-shuffle-reduction error per dot product.
    compare_flash_attn_back(512, 512, 4, 256, 4, 2, 1, true, 3.0e-3);
    compare_flash_attn_back(512, 512, 3, 256, 16, 1, 2, false, 3.0e-3);
    // The KV gradient window was never exercised at this head dimension (nothing
    // in the window logic is head-dim-specific, but that is an argument for
    // testing it, not for assuming it).
    compare_flash_attn_back_window(512, 512, 4, 256, 4, 2, 1, false, Some((4, 12)), 3.0e-3);
}

// KV gradient window: dK/dV cover only the rows written at this step, so n_kv
// (what the forward reads) exceeds n_window (what receives a gradient). This is
// the shape production hits at a long context and the dense tests never do --
// including kv_off > 0, which catches a window indexed off by a row.
#[cfg(retro_cuda)]
#[test]
fn flash_attn_back_cuda_covers_kv_gradient_window() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // Non-causal, GQA, window strictly inside a larger cache, offset window.
    compare_flash_attn_back_window(64, 64, 4, 32, 4, 2, 1, false, Some((4, 0)), 1.0e-3);
    compare_flash_attn_back_window(64, 64, 4, 32, 4, 2, 1, false, Some((4, 12)), 1.0e-3);
    // Multi-stream (nbatch > 1) with a per-stream offset window, wide head dim.
    compare_flash_attn_back_window(256, 256, 5, 40, 4, 2, 2, false, Some((5, 7)), 2.0e-3);
    // Degenerate case: window == whole cache must match the dense path exactly.
    compare_flash_attn_back_window(64, 64, 6, 6, 4, 2, 1, true, Some((6, 0)), 1.0e-3);
}

/// Shapes that exercise what the shared-memory K/V tiling changed.
///
/// The backward now runs one block per (query tile, head, batch) with the block's
/// warps cooperating on a K/V tile, instead of one flat warp per query row reading
/// K/V from global. Three things moved and each has a shape that catches it:
///
/// * `nq` below the warps per block, and `nq` not a multiple of them, leave part of
///   the block with no query row. Those warps must still reach every barrier and
///   contribute nothing - the failure mode is a hang or a corrupted tile, not a
///   small numeric drift.
/// * `nkv` not a multiple of the tile depth exercises the partial trailing tile.
/// * A wider head dimension shrinks the tile depth, so the tile loop runs more,
///   shorter iterations. Head dim 512 drops it to the floor of 8 but cannot show a
///   partial tile there (see the case below); 256 gives depth 16, which can.
///
/// Tolerances match the dense tests above on purpose. The tiling preserves the
/// order of the online-softmax recurrence and of the dQ accumulation, so it has no
/// licence to be less accurate; a widened tolerance here would mean the rewrite
/// changed the arithmetic rather than just where the operands are read from.
#[cfg(retro_cuda)]
#[test]
fn flash_attn_back_cuda_covers_kv_tile_boundaries() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    // nq = 1: a single active warp in a block of eight.
    compare_flash_attn_back(64, 64, 1, 40, 4, 2, 1, false, 1.0e-3);
    // nq just over one block, so the second block is almost entirely inactive.
    compare_flash_attn_back(64, 64, 9, 33, 4, 2, 1, true, 1.0e-3);
    // nq well past a block, several full query tiles.
    compare_flash_attn_back(64, 64, 40, 48, 4, 2, 1, true, 1.0e-3);
    // nkv one past a tile boundary at the shallowest depth a partial tile can
    // actually be reached at. Tile depth is 32*1024/((hsk+hsv)*4) capped at 32, so
    // 32 rows at head dim 64/128, 16 at 256 and 8 at 512. The shallowest bucket
    // (512) cannot reach a partial tile at all: the forward this probe builds only
    // offers head dims above 256 when n_kv % FATTN_KQ_STRIDE (256) == 0, and 256 is
    // a multiple of 8, so the trailing tile there is always full -- the nkv = 256
    // cases in `covers_xwide_head_dims` are the whole story at that head dim. Depth
    // 16 is therefore the real boundary case, and head dim 256 takes no gqa_opt
    // detour, so nkv is free: 33 = 2*16 + 1 leaves a one-row trailing tile.
    compare_flash_attn_back(256, 256, 3, 33, 2, 1, 1, false, 2.0e-3);
    // Inactive warps combined with a gradient window, where the atomics into
    // dK/dV must stay confined to the warps that actually own a query row.
    compare_flash_attn_back_window(64, 64, 1, 32, 4, 2, 1, false, Some((4, 12)), 1.0e-3);
    compare_flash_attn_back_window(64, 64, 9, 40, 4, 2, 2, false, Some((5, 7)), 1.0e-3);
}


