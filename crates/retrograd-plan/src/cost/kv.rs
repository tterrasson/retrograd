//! The KV-cache posts: the optimizer context's cache, the generation context's
//! cache, and the recurrent state, which is per-sequence and does not grow with
//! `n_ctx`.

use retrograd_core::{KvDtype, ModelInfo, TrainConfig};

use super::{product, total};

/// Bytes per element of a KV cache entry.
pub(crate) fn kv_element_bytes(dtype: KvDtype) -> u64 {
    match dtype {
        KvDtype::F32 => 4,
        KvDtype::F16 => 2,
    }
}

/// `(bytes, elements)` of one storage block of the dedicated generation
/// context's KV cache, resolved the way `retro_backend` builds it: its own type
/// when the fast sampling context is on, the optimizer's requested one
/// otherwise.
pub fn generation_kv_block(training: &TrainConfig) -> (u64, u64) {
    if training.fast_generation_context {
        training.generation_kv_dtype.block()
    } else {
        (kv_element_bytes(training.kv_dtype), 1)
    }
}

/// [`ModelInfo::kv_cache_bytes`] for a cache stored in blocks of
/// `(bytes, elements)`. The division comes last so a Q8_0 block's 34/32 is not
/// truncated to one byte; it can only shrink a saturated figure to
/// `u64::MAX / 32`, which no device budget approaches either.
pub fn blocked_kv_cache_bytes(
    model: &ModelInfo,
    tokens: u64,
    (bytes, elements): (u64, u64),
) -> u64 {
    model.kv_cache_bytes(tokens, bytes) / elements.max(1)
}

/// Recurrent / SSM state, which is per-sequence and does *not* grow with
/// `n_ctx`. Zero for a plain transformer.
pub(crate) fn recurrent_state_bytes(model: &ModelInfo, sequences: u64) -> u64 {
    product([
        total([model.n_embd_r as u64, model.n_embd_s as u64]),
        model.n_layer as u64,
        sequences,
        4,
    ])
}
