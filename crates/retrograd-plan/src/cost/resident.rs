//! The models held beside the run for its whole lifetime: a distillation
//! teacher, a fixed-reference anchor, and the local snapshot judge - a separate
//! engine, or a per-row adapter of the run's own generation context.

use retrograd_core::{LoraConfig, ModelInfo, TrainConfig};

use super::generation::has_generation_context;
use super::kv::{
    blocked_kv_cache_bytes, generation_kv_block, kv_element_bytes, recurrent_state_bytes,
};
use super::trainable::{lora_element_bytes, trainable_parameters};
use super::{product, total};

/// What a forward-only second model costs on the device for a whole run:
/// its weights, plus the KV cache the context it runs in reserves.
///
/// Weights plus KV and nothing else, because a `Trainer` with no adapter has
/// no backward graph, no gradients and no AdamW moments (see `distill::Teacher`
/// and `tests/distill_runtime.rs`). The compute term is
/// left out because a forward pass through a scoring batch peaks below the
/// optimizer graph this budget is already sized for.
///
/// The model inherits `n_ctx`, `n_seq_max` and `kv_dtype` from the training
/// configuration and nothing else.
pub fn co_resident_model_bytes(model: &ModelInfo, training: &TrainConfig) -> u64 {
    co_resident_model_bytes_at(model, training, training.n_ctx)
}

/// Device bytes a snapshot judge held by a separate engine adds beside the
/// run (see [`snapshot_on_generation_context`] for when it is one): one more
/// copy of the base weights with its training and generation KV, plus the
/// frozen adapter it loads on top. Forward-only like a reference anchor, so
/// no backward graph and no optimizer state - but the adapter is *added*
/// to the base copy, not selected out of it.
pub fn local_judge_snapshot_bytes(
    model: &ModelInfo,
    training: &TrainConfig,
    lora: Option<&LoraConfig>,
) -> u64 {
    let base = co_resident_model_bytes(model, training);
    let concurrency = u64::from(training.effective_generation_concurrency().max(1));
    let generation_kv = if has_generation_context(training, concurrency) {
        total([
            blocked_kv_cache_bytes(
                model,
                product([u64::from(training.n_ctx), concurrency]),
                generation_kv_block(training),
            ),
            recurrent_state_bytes(model, concurrency),
        ])
    } else {
        0
    };
    let adapter = lora.map_or(0, |lora| {
        product([
            trainable_parameters(model, Some(lora)),
            lora_element_bytes(lora.dtype),
        ])
    });
    total([base, generation_kv, adapter])
}

/// Device bytes a snapshot judge holds when it is a per-row adapter of the
/// run's own generation context: the frozen copy of the adapter in its
/// training dtype, plus two F32 slots in the stack (the frozen adapter and
/// the null adapter). The small scale tensors and allocation alignment are
/// covered by the planner's headroom. No second copy of the base weights and no KV of its own: the
/// judge shares the run's generation pool. The previous snapshot is unloaded
/// before the next is copied, so a refresh has no peak beyond this.
pub fn local_judge_snapshot_adapter_bytes(model: &ModelInfo, lora: Option<&LoraConfig>) -> u64 {
    lora.map_or(0, |lora| {
        product([
            trainable_parameters(model, Some(lora)),
            lora_element_bytes(lora.dtype) + 8,
        ])
    })
}

/// Whether a snapshot judge is a per-row adapter of the run's generation
/// context rather than a separate engine: the context must exist, and the
/// strategy must only generate (`pointwise_logprob` scores on the training
/// context, which per-row adapters never reach). Mirrors the training loop's
/// own rule.
pub fn snapshot_on_generation_context(training: &TrainConfig, pointwise: bool) -> bool {
    let concurrency = u64::from(training.effective_generation_concurrency().max(1));
    !pointwise && has_generation_context(training, concurrency)
}

/// Like [`co_resident_model_bytes`] but at a context width other than the
/// training one. Only the KV term moves with it; the weights do not.
pub fn co_resident_model_bytes_at(model: &ModelInfo, training: &TrainConfig, n_ctx: u32) -> u64 {
    let weights = if model.model_size_bytes > 0 {
        model.model_size_bytes
    } else {
        model.file_size_bytes
    };
    total([
        weights,
        model.kv_cache_bytes(n_ctx as u64, kv_element_bytes(training.kv_dtype)),
        recurrent_state_bytes(model, training.n_seq_max.max(1) as u64),
    ])
}
