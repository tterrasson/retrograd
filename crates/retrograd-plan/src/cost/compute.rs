//! The transient optimizer-graph posts: retained activations (with gradient
//! checkpointing), the materialized attention scores, the vocabulary logits
//! and the dequantization scratch.

use retrograd_core::{CheckpointDtype, ModelInfo, TrainConfig};

use super::geometry::feed_forward_width;
use super::{product, total};

pub(crate) fn checkpoint_element_bytes(dtype: CheckpointDtype) -> u64 {
    match dtype {
        CheckpointDtype::F32 => 4,
        CheckpointDtype::F16 | CheckpointDtype::Bf16 => 2,
    }
}

/// The vocabulary logits, the post that explodes on a large vocabulary.
///
/// Two terms: the output buffer llama.cpp reserves for one physical micro-batch
/// (`n_ubatch × n_vocab × 4` - the graph is evaluated one ubatch at a time, and
/// `n_batch` only sets how many of them accumulate before an optimizer step), and
/// the loss graph's own logits plus their gradient, which is what
/// `chunked_cross_entropy` bounds.
pub(crate) fn logits_estimate(
    model: &ModelInfo,
    training: &TrainConfig,
    n_ubatch: u64,
    fused_loss: bool,
) -> u64 {
    let n_vocab = model.n_vocab as u64;
    let reserved_outputs = product([n_ubatch, n_vocab, 4]);
    let graph = if fused_loss {
        let tiles = training.chunked_ce_tiles.max(1) as u64;
        let tokens = if training.chunked_ce_seq_chunk > 0 {
            (training.chunked_ce_seq_chunk as u64).min(n_ubatch)
        } else {
            n_ubatch
        };
        // One tile of logits and its gradient, plus the staging buffer for the
        // hidden-state gradient - which a bounded token chunk removes: the
        // backward then writes `grad_h` over the hidden states one chunk at a
        // time instead of into a second `[n_embd, n_tokens]` buffer. The engine
        // derives that in-place write from the chunk, so the chunk is the whole
        // condition here too.
        let staging = if training.chunked_ce_seq_chunk > 0 {
            0
        } else {
            product([n_ubatch, model.n_embd as u64, 4])
        };
        total([product([2, tokens, n_vocab.div_ceil(tiles), 4]), staging])
    } else {
        product([2, n_ubatch, n_vocab, 4])
    };
    total([reserved_outputs, graph])
}

/// Transient dequantization buffers, sized by the largest weight matrix the
/// backend has to expand.
///
/// Zero on CPU (which reads quantized blocks in place) and for an unquantized
/// model. Otherwise the widest matmul - the vocabulary head, or the FFN - held
/// in F32.
pub(crate) fn dequant_scratch(model: &ModelInfo, training: &TrainConfig) -> u64 {
    if training.device == retrograd_core::Device::Cpu {
        return 0;
    }
    let quantized = !matches!(
        model.dominant_weight_type.to_ascii_uppercase().as_str(),
        "F32" | "F16" | "BF16" | ""
    );
    if !quantized {
        return 0;
    }
    let n_embd = model.n_embd as u64;
    let widest = (model.n_vocab as u64).max(feed_forward_width(model));
    // Never more than the weights themselves: a dequantization buffer holds an
    // expanded *tensor*, so a figure above the whole model is arithmetic that
    // ran away, not a budget.
    let weights = if model.model_size_bytes > 0 {
        model.model_size_bytes
    } else {
        model.file_size_bytes
    };
    product([widest, n_embd, 4]).min(weights)
}
