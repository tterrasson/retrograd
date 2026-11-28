//! The canonical tensor names a selection is written against, and the
//! block-index helper shared by the inventory, the resolver and the
//! capability table.

/// Tensors that are never trainable, whatever the policy asks for.
///
/// Input embeddings: `llama_set_param` refuses them and `opt_init` never visits
/// them, so "selected" would mean "flagged and silently not trained".
/// Rotary constants: precomputed frequencies, not parameters - a gradient on
/// them is meaningless rather than expensive.
pub const ALWAYS_FROZEN: [&str; 2] = ["token_embd.weight", "rope_freqs.weight"];

/// Suffix of every rotary frequency table, model-wide or per-block.
pub const ROPE_FREQS_SUFFIX: &str = "rope_freqs.weight";

/// The canonical name of the vocabulary projection, when the model carries one
/// of its own.
pub const OUTPUT_HEAD: &str = "output.weight";

/// The vocabulary projection's bias, when the model carries one. Selected with
/// the head: the fused loss path differentiates neither.
pub const OUTPUT_HEAD_BIAS: &str = "output.bias";

/// The model-wide final norm. It follows `norms` rather than the block range,
/// and so does every other norm outside a block - `token_embd_norm.weight` is
/// one real models carry, and "the norms except the ones nobody listed" is not
/// a selection anyone asked for.
pub const OUTPUT_NORM: &str = "output_norm.weight";

/// The block a tensor name belongs to, or `None` for a name outside every
/// block. Shared by the inventory and the resolved set.
pub fn block_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let (digits, _) = rest.split_once('.')?;
    digits.parse().ok()
}
