//! Model-width derivations the cost posts share: the feed-forward width
//! published by the runtime (or solved from the parameter count), and the
//! per-layer attention parameter count.

use retrograd_core::ModelInfo;

use super::{product, total};

/// Feed-forward width published by the runtime, with a conservative fallback
/// for old/synthetic profiles that still carry zero.
pub fn feed_forward_width(model: &ModelInfo) -> u64 {
    if model.n_ff > 0 {
        return model.n_ff as u64;
    }
    let n_embd = model.n_embd as u64;
    let n_layer = model.n_layer.max(1) as u64;
    let fallback = 4 * n_embd;
    if n_embd == 0 || model.n_params == 0 {
        return fallback;
    }
    let embeddings = product([
        model.n_vocab as u64,
        n_embd,
        if model.tied_embeddings { 1 } else { 2 },
    ]);
    let attention = product([n_layer, attention_parameters(model)]);
    let experts = model.n_expert.max(1) as u64;
    let Some(remaining) = model
        .n_params
        .checked_sub(embeddings)
        .and_then(|value| value.checked_sub(attention))
    else {
        return fallback;
    };
    // Gated FFN: `up`, `gate` and `down`, each `n_embd × n_ff`, per expert.
    let divisor = product([n_layer, 3, n_embd, experts]);
    if divisor == 0 {
        return fallback;
    }
    let width = remaining / divisor;
    if (n_embd / 2..=16 * n_embd).contains(&width) {
        width
    } else {
        fallback
    }
}

pub(crate) fn attention_parameters(model: &ModelInfo) -> u64 {
    let n_embd = model.n_embd as u64;
    let q_out = product([model.n_head as u64, model.n_embd_head_k as u64]);
    let o_in = product([model.n_head as u64, model.n_embd_head_v as u64]);
    total([
        product([n_embd, q_out]),
        product([n_embd, model.n_embd_k_gqa as u64]),
        product([n_embd, model.n_embd_v_gqa as u64]),
        product([o_in, n_embd]),
    ])
}
