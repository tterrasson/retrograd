//! The trainable-set posts: the adapter sized from the model geometry, the base
//! set resolved against the model's tensor inventory, and the master-copy rule
//! the budget and the runtime must agree on.

use retrograd_core::{
    LoraConfig, LoraDtype, MasterWeights, ModelInfo, TargetSet, TensorDtype, TrainableSet,
    TrainConfig,
};

use super::geometry::feed_forward_width;
use super::{product, total};

pub(crate) fn lora_element_bytes(dtype: LoraDtype) -> u64 {
    match dtype {
        LoraDtype::F32 => 4,
        LoraDtype::F16 => 2,
    }
}

/// Whether this run keeps an F32 master copy, resolved the way the runtime
/// resolves it: `auto` asks the *base* half of the trainable set, because that
/// is the only place a storage grid is coarser than the step it is given.
///
/// The budget and the run must agree here or the estimate is four bytes per
/// trained element short of what is allocated.
pub(crate) fn keeps_master_copy(training: &TrainConfig, base: Option<&TrainableSet>) -> bool {
    match training.master_weights {
        MasterWeights::Off => false,
        MasterWeights::F32 => true,
        MasterWeights::Auto => base.is_some_and(|set| {
            set.base_entries()
                .any(|entry| matches!(entry.dtype, TensorDtype::F16 | TensorDtype::BF16))
        }),
    }
}

/// Why a base-weight policy cannot be planned without the model's tensor
/// table, as the message a refusal carries.
///
/// The cost model sizes an adapter from the model's geometry, but a base
/// trainable set is priced per tensor and needs the GGUF inventory. Without it
/// the budget would be short by the largest term the run pays.
pub fn base_training_unpriced(policy: retrograd_core::TrainablePolicy) -> String {
    format!(
        "training.trainable = '{policy}' cannot be planned without the model's tensor \
         inventory: the gradients and optimizer state of a base trainable set are resolved \
         per tensor rather than derived from the model's aggregate geometry. Point the \
         planner at a readable [model].path, or train an adapter"
    )
}

/// The base half of this configuration's trainable set, resolved against the
/// model's own tensor table.
///
/// `None` for a `lora` document. A base-weight policy without an inventory is
/// refused by [`base_training_unpriced`]. One entry point for the resolver and
/// the server so the same set is not resolved twice under two rules.
pub fn resolve_trainable_set(
    training: &retrograd_core::TrainableRunConfig,
    inventory: Option<&retrograd_core::TensorInventory>,
) -> retrograd_core::Result<Option<TrainableSet>> {
    if !training.policy.trains_base_weights() {
        return Ok(None);
    }
    let Some(inventory) = inventory else {
        return Err(retrograd_core::Error::config(base_training_unpriced(
            training.policy,
        )));
    };
    retrograd_core::resolve_base(inventory, training.policy, &training.selector).map(Some)
}

/// What a run trains, as the estimate reads it.
///
/// Two independent halves because a run may have either or both: the adapter
/// it creates, sized analytically, and the base tensors it resolved, sized per
/// tensor.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trainable<'a> {
    pub adapter: Option<&'a LoraConfig>,
    /// The resolved base set, base entries only: the adapter's factors do not
    /// exist in the GGUF and are sized by the adapter half.
    pub base: Option<&'a TrainableSet>,
}

impl<'a> Trainable<'a> {
    /// A LoRA run: an adapter and no base tensor.
    pub fn adapter(lora: &'a LoraConfig) -> Self {
        Self {
            adapter: Some(lora),
            base: None,
        }
    }

    /// A `full` or `partial` run: base tensors and no adapter.
    pub fn base(set: &'a TrainableSet) -> Self {
        Self {
            adapter: None,
            base: Some(set),
        }
    }

    /// How many of the model's `n_layer` blocks the backward graph reaches.
    ///
    /// The whole model unless a base-only selection has a lowest trainable
    /// block above zero. An adapter never prunes: its factors sit in every
    /// block it targets. A `full` policy answers "all" through the same call.
    pub fn backward_layers(&self, n_layer: u64) -> u64 {
        if self.adapter.is_some() {
            return n_layer;
        }
        let Some(set) = self.base.filter(|set| !set.is_empty()) else {
            return n_layer;
        };
        set.lowest_trainable_layer()
            .map_or(n_layer, |lowest| n_layer.saturating_sub(u64::from(lowest)))
            .clamp(1, n_layer)
    }
}

impl<'a> From<Option<&'a LoraConfig>> for Trainable<'a> {
    fn from(adapter: Option<&'a LoraConfig>) -> Self {
        Self {
            adapter,
            base: None,
        }
    }
}

/// `Σ_targets (in + out) × rank`, summed over layers.
///
/// [`TargetSet::Auto`] is resolved in the C++ runtime per architecture, so the
/// estimate assumes the widest plausible set - every attention and FFN
/// projection. Over-counting a term that is a rounding error next to the KV
/// cache is the right side to be wrong on.
pub fn trainable_parameters(model: &ModelInfo, lora: Option<&LoraConfig>) -> u64 {
    let Some(lora) = lora else {
        // No adapter, so no adapter parameters. The base tensors such a run
        // trains are a subset of the model weights and are sized from a
        // resolved set, which this function does not receive.
        return 0;
    };
    let n_embd = model.n_embd as u64;
    let n_ff = feed_forward_width(model);
    let q_out = product([model.n_head as u64, model.n_embd_head_k as u64]);
    let o_in = product([model.n_head as u64, model.n_embd_head_v as u64]);
    let widths = |name: &str| -> Option<(u64, u64)> {
        Some(match name {
            "attn_q" => (n_embd, q_out),
            "attn_k" => (n_embd, model.n_embd_k_gqa as u64),
            "attn_v" => (n_embd, model.n_embd_v_gqa as u64),
            "attn_output" => (o_in, n_embd),
            "ffn_up" | "ffn_gate" => (n_embd, n_ff),
            "ffn_down" => (n_ff, n_embd),
            _ => return None,
        })
    };
    const ALL: &[&str] = &[
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_up",
        "ffn_gate",
        "ffn_down",
    ];
    let selected: Vec<&str> = match &lora.targets {
        TargetSet::Auto => ALL.to_vec(),
        TargetSet::QV => vec!["attn_q", "attn_v"],
        TargetSet::Patterns(patterns) => {
            let mut names = Vec::new();
            for pattern in patterns {
                if let Some(name) = ALL.iter().find(|name| pattern.contains(*name)) {
                    // A pattern naming a single layer (`blk.0.attn_q.weight`)
                    // still counts as the whole stack: distinguishing them would
                    // need the layer index, and under-counting is the wrong
                    // direction.
                    names.push(*name);
                }
            }
            names.sort_unstable();
            names.dedup();
            names
        }
    };
    let per_layer: u64 = selected
        .iter()
        .filter_map(|name| widths(name))
        .map(|(input, output)| product([total([input, output]), lora.rank as u64]))
        .fold(0u64, u64::saturating_add);
    product([per_layer, model.n_layer.max(1) as u64])
}
