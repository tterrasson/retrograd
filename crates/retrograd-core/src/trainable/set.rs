//! The resolved answer: one entry per trainable tensor, the exclusions with
//! their reasons, and the readers the optimizer, the checkpoint and the
//! planner share.

use std::fmt;

use super::inventory::TensorDtype;
use super::names::{OUTPUT_HEAD, OUTPUT_HEAD_BIAS, block_index};
use super::policy::TrainablePolicy;

/// What a resolved entry is, in the optimizer's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorRole {
    LoraA,
    LoraB,
    Base,
}

impl TensorRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoraA => "lora_a",
            Self::LoraB => "lora_b",
            Self::Base => "base",
        }
    }
}

/// One resolved trainable tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainableEntry {
    pub name: String,
    pub role: TensorRole,
    pub ne: [i64; 4],
    pub dtype: TensorDtype,
    pub n_elements: u64,
    pub n_bytes: u64,
    pub storage_id: u64,
}

/// Why an otherwise eligible tensor is not in the set.
///
/// Only tensors the policy *would* have taken appear here. A tensor outside a
/// partial selection is simply not selected, and listing every one of those
/// would bury the four that matter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExclusionReason {
    /// `token_embd.weight`: the runtime refuses to mark it and never visits it.
    InputEmbedding,
    /// `rope_freqs.weight`: a precomputed constant, not a parameter.
    RotaryConstant,
    /// The head shares the input-embedding storage; training it would train the
    /// embedding through an alias.
    TiedOutputHead,
    /// A dtype no base training path supports yet.
    UnsupportedDtype(TensorDtype),
    /// A second name for storage already in the set.
    DuplicateStorage { of: String },
    /// The architecture's row does not name this family, so `full` leaves it
    /// alone rather than guessing it is a parameter.
    UnlistedFamily {
        architecture: String,
        family: String,
    },
}

impl fmt::Display for ExclusionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputEmbedding => f.write_str("input embedding, never trainable"),
            Self::RotaryConstant => f.write_str("rotary constant, not a parameter"),
            Self::TiedOutputHead => {
                f.write_str("output head tied to the input embedding, kept frozen")
            }
            Self::UnsupportedDtype(dtype) => {
                write!(f, "dtype {dtype} is not supported for base training")
            }
            Self::DuplicateStorage { of } => write!(f, "shares storage with '{of}'"),
            Self::UnlistedFamily {
                architecture,
                family,
            } => write!(f, "family '{family}' is not trainable on {architecture}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainableExclusion {
    pub name: String,
    pub reason: ExclusionReason,
}

/// The resolved trainable set: one answer, read by selection, optimizer
/// allocation, checkpointing, reporting and the planner.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainableSet {
    pub policy: TrainablePolicy,
    /// LoRA entries first, in their registration order, then base entries in
    /// canonical order. The LoRA half must not be reordered: its optimizer
    /// updates are what the existing trajectory parity tests compare.
    pub entries: Vec<TrainableEntry>,
    /// Eligible tensors the policy did not take, with the reason, so a user can
    /// see that `full` means "all *supported* eligible tensors".
    pub exclusions: Vec<TrainableExclusion>,
}

impl TrainableSet {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn base_entries(&self) -> impl Iterator<Item = &TrainableEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.role == TensorRole::Base)
    }

    /// Whether this set contains the vocabulary projection or its bias.
    ///
    /// Decides the loss graph: the fused cross-entropy differentiates only its
    /// hidden-state input, so a run that trains the head must take the dense
    /// path, whose backward already produces the head's gradient.
    ///
    /// Read by the runtime (which turns the fused path off) and by the planner
    /// (which budgets dense logits); both must reach the same answer.
    pub fn trains_loss_head(&self) -> bool {
        self.entries.iter().any(|entry| {
            entry.role == TensorRole::Base
                && (entry.name == OUTPUT_HEAD || entry.name == OUTPUT_HEAD_BIAS)
        })
    }

    /// The lowest block the backward has to reach.
    ///
    /// `Some(n)` when every trainable tensor sits in a block and `n` is the
    /// first of them: the blocks below it are a frozen prefix with no backward
    /// node. `None` when the set contains a tensor outside every block (a
    /// model-wide norm), since its position is not recorded; callers budget
    /// the full backward for it.
    pub fn lowest_trainable_layer(&self) -> Option<u32> {
        let mut lowest = None;
        for entry in self.base_entries() {
            let layer = block_index(&entry.name)?;
            lowest = Some(lowest.map_or(layer, |current: u32| current.min(layer)));
        }
        lowest
    }

    pub fn n_parameters(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.n_elements)
            .fold(0, u64::saturating_add)
    }

    /// Bytes the trainable parameters occupy *as stored*.
    ///
    /// For base entries this is a subset of the loaded model weights and must
    /// not be added to them; [`Self::parameter_bytes_on_top`] is the figure a
    /// budget adds. Keeping both is the point: one number answers two
    /// different questions.
    pub fn parameter_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| entry.n_bytes)
            .fold(0, u64::saturating_add)
    }

    /// Parameter bytes a device budget must *add* to the loaded model weights:
    /// adapter factors, which are allocated on top, and never base tensors,
    /// which are already counted inside them.
    pub fn parameter_bytes_on_top(&self) -> u64 {
        self.entries
            .iter()
            .filter(|entry| entry.role != TensorRole::Base)
            .map(|entry| entry.n_bytes)
            .fold(0, u64::saturating_add)
    }

    /// Persistent F32 gradient bytes.
    ///
    /// Always F32 and always persistent: the llama training path uses dynamic
    /// graphs, so `ggml-opt`'s accumulator condition holds even at
    /// `opt_period == 1` and one micro-batch does not remove this term.
    pub fn gradient_bytes(&self) -> u64 {
        self.n_parameters().saturating_mul(4)
    }

    /// The canonical manifest: one line per entry, stable across runs, and the
    /// text a checkpoint signature is taken over.
    ///
    /// Separately canonicalized on purpose - the `entries` order carries the
    /// optimizer's update order, which must not be disturbed, while identity
    /// comparison needs an order that does not depend on it.
    pub fn manifest_lines(&self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .entries
            .iter()
            .map(|entry| {
                format!(
                    "{}\t{}\t{}\t{}x{}x{}x{}\t{}",
                    entry.name,
                    entry.role.as_str(),
                    entry.dtype,
                    entry.ne[0],
                    entry.ne[1],
                    entry.ne[2],
                    entry.ne[3],
                    entry.n_elements,
                )
            })
            .collect();
        lines.sort();
        lines
    }
}
