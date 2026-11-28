//! What a GGUF declares: the dtype of a stored tensor, one tensor descriptor
//! and the inventory of all of them, read from metadata alone.

use std::fmt;

use crate::error::{Error, Result};

use super::names::{ROPE_FREQS_SUFFIX, block_index};

/// Schema version of [`TensorInventory`]. A reader that keys on a field must be
/// able to tell a v1 inventory from a later one rather than silently miss a
/// tensor family, so the version travels with the data instead of being implied
/// by the binary that produced it.
pub const TENSOR_INVENTORY_VERSION: u32 = 1;

/// The dtype of a stored tensor, to the precision selection needs.
///
/// Only the three float types a training path could plausibly carry are named;
/// everything else - every quantization, every index type - is `Other`, carried
/// by its ggml name so a refusal can quote it. Selection never needs to know
/// *which* quantization a tensor uses, only that it is not one it can train.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorDtype {
    F32,
    F16,
    BF16,
    Other(String),
}

impl TensorDtype {
    /// Parses a ggml type name (`"F32"`, `"Q4_K"`, ...) as it appears in
    /// `ggml_type_name`. Unknown names are preserved rather than rejected: an
    /// inventory records what the file says, and refusing is the resolver's job.
    pub fn from_ggml_name(name: &str) -> Self {
        match name.trim().to_ascii_uppercase().as_str() {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            _ => Self::Other(name.trim().to_string()),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Other(name) => name,
        }
    }

    /// Whether a base tensor of this dtype may be marked trainable by *some*
    /// optimizer on *some* backend.
    ///
    /// Only the screen the resolver can apply: it holds no optimizer and no
    /// device, so the row's optimizer and backend columns are checked again
    /// downstream against the declared optimizer and the live device.
    pub fn is_trainable_base(&self) -> bool {
        matches!(self, Self::F32) || crate::base_dtype::base_dtype_is_tabled(self)
    }
}

impl fmt::Display for TensorDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One tensor as the GGUF declares it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    /// ggml dimension order, `ne[0]` fastest-varying. Trailing dimensions are 1.
    pub ne: [i64; 4],
    pub dtype: TensorDtype,
    pub n_elements: u64,
    pub n_bytes: u64,
    /// Opaque identity of the allocation backing this tensor: two names for one
    /// allocation carry the same value. Deduplication keys on it rather than on
    /// the name, because "two updates to one allocation" is a property of the
    /// storage and not of how many ways it can be spelled.
    ///
    /// Comparable *within one inventory only* - the producer fills it from
    /// whatever identifies storage on its side, and nothing promises the same
    /// tensor gets the same value in another process. Never part of a manifest
    /// or a signature for that reason.
    pub storage_id: u64,
}

impl TensorDesc {
    /// `blk.<N>.` prefix, if this is a per-layer tensor.
    pub fn layer(&self) -> Option<u32> {
        block_index(&self.name)
    }

    /// The module stem: what is left after the `blk.<N>.` prefix and the
    /// `.weight` / `.bias` suffix. `blk.3.attn_q.weight` -> `attn_q`.
    /// A tensor with neither suffix has no stem.
    pub fn stem(&self) -> Option<&str> {
        let rest = match self.name.strip_prefix("blk.") {
            Some(rest) => rest.split_once('.').map(|(_, rest)| rest)?,
            None => self.name.as_str(),
        };
        rest.strip_suffix(".weight")
            .or_else(|| rest.strip_suffix(".bias"))
    }

    pub fn is_bias(&self) -> bool {
        self.name.ends_with(".bias")
    }

    /// Whether this is a rotary frequency table rather than a parameter.
    ///
    /// Whole-name match for the model-wide table, suffix for a per-block one.
    /// The rotary backward aborts if its frequency source needs a gradient.
    pub fn is_rotary_constant(&self) -> bool {
        self.name
            .strip_suffix(ROPE_FREQS_SUFFIX)
            .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('.'))
    }

    /// Whether the stem names a normalization. Keys on the suffix rather than on
    /// a table, the same way LoRA target detection keys on the tensors present:
    /// a new architecture spelling its norms `*_norm` works without an edit.
    pub fn is_norm(&self) -> bool {
        self.stem()
            .is_some_and(|stem| stem == "norm" || stem.ends_with("_norm"))
    }
}

/// Every tensor a GGUF declares, read from its metadata without allocating a
/// single weight.
///
/// Versioned because it is a data contract: the planner sizes optimizer state
/// from it and a checkpoint records a signature derived from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInventory {
    pub version: u32,
    pub architecture: String,
    /// Number of transformer blocks, from the `blk.<N>.` indices present.
    pub n_layer: u32,
    /// Whether the vocabulary projection reuses the input-embedding storage.
    /// When it does the file carries no `output.weight` of its own, so the head
    /// cannot be told from "absent" by looking at the tensor list alone.
    pub tied_embeddings: bool,
    pub tensors: Vec<TensorDesc>,
}

impl TensorInventory {
    /// Builds an inventory from descriptors, deriving `n_layer` from the block
    /// indices actually present rather than trusting a separate count.
    pub fn new(
        architecture: impl Into<String>,
        tied_embeddings: bool,
        tensors: Vec<TensorDesc>,
    ) -> Self {
        let n_layer = tensors
            .iter()
            .filter_map(TensorDesc::layer)
            .max()
            .map_or(0, |last| last + 1);
        Self {
            version: TENSOR_INVENTORY_VERSION,
            architecture: architecture.into(),
            n_layer,
            tied_embeddings,
            tensors,
        }
    }

    pub fn get(&self, name: &str) -> Option<&TensorDesc> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    /// Refuses an inventory this build does not know how to read. Called before
    /// resolution rather than at construction, so an inventory can be carried
    /// across a boundary and validated where it is used.
    pub fn check_version(&self) -> Result<()> {
        if self.version == TENSOR_INVENTORY_VERSION {
            return Ok(());
        }
        Err(Error::runtime(format!(
            "tensor inventory has schema version {}, expected {TENSOR_INVENTORY_VERSION}",
            self.version
        )))
    }
}
