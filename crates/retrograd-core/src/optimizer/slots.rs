//! The persistent slot vocabulary: dtypes, shapes, initializers and the
//! per-parameter declarations every algorithm's slot table is built from.

use std::fmt;

use crate::trainable::{TensorDtype, TrainableEntry};

use super::plan::PlannedSlot;

/// The dtype of one persistent slot.
///
/// Its own enumeration rather than [`TensorDtype`]: a slot's dtype is chosen
/// by the optimizer, not read off a file, and the two sets do not coincide
/// (Gefen stores byte indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotDtype {
    F32,
    /// ggml `I8` storage, read as unsigned `0..=255` bit patterns.
    I8,
}

impl SlotDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I8 => "i8",
        }
    }

    pub fn bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::I8 => 1,
        }
    }
}

impl fmt::Display for SlotDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How large one slot is, relative to the parameter it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotShape {
    /// The parameter's own shape, element for element.
    Parameter,
    /// One element per quantization block of the given size: `ceil(N / block)`;
    /// a partial trailing block still counts.
    Blocks(u64),
    /// A fixed element count, independent of any parameter. Shared state.
    Fixed(u64),
}

/// What a slot holds before the first update. An enumeration rather than a
/// scalar fill because a codebook is generated, not filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotInit {
    /// Every element zero, in the slot's own dtype.
    Zero,
    /// Every element the same code, an unsigned bit pattern.
    Code(u8),
    /// `c[k] = -1 + 2k/255` over [`super::GEFEN_CODEBOOK_LEVELS`] entries.
    /// Generated, not filled.
    UniformCodebook,
    /// The parameter's own values, widened to the slot's dtype. Declared here
    /// but filled by the allocator: the definition has no bytes to give.
    Parameter,
}

/// One persistent slot an optimizer keeps, as the optimizer declares it.
/// The `build_step` and `fill_params` that use it live in the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotDefinition {
    pub name: &'static str,
    pub dtype: SlotDtype,
    pub shape: SlotShape,
    pub init: SlotInit,
}

impl SlotDefinition {
    /// This definition against one parameter: the element count and the byte
    /// count it would allocate.
    pub fn resolve(&self, entry: &TrainableEntry) -> PlannedSlot {
        let n_elements = match self.shape {
            SlotShape::Parameter => entry.n_elements,
            SlotShape::Blocks(size) => entry.n_elements.div_ceil(size.max(1)),
            SlotShape::Fixed(count) => count,
        };
        PlannedSlot {
            slot: self.name,
            dtype: self.dtype,
            n_elements,
            n_bytes: n_elements.saturating_mul(self.dtype.bytes()),
        }
    }

    /// The element count of a shared slot; only `Fixed` is a shared shape.
    pub(super) fn shared_elements(&self) -> u64 {
        match self.shape {
            SlotShape::Fixed(count) => count,
            SlotShape::Parameter | SlotShape::Blocks(_) => 0,
        }
    }
}

/// The F32 master copy one half-precision parameter keeps, or `None` for a
/// parameter that is already its own master.
///
/// Not part of any optimizer's [`super::OptimizerKind::slot_definitions`]: a
/// slot table belongs to an optimizer, and this slot's existence depends on the
/// parameter's dtype. Mirrors `ggml_opt_master_slot`.
pub fn master_slot_definition(dtype: &TensorDtype) -> Option<SlotDefinition> {
    matches!(dtype, TensorDtype::F16 | TensorDtype::BF16).then_some(SlotDefinition {
        name: MASTER_SLOT,
        dtype: SlotDtype::F32,
        shape: SlotShape::Parameter,
        init: SlotInit::Parameter,
    })
}

/// The name the master copy is allocated, checkpointed and restored under, on
/// both sides of the boundary.
pub const MASTER_SLOT: &str = "master";
