//! Gefen: fixed-block state, under the layout the run declared.

use std::fmt;

use crate::error::{Error, Result};
use crate::trainable::TrainableEntry;

use super::hyperparameters::{HyperparameterBound, HyperparameterDefinition, HyperparameterValue};
use super::slots::{SlotDefinition, SlotDtype, SlotInit, SlotShape};

/// Which fixed-block state a Gefen run keeps.
///
/// Not a hyperparameter: it does not parameterize a layout, it selects one, so
/// it moves [`super::OptimizerKind::layout_version`] instead of appearing in
/// the declared vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GefenVariant {
    /// An F32 first moment per element and an F32 second moment per block:
    /// `4N + 4K`, which is approximately half of AdamW rather than exactly
    /// half. Available first, and not a fine-tuning recommendation on arrival.
    #[default]
    SharedV,
    /// A byte-indexed first moment against a shared uniform codebook, with an
    /// F32 scale and second moment per block: `N + 8K`.
    QuantizedM,
}

impl GefenVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SharedV => "shared_v",
            Self::QuantizedM => "quantized_m",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "shared_v" | "shared-v" => Ok(Self::SharedV),
            "quantized_m" | "quantized-m" => Ok(Self::QuantizedM),
            other => Err(Error::config(format!(
                "optimizer.gefen.variant must be shared_v or quantized_m; got '{other}'"
            ))),
        }
    }

    /// The integer `retro_train_config.gefen_variant` carries.
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::SharedV => 0,
            Self::QuantizedM => 1,
        }
    }

    pub fn from_ffi(value: i32) -> Result<Self> {
        match value {
            0 => Ok(Self::SharedV),
            1 => Ok(Self::QuantizedM),
            other => Err(Error::runtime(format!(
                "the runtime reported gefen variant {other}, which this build does not know"
            ))),
        }
    }
}

impl fmt::Display for GefenVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Gefen's structural parameters: the ones that decide a slot's shape or which
/// parameters the optimizer owns, rather than scaling an update.
///
/// Carried by the optimizer value itself because the slot table is a function
/// of them: a plan built from one layout and a runtime allocated under another
/// disagree by construction, which is what [`super::OptimizerPlan::check_live`]
/// is there to catch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GefenLayout {
    pub variant: GefenVariant,
    /// Elements per quantization block, the divisor of `ceil(N / B)`.
    pub block_size: u64,
    /// Below this element count a selected parameter falls back to AdamW.
    pub min_numel: u64,
}

impl Default for GefenLayout {
    fn default() -> Self {
        Self {
            variant: GefenVariant::default(),
            block_size: GEFEN_DEFAULT_BLOCK_SIZE,
            min_numel: GEFEN_DEFAULT_MIN_NUMEL,
        }
    }
}

/// Gefen's shared rows. `block_size` and `min_numel` describe shapes and
/// thresholds, so they are integers; `block_size` is additionally a power of
/// two. `variant` is deliberately absent: it selects a layout rather than
/// parameterizing one, and [`super::OptimizerKind::layout_version`] is where
/// it lands.
const SHARED_V_HYPERPARAMETERS: [HyperparameterDefinition; 8] = [
    HyperparameterDefinition::new(
        "learning_rate",
        HyperparameterValue::Scalar(1.0e-3),
        HyperparameterBound::Positive,
    ),
    HyperparameterDefinition::new(
        "beta1",
        HyperparameterValue::Scalar(0.9),
        HyperparameterBound::EmaCoefficient,
    ),
    HyperparameterDefinition::new(
        "beta2",
        HyperparameterValue::Scalar(0.999),
        HyperparameterBound::EmaCoefficient,
    ),
    HyperparameterDefinition::new(
        "eps",
        HyperparameterValue::Scalar(1.0e-8),
        HyperparameterBound::Positive,
    ),
    HyperparameterDefinition::new(
        "block_size",
        HyperparameterValue::Structural(GEFEN_DEFAULT_BLOCK_SIZE as i64),
        HyperparameterBound::PowerOfTwo,
    ),
    HyperparameterDefinition::new(
        "min_numel",
        HyperparameterValue::Structural(GEFEN_DEFAULT_MIN_NUMEL as i64),
        HyperparameterBound::AtLeast(1),
    ),
    HyperparameterDefinition::new(
        "weight_decay",
        HyperparameterValue::Scalar(0.0),
        HyperparameterBound::UnitInterval,
    ),
    HyperparameterDefinition::new(
        "max_grad_norm",
        HyperparameterValue::Scalar(1.0),
        HyperparameterBound::Positive,
    ),
];

/// The quantized variant's rows: shared-v's, plus the codebook width, which is
/// the one key that describes state only this variant keeps.
const QUANTIZED_M_HYPERPARAMETERS: [HyperparameterDefinition; 9] = [
    SHARED_V_HYPERPARAMETERS[0],
    SHARED_V_HYPERPARAMETERS[1],
    SHARED_V_HYPERPARAMETERS[2],
    SHARED_V_HYPERPARAMETERS[3],
    SHARED_V_HYPERPARAMETERS[4],
    SHARED_V_HYPERPARAMETERS[5],
    HyperparameterDefinition::new(
        "codebook_levels",
        HyperparameterValue::Structural(GEFEN_CODEBOOK_LEVELS as i64),
        HyperparameterBound::AtLeast(2),
    ),
    SHARED_V_HYPERPARAMETERS[6],
    SHARED_V_HYPERPARAMETERS[7],
];

/// Default `min_numel` below which a Gefen-selected parameter falls back to
/// AdamW. Named rather than inlined because the plan's own warning depends on
/// it: a rank-16 LoRA factor on a 1024-wide projection has 16384 elements, so
/// "most LoRA factors are below the threshold" is false.
pub const GEFEN_DEFAULT_MIN_NUMEL: u64 = 4096;

/// Default elements per fixed quantization block, the divisor of
/// `ceil(N / B)` in [`SlotShape::Blocks`].
pub const GEFEN_DEFAULT_BLOCK_SIZE: u64 = 1024;

/// Entries of the uniform codebook, `c[k] = -1 + 2k/255`.
pub const GEFEN_CODEBOOK_LEVELS: u64 = 256;

/// The index a zero block stores. The codebook has no exact zero (a zero block
/// decodes through its zero scale), so this value only has to be canonical.
pub const GEFEN_ZERO_BLOCK_INDEX: u8 = 127;

pub(super) fn hyperparameters(layout: GefenLayout) -> &'static [HyperparameterDefinition] {
    match layout.variant {
        // A first moment nothing quantizes has no codebook to size, so
        // shared-v does not declare the key: an option one variant ignores
        // is refused rather than accepted and dropped.
        GefenVariant::SharedV => &SHARED_V_HYPERPARAMETERS,
        GefenVariant::QuantizedM => &QUANTIZED_M_HYPERPARAMETERS,
    }
}

pub(super) fn slot_definitions(layout: GefenLayout) -> Vec<SlotDefinition> {
    match layout.variant {
        GefenVariant::SharedV => vec![
            SlotDefinition {
                name: "m",
                dtype: SlotDtype::F32,
                shape: SlotShape::Parameter,
                init: SlotInit::Zero,
            },
            SlotDefinition {
                name: "v",
                dtype: SlotDtype::F32,
                shape: SlotShape::Blocks(layout.block_size),
                init: SlotInit::Zero,
            },
        ],
        GefenVariant::QuantizedM => vec![
            SlotDefinition {
                name: "indices",
                dtype: SlotDtype::I8,
                shape: SlotShape::Parameter,
                // The codebook has no exact zero, so an empty state is a
                // zero scale and a canonical index.
                init: SlotInit::Code(GEFEN_ZERO_BLOCK_INDEX),
            },
            SlotDefinition {
                name: "scales",
                dtype: SlotDtype::F32,
                shape: SlotShape::Blocks(layout.block_size),
                init: SlotInit::Zero,
            },
            SlotDefinition {
                name: "second_moments",
                dtype: SlotDtype::F32,
                shape: SlotShape::Blocks(layout.block_size),
                init: SlotInit::Zero,
            },
        ],
    }
}

pub(super) fn shared_slot_definitions(layout: GefenLayout) -> Vec<SlotDefinition> {
    match layout.variant {
        // Only the quantized variant has anything to look up; shared-v's
        // first moment is the value itself.
        GefenVariant::SharedV => Vec::new(),
        GefenVariant::QuantizedM => vec![SlotDefinition {
            name: "codebook",
            dtype: SlotDtype::F32,
            shape: SlotShape::Fixed(GEFEN_CODEBOOK_LEVELS),
            init: SlotInit::UniformCodebook,
        }],
    }
}

pub(super) fn state_bytes(layout: GefenLayout, n_elements: u64) -> u64 {
    // Per block, and the trailing partial block still costs a row:
    // `4N + 4K` under shared-v, `N + 8K` under quantized-m. The shared
    // codebook is counted once per owner by the plan, not here.
    let blocks = n_elements.div_ceil(layout.block_size.max(1));
    match layout.variant {
        GefenVariant::SharedV => n_elements
            .saturating_mul(4)
            .saturating_add(blocks.saturating_mul(4)),
        GefenVariant::QuantizedM => n_elements.saturating_add(blocks.saturating_mul(8)),
    }
}

/// Below the threshold the per-block state costs more than the dense pair it
/// replaces, and the fallback is counted in the total.
pub(super) fn is_eligible(layout: GefenLayout, entry: &TrainableEntry) -> bool {
    entry.n_elements >= layout.min_numel
}
