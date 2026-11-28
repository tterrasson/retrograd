//! Muon: one F32 momentum slot on eligible hidden base matrices, AdamW
//! everywhere else.

use crate::trainable::{TensorRole, TrainableEntry};

use super::hyperparameters::{HyperparameterBound, HyperparameterDefinition, HyperparameterValue};
use super::slots::{SlotDefinition, SlotDtype, SlotInit, SlotShape};

/// The most Newton-Schulz iterations a Muon run may declare, mirrored by the
/// runtime's own validation (`retro_runtime.cpp`). Six times the frozen five.
pub const MUON_MAX_NS_STEPS: i64 = 32;

/// Muon v1. The fallback rate is its own value, not a ratio of `learning_rate`:
/// an orthogonalized update and an AdamW one are not in the same units.
const HYPERPARAMETERS: [HyperparameterDefinition; 8] = [
    HyperparameterDefinition::new(
        "learning_rate",
        HyperparameterValue::Scalar(0.02),
        HyperparameterBound::Positive,
    ),
    HyperparameterDefinition::new(
        "momentum",
        HyperparameterValue::Scalar(0.95),
        HyperparameterBound::EmaCoefficient,
    ),
    HyperparameterDefinition::toggle("nesterov", true),
    // Bounded above: every iteration adds a dozen nodes per eligible matrix to
    // the update graph, and the runtime carries the count as an i32.
    HyperparameterDefinition::new(
        "ns_steps",
        HyperparameterValue::Structural(5),
        HyperparameterBound::Within(1, MUON_MAX_NS_STEPS),
    ),
    HyperparameterDefinition::new(
        "ns_epsilon",
        HyperparameterValue::Scalar(1.0e-7),
        HyperparameterBound::Positive,
    ),
    HyperparameterDefinition::new(
        "fallback_learning_rate",
        HyperparameterValue::Scalar(1.0e-3),
        HyperparameterBound::Positive,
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

pub(super) fn hyperparameters() -> &'static [HyperparameterDefinition] {
    &HYPERPARAMETERS
}

pub(super) fn slot_definitions() -> Vec<SlotDefinition> {
    // The Newton-Schulz workspace is graph scratch and not state: it
    // survives no step, so it is not a slot.
    vec![SlotDefinition {
        name: "momentum",
        dtype: SlotDtype::F32,
        shape: SlotShape::Parameter,
        init: SlotInit::Zero,
    }]
}

pub(super) fn state_bytes(n_elements: u64) -> u64 {
    n_elements.saturating_mul(4)
}

/// Muon's v1 policy is *role*, not rank: hidden base matrices with exactly
/// two non-trivial logical dimensions. Embeddings, the LM head, norms and
/// biases are excluded because of what they are, and LoRA factors stay on
/// AdamW - orthogonalizing `A` and `B` separately is not orthogonalizing
/// `BA`, so it is a separate experiment rather than a free extension.
pub(super) fn is_eligible(entry: &TrainableEntry) -> bool {
    entry.role == TensorRole::Base
        && !entry.name.ends_with(".bias")
        && !entry.name.contains("norm")
        && entry.name != crate::trainable::OUTPUT_HEAD
        && entry.ne[0] > 1
        && entry.ne[1] > 1
        && entry.ne[2] <= 1
        && entry.ne[3] <= 1
}
