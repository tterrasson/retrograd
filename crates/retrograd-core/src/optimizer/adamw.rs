//! AdamW: two F32 slots per parameter, `8N` of persistent state.

use super::hyperparameters::{HyperparameterBound, HyperparameterDefinition, HyperparameterValue};
use super::slots::{SlotDefinition, SlotDtype, SlotInit, SlotShape};

/// AdamW. `beta1`, `beta2` and `eps` come from ggml's defaults; declaring
/// them lets a checkpoint record the values the update actually read.
const HYPERPARAMETERS: [HyperparameterDefinition; 6] = [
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
    vec![
        SlotDefinition {
            name: "m",
            dtype: SlotDtype::F32,
            shape: SlotShape::Parameter,
            init: SlotInit::Zero,
        },
        SlotDefinition {
            name: "v",
            dtype: SlotDtype::F32,
            shape: SlotShape::Parameter,
            init: SlotInit::Zero,
        },
    ]
}

pub(super) fn state_bytes(n_elements: u64) -> u64 {
    n_elements.saturating_mul(8)
}
