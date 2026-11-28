//! SGD: no persistent slot, only a step counter and a schedule.

use super::hyperparameters::{HyperparameterBound, HyperparameterDefinition, HyperparameterValue};
use super::slots::SlotDefinition;

/// SGD: the universal three and nothing else.
const HYPERPARAMETERS: [HyperparameterDefinition; 3] = [
    HyperparameterDefinition::new(
        "learning_rate",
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

/// SGD's empty list is the case worth naming: *no slot* and *no optimizer*
/// are different states.
pub(super) fn slot_definitions() -> Vec<SlotDefinition> {
    Vec::new()
}

pub(super) fn state_bytes(_n_elements: u64) -> u64 {
    0
}
