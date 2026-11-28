//! The resolved state table: what the runtime is expected to have allocated,
//! declared from the trainable set before the graph exists.

use crate::error::{Error, Result};

use super::slots::MASTER_SLOT;
use super::{OptimizerKind, SlotDtype};

/// One resolved slot: what the runtime is expected to have allocated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSlot {
    pub slot: &'static str,
    pub dtype: SlotDtype,
    pub n_elements: u64,
    pub n_bytes: u64,
}

/// One marked parameter, the optimizer that owns it, and the slots that
/// optimizer keeps for it. An empty slot list still records ownership (SGD owns
/// everything and keeps no state).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedParameter {
    pub name: String,
    /// `None` when no optimizer in this run's policy can write it.
    pub optimizer: Option<OptimizerKind>,
    pub slots: Vec<PlannedSlot>,
}

impl PlannedParameter {
    /// Whether this parameter keeps an F32 master copy: a `master` row in its
    /// own slot list.
    pub fn keeps_master_copy(&self) -> bool {
        self.slots.iter().any(|slot| slot.slot == MASTER_SLOT)
    }

    /// The layout version of the slot table this parameter is allocated under,
    /// derived from [`OptimizerKind::layout_version_with_master`] so a row
    /// cannot disagree with it.
    pub fn layout_version(&self) -> Option<u32> {
        self.optimizer
            .map(|optimizer| optimizer.layout_version_with_master(self.keeps_master_copy()))
    }
}

/// One resolved shared slot, allocated once per owning optimizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedSlot {
    pub owner: OptimizerKind,
    pub slot: &'static str,
    pub dtype: SlotDtype,
    pub n_elements: u64,
    pub n_bytes: u64,
}

/// The persistent state one run would allocate, declared before the graph
/// exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizerPlan {
    /// What the document asked for; parameters may be assigned to its fallback,
    /// so the choice is recorded beside the table rather than inferred from it.
    pub chosen: OptimizerKind,
    pub parameters: Vec<PlannedParameter>,
    pub shared: Vec<SharedSlot>,
}

impl OptimizerPlan {
    /// Whether this run keeps an F32 master copy at all: true as soon as one
    /// parameter has one.
    pub fn keeps_master_copy(&self) -> bool {
        self.parameters
            .iter()
            .any(PlannedParameter::keeps_master_copy)
    }

    /// Total persistent bytes, parameters and shared state together.
    pub fn state_bytes(&self) -> u64 {
        let parameters = self
            .parameters
            .iter()
            .flat_map(|parameter| parameter.slots.iter())
            .map(|slot| slot.n_bytes);
        let shared = self.shared.iter().map(|slot| slot.n_bytes);
        parameters.chain(shared).fold(0, u64::saturating_add)
    }

    /// Parameters no optimizer in this run can write, by name.
    pub fn unwritable(&self) -> Vec<&str> {
        self.parameters
            .iter()
            .filter(|parameter| parameter.optimizer.is_none())
            .map(|parameter| parameter.name.as_str())
            .collect()
    }

    /// The `(parameter, slot)` rows this plan declares, the shape the runtime's
    /// live table is compared against.
    pub fn slot_rows(&self) -> Vec<(&str, &PlannedSlot)> {
        self.parameters
            .iter()
            .flat_map(|parameter| {
                parameter
                    .slots
                    .iter()
                    .map(move |slot| (parameter.name.as_str(), slot))
            })
            .collect()
    }

    /// The `(owner, slot)` rows of the shared scope, in the same shape.
    pub fn shared_rows(&self) -> Vec<(&str, &SharedSlot)> {
        self.shared
            .iter()
            .map(|slot| (slot.owner.as_str(), slot))
            .collect()
    }

    /// Refuses a live shared table that is not the declared one.
    ///
    /// `live` is `(owner, slot, n_bytes)`, matched by identity in both
    /// directions like [`Self::check_live`]: the shared scope is allocated per
    /// owner in the optimizer graph's order, and restore matches on the same
    /// keys.
    pub fn check_live_shared(&self, live: &[(String, String, u64)]) -> Result<()> {
        let declared = self.shared_rows();
        for (owner, slot) in &declared {
            let found = live
                .iter()
                .find(|(live_owner, live_slot, _)| live_owner == owner && live_slot == slot.slot);
            let Some((_, _, live_bytes)) = found else {
                return Err(Error::runtime(format!(
                    "optimizer {} declares a shared '{}' slot for '{owner}' that the runtime \
                     did not allocate",
                    self.chosen, slot.slot
                )));
            };
            if slot.n_bytes != *live_bytes {
                return Err(Error::runtime(format!(
                    "shared optimizer slot {owner}/{} was declared as {} byte(s) and \
                     allocated as {live_bytes}",
                    slot.slot, slot.n_bytes
                )));
            }
        }
        for (owner, slot, _) in live {
            if !declared
                .iter()
                .any(|(declared_owner, declared)| declared_owner == owner && declared.slot == slot)
            {
                return Err(Error::runtime(format!(
                    "the runtime allocated a shared '{slot}' slot for '{owner}' that \
                     optimizer {} does not declare",
                    self.chosen
                )));
            }
        }
        Ok(())
    }

    /// Refuses a live parameter table that is not the declared one, naming the
    /// first row that disagrees.
    ///
    /// `live` is `(owner, slot, n_bytes)`. Compared by identity, never by
    /// index: the two tables follow different node orders, and restore matches
    /// on the same keys.
    pub fn check_live(&self, live: &[(String, String, u64)]) -> Result<()> {
        let declared = self.slot_rows();
        for (owner, slot) in &declared {
            let found = live
                .iter()
                .find(|(live_owner, live_slot, _)| live_owner == owner && live_slot == slot.slot);
            let Some((_, _, live_bytes)) = found else {
                return Err(Error::runtime(format!(
                    "optimizer {} declares a '{}' slot for '{owner}' that the runtime did not \
                     allocate",
                    self.chosen, slot.slot
                )));
            };
            if slot.n_bytes != *live_bytes {
                return Err(Error::runtime(format!(
                    "optimizer slot {owner}/{} was declared as {} byte(s) and allocated as \
                     {live_bytes}",
                    slot.slot, slot.n_bytes
                )));
            }
        }
        for (owner, slot, _) in live {
            if !declared
                .iter()
                .any(|(declared_owner, declared)| declared_owner == owner && declared.slot == slot)
            {
                return Err(Error::runtime(format!(
                    "the runtime allocated a '{slot}' slot for '{owner}' that optimizer {} \
                     does not declare",
                    self.chosen
                )));
            }
        }
        Ok(())
    }
}
