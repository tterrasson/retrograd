//! Which optimizer a run uses, and what persistent state that costs.
//!
//! The half of the optimizer contract that can be decided before a graph
//! exists: the choice itself, its per-parameter policy, its **slot
//! definitions**, and the state-bytes formula the planner needs. The
//! executable half (the slot initializer and `build_step`) lives in the
//! runtime, because it needs a kernel.
//!
//! [`OptimizerPlan`] declares the slot table from the resolved trainable set
//! before the graph exists, so it can be compared against the table the
//! runtime actually allocates after `llama_opt_init`.
//!
//! Nothing here allocates. `state_bytes` is a storage formula, not a fit
//! guarantee: backend alignment, padding, the AdamW fallback of an ineligible
//! tensor and the optimizer's own scratch are added by the caller that knows
//! them.
//!
//! One file per algorithm: `adamw`, `sgd`, `muon` and `gefen` each own their
//! hyperparameter table, their slot definitions, their eligibility rule and
//! their state-bytes formula. The shared vocabulary lives in `hyperparameters`
//! (the declared knobs and the values one run carries), `slots` (the
//! persistent slot declarations) and `plan` (the resolved state table).
//! [`OptimizerKind`] itself and the methods that dispatch over the algorithms
//! live here.

mod adamw;
mod gefen;
mod hyperparameters;
mod muon;
mod plan;
mod sgd;
mod slots;
#[cfg(test)]
mod tests;

use std::fmt;

use crate::error::{Error, Result};
use crate::trainable::{TensorDtype, TensorRole, TrainableEntry, TrainableSet};

pub use gefen::{
    GEFEN_CODEBOOK_LEVELS, GEFEN_DEFAULT_BLOCK_SIZE, GEFEN_DEFAULT_MIN_NUMEL,
    GEFEN_ZERO_BLOCK_INDEX, GefenLayout, GefenVariant,
};
pub use hyperparameters::{
    HyperparameterBound, HyperparameterDefinition, HyperparameterValue, HyperparameterVector,
};
pub use plan::{OptimizerPlan, PlannedParameter, PlannedSlot, SharedSlot};
pub use slots::{
    MASTER_SLOT, SlotDefinition, SlotDtype, SlotInit, SlotShape, master_slot_definition,
};

/// The optimizers a document may name.
///
/// `AdamW` is the default and stays the default: an experimental optimizer does
/// not become a recommended fine-tuning default because its memory formula is
/// attractive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OptimizerKind {
    #[default]
    AdamW,
    /// llama.cpp's existing SGD semantics: no persistent state, but still a
    /// step counter and a schedule. "No slots" and "not initialized" are
    /// different states, and a resume must not confuse them.
    Sgd,
    /// Orthogonalized momentum on eligible hidden base matrices, AdamW
    /// everywhere else.
    Muon,
    /// Fixed-block Gefen, under the layout the run declared. The variant is
    /// part of the value because it selects a slot table rather than scaling
    /// an update: two runs that differ only in it keep different state.
    Gefen(GefenLayout),
}

impl OptimizerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AdamW => "adamw",
            Self::Sgd => "sgd",
            Self::Muon => "muon",
            Self::Gefen(_) => "gefen",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "adamw" | "adam_w" => Ok(Self::AdamW),
            "sgd" => Ok(Self::Sgd),
            "muon" => Ok(Self::Muon),
            // The variant is a separate key: shared_v is what a document that
            // names only "gefen" gets, and it is the one available first.
            "gefen" => Ok(Self::Gefen(GefenLayout::default())),
            other => Err(Error::config(format!(
                "training.optimizer must be adamw, sgd, muon or gefen; got '{other}'"
            ))),
        }
    }

    /// The integer the C `retro_train_config.optimizer` carries: `0` AdamW,
    /// `1` SGD, `2` Muon, `3` Gefen. Gefen's variant travels in its own field.
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::AdamW => 0,
            Self::Sgd => 1,
            Self::Muon => 2,
            Self::Gefen(_) => 3,
        }
    }

    /// Reads back what a runtime or a checkpoint recorded. An unknown value is
    /// an error rather than a default: "the optimizer this run used" is not a
    /// field that may be guessed.
    /// `gefen` is read together with its variant, because the name alone does
    /// not say which slot table the runtime allocated - and building a plan
    /// against the other one would compare two different layouts row by row.
    /// The value is ignored for every other optimizer.
    pub fn from_ffi(value: i32, gefen_variant: i32) -> Result<Self> {
        match value {
            0 => Ok(Self::AdamW),
            1 => Ok(Self::Sgd),
            2 => Ok(Self::Muon),
            3 => Ok(Self::Gefen(GefenLayout {
                variant: GefenVariant::from_ffi(gefen_variant)?,
                ..GefenLayout::default()
            })),
            other => Err(Error::runtime(format!(
                "the runtime reported optimizer {other}, which this build does not know"
            ))),
        }
    }

    /// The version of this optimizer's layout: its slot table and the
    /// arithmetic of its update. Recorded beside the optimizer's name in the
    /// checkpoint and compared on resume, because the name alone does not pin
    /// what a slot payload means.
    ///
    /// Gefen's two variants are the one fork: they are two slot tables under
    /// one name, so the variant moves this number and a `quantized_m` payload
    /// cannot be restored into a `shared_v` run by accident.
    pub fn layout_version(self) -> u32 {
        match self {
            Self::AdamW | Self::Sgd | Self::Muon => 1,
            Self::Gefen(layout) => match layout.variant {
                GefenVariant::SharedV => 1,
                GefenVariant::QuantizedM => 2,
            },
        }
    }

    /// The same number for a parameter that keeps an F32 master copy.
    ///
    /// A master copy adds a slot, so it is a different slot table under the
    /// same optimizer name and moves the version the same way. The numbering
    /// is per optimizer, so this never collides with another optimizer's.
    pub fn layout_version_with_master(self, master_weights: bool) -> u32 {
        self.layout_version() + u32::from(master_weights)
    }

    /// The hyperparameters this optimizer's update reads, with their defaults
    /// and the range each one is valid in.
    ///
    /// Every layout declares `learning_rate`, `weight_decay` and
    /// `max_grad_norm`; the rest are the optimizer's own. Structural values
    /// (block size, iteration count, codebook width) stay integers: a power of
    /// two is not a property a float has.
    pub fn hyperparameters(self) -> &'static [HyperparameterDefinition] {
        match self {
            Self::AdamW => adamw::hyperparameters(),
            Self::Sgd => sgd::hyperparameters(),
            Self::Muon => muon::hyperparameters(),
            Self::Gefen(layout) => gefen::hyperparameters(layout),
        }
    }

    /// This optimizer's hyperparameters at their declared defaults, ready to
    /// be overwritten with the values a run configures.
    pub fn declared_hyperparameters(self) -> HyperparameterVector {
        HyperparameterVector {
            optimizer: self,
            values: self
                .hyperparameters()
                .iter()
                .map(|declared| (declared.name, declared.default))
                .collect(),
        }
    }

    /// The optimizer's declarative description: identity, layout version,
    /// slot tables and hyperparameters. No graphs, so it exists before any
    /// kernel does.
    pub fn descriptor(self) -> OptimizerDescriptor {
        OptimizerDescriptor {
            id: self.as_str(),
            layout_version: self.layout_version(),
            slots: self.slot_definitions(),
            shared_slots: self.shared_slot_definitions(),
            hyperparameters: self.hyperparameters(),
        }
    }

    /// The Gefen layout this choice declares, for a caller that has to spell
    /// the structural values on the wire. `None` for every other optimizer,
    /// which is what "these keys belong to one section" means at the type.
    pub fn gefen_layout(self) -> Option<GefenLayout> {
        match self {
            Self::Gefen(layout) => Some(layout),
            _ => None,
        }
    }

    /// The persistent per-parameter slots this optimizer keeps, in the order the
    /// state API enumerates them.
    ///
    /// SGD's empty list is the case worth naming: *no slot* and *no optimizer*
    /// are different states. An SGD run still has a step counter, a schedule
    /// and an RNG state, and a resume that concluded "no slots, so nothing was
    /// initialized" would silently restart the schedule from zero.
    ///
    /// Gefen's rows are declared with their block shape and byte widths even
    /// though nothing can allocate them yet.
    pub fn slot_definitions(self) -> Vec<SlotDefinition> {
        match self {
            Self::AdamW => adamw::slot_definitions(),
            Self::Sgd => sgd::slot_definitions(),
            Self::Muon => muon::slot_definitions(),
            Self::Gefen(layout) => gefen::slot_definitions(layout),
        }
    }

    /// Slot names alone, for a caller that compares a table without allocating one.
    pub fn slot_names(self) -> Vec<&'static str> {
        self.slot_definitions()
            .into_iter()
            .map(|slot| slot.name)
            .collect()
    }

    /// State kept once per *owner* rather than per parameter, e.g. a codebook.
    ///
    /// Empty for everything this build can run; the scope exists in the
    /// checkpoint at length zero.
    pub fn shared_slot_definitions(self) -> Vec<SlotDefinition> {
        match self {
            Self::AdamW | Self::Sgd | Self::Muon => Vec::new(),
            Self::Gefen(layout) => gefen::shared_slot_definitions(layout),
        }
    }

    /// Whether this optimizer's update step can write a parameter of this dtype.
    ///
    /// Beside [`Self::is_eligible`] and a different question: eligibility asks
    /// whether this optimizer is the right one for the parameter, this asks
    /// whether its kernel can touch it at all. The Muon and Gefen steps are
    /// F32-only while AdamW and SGD write F32, F16 and BF16, and F16 is the
    /// default adapter storage. Which backend carries a kernel is
    /// [`crate::base_dtype::BASE_DTYPE_TABLE`]'s job, not this one.
    ///
    /// A `false` is a refusal in a single-optimizer run and a fallback in a
    /// mixed one; see [`Self::assign`].
    pub fn supports_dtype(self, dtype: &TensorDtype) -> bool {
        match self {
            // Both store their update with rounding, so both take the two
            // half-precision grids beside F32.
            Self::AdamW | Self::Sgd => matches!(
                dtype,
                TensorDtype::F32 | TensorDtype::F16 | TensorDtype::BF16
            ),
            // F32 only: Muon's Newton-Schulz orthogonalization and Gefen's
            // first-moment estimate are already approximations, and a rounded
            // store would stack a second on them.
            Self::Muon | Self::Gefen(_) => matches!(dtype, TensorDtype::F32),
        }
    }

    /// The optimizer a run under this choice falls back to for a parameter it
    /// does not own.
    ///
    /// AdamW: widest dtype table, no eligibility rule. AdamW and SGD have no
    /// fallback of their own: they are chosen for the whole run, and silently
    /// running part of it on another optimizer would publish a trajectory the
    /// document did not ask for.
    pub fn fallback(self) -> Option<Self> {
        match self {
            Self::AdamW | Self::Sgd => None,
            Self::Muon | Self::Gefen(_) => Some(Self::AdamW),
        }
    }

    /// The optimizer that actually owns this parameter, or `None` when nothing
    /// in this run's policy can write it.
    ///
    /// Checks eligibility first, then dtype: a tensor can be eligible by role
    /// but still one this kernel cannot touch, and answering with this
    /// optimizer there would assign an update that aborts inside the step.
    ///
    /// `None` is a refusal the caller raises by name; never substituted.
    pub fn assign(self, entry: &TrainableEntry) -> Option<Self> {
        if self.is_eligible(entry) && self.supports_dtype(&entry.dtype) {
            return Some(self);
        }
        let fallback = self.fallback()?;
        fallback.supports_dtype(&entry.dtype).then_some(fallback)
    }

    /// Persistent state bytes for one parameter of `n_elements`, under this
    /// optimizer, assuming the parameter is eligible for it.
    ///
    /// AdamW keeps two F32 tensors (`8N`), SGD keeps none, Muon one F32
    /// momentum (`4N`). Gefen is shaped per block and has no single-parameter
    /// closed form here; it is refused rather than approximated.
    fn eligible_state_bytes(self, n_elements: u64) -> u64 {
        match self {
            Self::AdamW => adamw::state_bytes(n_elements),
            Self::Sgd => sgd::state_bytes(n_elements),
            Self::Muon => muon::state_bytes(n_elements),
            Self::Gefen(layout) => gefen::state_bytes(layout, n_elements),
        }
    }

    /// Persistent state bytes for `n_elements` of *adapter* factors, through
    /// the same eligibility rule [`Self::state_bytes`] applies.
    ///
    /// The entry point for the planner, which sizes an adapter analytically -
    /// from the model's geometry and the target set - and never materializes a
    /// factor to hand to [`Self::state_bytes`]. Sharing the arithmetic is what
    /// keeps its budget and the runtime's report from drifting apart, and
    /// without it the planner would spell AdamW's `8N` a second time and
    /// over-budget every SGD run by the whole optimizer.
    ///
    /// Adapter-only because a *base* parameter's eligibility depends on its
    /// shape, not only on its family: Muon takes hidden matrices, and an
    /// element count cannot say whether one is. A caller that has the resolved
    /// set uses [`Self::state_bytes`], which does.
    pub fn adapter_state_bytes(self, n_elements: u64) -> u64 {
        // The eligibility predicates read only `role`, `name` and the shape,
        // and for a LoRA factor the first two already decide. A synthetic entry
        // rather than a second copy of those rules: two spellings of "is this
        // parameter eligible" is the drift this method exists to stop.
        let factor = TrainableEntry {
            name: "adapter.lora_a".to_string(),
            role: TensorRole::LoraA,
            // Synthetic geometry only; budget arithmetic retains the full u64.
            ne: [i64::try_from(n_elements).unwrap_or(i64::MAX), 1, 1, 1],
            dtype: crate::trainable::TensorDtype::F32,
            n_elements,
            n_bytes: n_elements.saturating_mul(4),
            storage_id: 0,
        };
        self.assign(&factor)
            .unwrap_or(Self::AdamW)
            .eligible_state_bytes(n_elements)
    }

    /// Whether this entry is eligible for the optimizer, or falls back to AdamW.
    ///
    /// Muon's v1 policy is *role*, not rank: hidden base matrices with exactly
    /// two non-trivial logical dimensions. Embeddings, the LM head, norms and
    /// biases are excluded because of what they are, and LoRA factors stay on
    /// AdamW - orthogonalizing `A` and `B` separately is not orthogonalizing
    /// `BA`, so it is a separate experiment rather than a free extension.
    pub fn is_eligible(self, entry: &TrainableEntry) -> bool {
        match self {
            Self::AdamW | Self::Sgd => true,
            Self::Muon => muon::is_eligible(entry),
            Self::Gefen(layout) => gefen::is_eligible(layout, entry),
        }
    }

    /// Persistent optimizer state for a whole resolved set, with the AdamW
    /// fallback of every ineligible tensor included.
    ///
    /// The fallback is part of the total on purpose: an optimizer whose ratio
    /// only holds for the tensors it accepts reports a figure no run ever pays.
    pub fn state_bytes(self, set: &TrainableSet) -> u64 {
        self.state_bytes_with_master(set, false)
    }

    /// The same total, counting the F32 master copy of every half-precision
    /// parameter when the run keeps one: four bytes per element, on top of the
    /// optimizer's own slots.
    ///
    /// A separate entry point rather than a flag in [`Self::state_bytes`]: the
    /// master copy belongs to the run's layout, not to the optimizer.
    pub fn state_bytes_with_master(self, set: &TrainableSet, master_weights: bool) -> u64 {
        set.entries
            .iter()
            .map(|entry| {
                // An entry nothing can write is priced as AdamW, not free.
                let slots = self
                    .assign(entry)
                    .unwrap_or(Self::AdamW)
                    .eligible_state_bytes(entry.n_elements);
                let master = master_weights
                    .then(|| master_slot_definition(&entry.dtype))
                    .flatten()
                    .map_or(0, |slot| slot.resolve(entry).n_bytes);
                slots.saturating_add(master)
            })
            .fold(0, u64::saturating_add)
    }

    /// The persistent state table this run would allocate, declared from the
    /// resolved set alone, to be compared against the table the runtime
    /// allocates after `llama_opt_init`.
    pub fn plan(self, set: &TrainableSet) -> OptimizerPlan {
        self.plan_with(set, |entry| self.assign(entry))
    }

    /// The same table for a run that keeps an F32 master copy of every
    /// half-precision parameter. The master slot rides each parameter's slot
    /// list, last, where the allocator puts it, so the plan and the live
    /// table stay row-for-row comparable.
    pub fn plan_with_master(
        self,
        set: &TrainableSet,
        master_weights: bool,
        owner_of: impl Fn(&TrainableEntry) -> Option<Self>,
    ) -> OptimizerPlan {
        let mut plan = self.plan_with(set, owner_of);
        if !master_weights {
            return plan;
        }
        for (parameter, entry) in plan.parameters.iter_mut().zip(&set.entries) {
            // `plan_with` emits one row per entry, in order; the pairing is
            // checked, not assumed, since a mismatch would give one parameter
            // another's dtype.
            debug_assert_eq!(parameter.name, entry.name);
            // A parameter no optimizer can write gets no slots at all, master
            // copy included.
            if parameter.optimizer.is_none() {
                continue;
            }
            if let Some(master) = master_slot_definition(&entry.dtype) {
                parameter.slots.push(master.resolve(entry));
            }
        }
        plan
    }

    /// The same table, but with the owner of each parameter given explicitly
    /// instead of derived from this optimizer's own policy.
    pub fn plan_with(
        self,
        set: &TrainableSet,
        owner_of: impl Fn(&TrainableEntry) -> Option<Self>,
    ) -> OptimizerPlan {
        let mut parameters = Vec::with_capacity(set.entries.len());
        for entry in &set.entries {
            let owner = owner_of(entry);
            let slots = owner
                .map(|owner| {
                    owner
                        .slot_definitions()
                        .into_iter()
                        .map(|slot| slot.resolve(entry))
                        .collect()
                })
                .unwrap_or_default();
            parameters.push(PlannedParameter {
                name: entry.name.clone(),
                optimizer: owner,
                slots,
            });
        }
        // One shared row per owner that owns something, in first-seen order.
        let mut owners: Vec<OptimizerKind> = Vec::new();
        for parameter in &parameters {
            if let Some(owner) = parameter.optimizer
                && !owners.contains(&owner)
            {
                owners.push(owner);
            }
        }
        let shared = owners
            .iter()
            .flat_map(|owner| {
                owner
                    .shared_slot_definitions()
                    .into_iter()
                    .map(|slot| SharedSlot {
                        owner: *owner,
                        slot: slot.name,
                        dtype: slot.dtype,
                        n_elements: slot.shared_elements(),
                        n_bytes: slot.shared_elements().saturating_mul(slot.dtype.bytes()),
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        OptimizerPlan {
            chosen: self,
            parameters,
            shared,
        }
    }
}

/// The declarative description of one optimizer, assembled from the tables
/// above rather than stored: one definition, one reader.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerDescriptor {
    /// The name a document writes and a checkpoint records.
    pub id: &'static str,
    /// The slot layout version, see [`OptimizerKind::layout_version`].
    pub layout_version: u32,
    pub slots: Vec<SlotDefinition>,
    pub shared_slots: Vec<SlotDefinition>,
    pub hyperparameters: &'static [HyperparameterDefinition],
}

impl fmt::Display for OptimizerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
