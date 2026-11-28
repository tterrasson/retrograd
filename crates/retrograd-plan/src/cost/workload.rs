//! What the run does with the model beyond what `retrograd_core::TrainConfig`
//! says, and the per-machine calibration factors applied to the two terms static
//! analysis cannot predict to the MiB.

/// What the run does with the model, beyond what [`retrograd_core::TrainConfig`]
/// says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadKind {
    /// One teacher-forced pass per row. No sampling, no rollout buffers.
    Sft,
    /// PPO or GRPO: sampling into a dedicated generation context, then a packed
    /// optimizer step over the rollouts.
    ///
    /// How many sequences decode at once is `training.generation_concurrency`,
    /// read from the configuration rather than duplicated here: it is a lever,
    /// and two copies of a lever's value drift.
    Rollout {
        /// Rollouts held in host memory for one update.
        rollouts_per_update: u64,
    },
}

impl WorkloadKind {
    /// Whether the optimizer runs on the packed differentiable path, where
    /// `n_ubatch` is part of the calculation and not a free memory lever.
    pub fn is_packed(self) -> bool {
        matches!(self, Self::Rollout { .. })
    }
}

/// Everything the cost model needs that is neither geometry nor `TrainConfig`.
#[derive(Clone, Copy, Debug)]
pub struct Workload {
    pub kind: WorkloadKind,
    /// Prepared rows held on the host: `tokens` and `labels`, both `i32`.
    pub examples: u64,
    /// Device bytes the *other* models occupy beside the one being sized,
    /// for the whole run: distillation's teacher, the fixed-reference anchor,
    /// or both.
    ///
    /// A flat term rather than a second geometry, because both are
    /// forward-only: no adapter, no backward graph, no optimizer state. Their
    /// cost is weights plus KV, computed by the caller from each model's
    /// `ModelInfo`; the cost model here only ever sees one model.
    pub co_resident_bytes: u64,
}

/// Per-machine correction factors learned by calibration and applied to the two
/// terms static analysis cannot predict to the MiB.
///
/// One is the identity, which is what a machine with no calibration file yet
/// uses. They only ever scale up an estimate that measurement found too low; a
/// factor below one is honoured too, but the resolver never *lowers* a
/// configuration because of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    pub compute_scale: f64,
    pub scratch_scale: f64,
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            compute_scale: 1.0,
            scratch_scale: 1.0,
        }
    }
}
