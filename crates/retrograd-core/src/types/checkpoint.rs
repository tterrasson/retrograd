//! Checkpoint contracts: retained-activation precision and stride, run progress, checkpoint metadata, resume info, artifact policy.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::dataset::Dataset;

/// Storage precision for the layer outputs retained by gradient checkpointing.
///
/// A 16-bit checkpoint halves that term, and would halve the host-transfer traffic
/// if activation offloading were combined with it. It is opt-in, and not merely
/// because it breaks bit-parity: measurement on the CPU fixture shows a 16-bit
/// checkpoint perturbs the LoRA update by roughly its own relative precision
/// (~1e-3), which is about four orders of magnitude more than the F32 recompute's
/// reassociation error. Neither F16 nor BF16 was clearly better at that scale. So
/// this trades a real amount of gradient fidelity for memory - appropriate when a
/// run would not otherwise fit, not a free win.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum CheckpointDtype {
    /// Keep the checkpoints as the forward built them. No casts are inserted, so
    /// the recompute stays bit-exact.
    #[default]
    F32,
    /// 10-bit mantissa, 5-bit exponent.
    F16,
    /// 8-bit mantissa with F32's exponent range, so it cannot overflow on a wide
    /// residual stream the way F16 can on a larger model than the test fixture.
    Bf16,
}

impl CheckpointDtype {
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 2,
        }
    }
}

/// Checkpoint stride for a model whose depth is not known yet.
///
/// `checkpoint_stride_for(16)`. Callers that do know the depth - the resolver
/// does - should use that function instead; this is the value the struct
/// default has to name before any model is loaded.
pub const DEFAULT_CHECKPOINT_STRIDE: u32 = 4;

/// Layers per activation checkpoint that minimise the retained term.
///
/// With one checkpoint every `s` layers, the backward holds `n_layer / s` layer
/// boundaries plus the working set of the one segment it is recomputing, so the
/// peak goes as `n_layer / s + s`. That is smallest at `s = sqrt(n_layer)`, and
/// the extra compute is one forward pass either side of it - a stride is a
/// memory choice, not a compute one: values near one maximize the boundary term
/// for the same amount of recomputation.
pub fn checkpoint_stride_for(n_layer: u32) -> u32 {
    (n_layer as f64).sqrt().round().max(1.0) as u32
}

/// Logical position in the training run. Counters are those of the *next* step
/// to execute, so a resume neither replays nor skips work.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Progress {
    pub version: u32,
    /// Next epoch (SFT) or next update (PPO/GRPO), zero-based.
    pub epoch: u64,
    /// Next optimizer step.
    pub global_step: u64,
    /// Next row/prompt cursor inside the dataset pass.
    pub cursor: u64,
    pub algorithm: String,
    pub phase: String,
    /// Best held-out value seen so far, for early stopping.
    pub best_eval: Option<f64>,
    pub stale_evaluations: u32,
    /// State of GRPO's adaptive KL controller at the next update boundary.
    /// Other algorithms leave it unset.
    #[serde(default)]
    pub kl_multiplier: Option<f32>,
}

/// What the loader does when an `artifacts/` entry is missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactPolicy {
    /// Resuming without it is an error.
    Required,
    /// The algorithm can rebuild it.
    Recreatable,
    /// Reporting only.
    Ignorable,
}

/// What the caller contributes to a checkpoint: everything the runtime cannot
/// know on its own. The optimizer, scheduler, and RNG state are read from the
/// runtime instead.
#[derive(Clone, Debug)]
pub struct CheckpointMetadata {
    /// `step-000000000123` or `best`; also names the adapter GGUF.
    pub checkpoint_id: String,
    pub algorithm: String,
    /// Fingerprint of all settings that can change the continued trajectory.
    pub trajectory_signature: String,
    /// Coarsest unit a resume may restart at, e.g. `epoch` or `update`.
    pub resume_boundary: String,
    /// `constant`, `linear`, or `cosine`.
    pub scheduler_kind: String,
    pub warmup_steps: u64,
    pub progress: Progress,
    pub dataset: Dataset,
    pub seeds: BTreeMap<String, u64>,
    /// Per-algorithm extras written under `artifacts/`, with the policy the
    /// loader must apply when one is missing.
    pub artifacts: BTreeMap<String, (ArtifactPolicy, Vec<u8>)>,
    /// Base model, for the size recorded in the manifest.
    pub model_path: PathBuf,
}

/// What a restored checkpoint tells the driver: where to resume, and with what.
#[derive(Clone, Debug)]
pub struct ResumeInfo {
    /// The adapter GGUF that was loaded, when the checkpoint carried one.
    pub adapter: Option<PathBuf>,
    /// The trainable bundle whose base values were restored, when the
    /// checkpoint carried one. Independent of `adapter`: a hybrid resume has
    /// both, a LoRA resume only the first.
    pub trainable: Option<PathBuf>,
    pub progress: Progress,
    pub dataset: Dataset,
    pub seeds: BTreeMap<String, u64>,
    pub artifacts: BTreeMap<String, Vec<u8>>,
    /// Whether the optimizer graph existed when the checkpoint was written, and
    /// so whether its step counter, schedule and RNG state were restored.
    pub had_optimizer_graph: bool,
    /// How many persistent optimizer slots were written back.
    ///
    /// Zero is two different things and `had_optimizer_graph` is what tells
    /// them apart: an optimizer that keeps no state at all, or a checkpoint
    /// taken before the first step. Neither may be read as the other.
    pub restored_optimizer_slots: usize,
}

impl ResumeInfo {
    /// Next optimizer step to execute.
    pub fn global_step(&self) -> u64 {
        self.progress.global_step
    }

    /// Next epoch (SFT) or update (PPO/GRPO), zero-based.
    pub fn epoch(&self) -> u64 {
        self.progress.epoch
    }
}
