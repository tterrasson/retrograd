//! The frozen copy of the policy a `snapshot` judge reads:
//! [`SnapshotJudge`] - a per-row adapter of the run's own generation context
//! when that context can serve the strategy, a separate forward-only engine
//! on the same GGUF otherwise.

use std::path::{Path, PathBuf};

use retrograd_core::{Error, Result, TrainConfig};
use retrograd_engine::{AdapterId, SnapshotSource, Trainer};

/// Whether a `snapshot` judge's frozen policy can be a per-row adapter of the
/// run's own generation context: the context must exist (multi-sequence or
/// fast sampling), and the strategy must only generate - `pointwise_logprob`
/// scores labels teacher-forced on the training context, which per-row
/// adapters never reach. The memory planner reads the same rule.
pub fn snapshot_on_generation_context(training: &TrainConfig, pointwise: bool) -> bool {
    !pointwise
        && (training.effective_generation_concurrency() > 1
            || training.fast_generation_context
            || training.generation_batch != 0)
}

/// Where the frozen copy lives.
enum Frozen {
    /// A per-row adapter of the run's generation context, once taken.
    Adapter(Option<AdapterId>),
    /// A separate forward-only engine on the same GGUF, with the snapshot
    /// exported to `dir` and loaded on top.
    Engine { engine: Box<Trainer>, dir: PathBuf },
}

/// The frozen copy of the policy a `snapshot` judge reads.
///
/// Wherever it can, the snapshot is a second adapter on the run's own base:
/// the trained adapter's tensors are copied, device to device and without a
/// file, into a per-row adapter of the generation context, and the judge
/// generates under it - no second copy of the base weights, and the trained
/// adapter is never toggled. Otherwise (a `pointwise_logprob` strategy, or a
/// run with no dedicated generation context) it is one more copy of the base
/// weights in a forward-only engine owned here, loaded with the adapter
/// exported every `refresh_every` updates. Either way it is never the run's
/// anchor: replacing that would change the KL term, so `with_weights` is
/// handed the snapshot explicitly.
pub struct SnapshotJudge {
    frozen: Frozen,
    refresh_every: u32,
    next_refresh: u32,
    version: u64,
    fingerprint: String,
}

impl SnapshotJudge {
    /// Refused when the run trains base weights: a snapshot copies *the
    /// adapter*, and there is no frozen base to copy it onto. `dir` is where
    /// a separate engine's exports go; the per-row form writes no file.
    pub fn new(
        model_path: impl AsRef<Path>,
        training: &TrainConfig,
        refresh_every: u32,
        dir: Option<PathBuf>,
        pointwise: bool,
    ) -> Result<Self> {
        if refresh_every == 0 {
            return Err(Error::config(
                "the local judge's snapshot refresh_every must be at least one update",
            ));
        }
        if training.trainable.policy.trains_base_weights() {
            return Err(Error::config(
                "a snapshot judge copies the trained adapter onto a frozen base, and this run \
                 trains its base weights, so there is no frozen base to copy onto: use \
                 weights = \"reference\", or wait for a full frozen copy of the base",
            ));
        }
        let frozen = if snapshot_on_generation_context(training, pointwise) {
            Frozen::Adapter(None)
        } else {
            let dir = dir.ok_or_else(|| {
                Error::config("snapshot judge weights need a directory for the frozen adapters")
            })?;
            std::fs::create_dir_all(&dir)?;
            // Forward-only, like the reference anchor: no adapter yet, no
            // backward graph, no optimizer state - weights plus KV, and the
            // rest of the geometry travels from the run so the judge scores
            // the same shapes.
            let engine = Trainer::new(
                model_path,
                TrainConfig {
                    device: training.device,
                    n_ctx: training.n_ctx,
                    n_batch: training.n_batch,
                    n_ubatch: training.n_ubatch,
                    n_seq_max: training.n_seq_max,
                    generation_concurrency: training.generation_concurrency,
                    generation_batch: training.generation_batch,
                    fast_generation_context: training.fast_generation_context,
                    generation_kv_dtype: training.generation_kv_dtype,
                    threads: training.threads,
                    kv_dtype: training.kv_dtype,
                    ..TrainConfig::default()
                },
            )?;
            Frozen::Engine {
                engine: Box::new(engine),
                dir,
            }
        };
        Ok(Self {
            frozen,
            refresh_every,
            next_refresh: 0,
            version: 0,
            fingerprint: String::new(),
        })
    }

    /// Whether the snapshot is a per-row adapter of the run's own generation
    /// context rather than a separate engine.
    pub fn on_generation_context(&self) -> bool {
        matches!(self.frozen, Frozen::Adapter(_))
    }

    /// The snapshot as [`Trainer::with_weights`] takes it; `None` before the
    /// first refresh.
    pub fn source(&mut self) -> Option<SnapshotSource<'_>> {
        match &mut self.frozen {
            Frozen::Adapter(id) => id.map(SnapshotSource::Adapter),
            Frozen::Engine { engine, .. } => Some(SnapshotSource::Engine(engine)),
        }
    }

    /// The separate engine holding the snapshot, when it is one.
    pub fn engine(&mut self) -> Option<&mut Trainer> {
        match &mut self.frozen {
            Frozen::Engine { engine, .. } => Some(engine),
            Frozen::Adapter(_) => None,
        }
    }

    /// The identity of the frozen weights currently loaded: unique per
    /// refresh, so a verdict cache keyed on it never reads a previous one.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    /// Freezes the policy's current adapter. A per-row snapshot replaces the
    /// previous one in place (it is unloaded before the copy is taken, so the
    /// peak holds one); an engine snapshot goes through one adapter on disk,
    /// the previous export superseded, not kept.
    pub fn refresh(&mut self, policy: &mut Trainer) -> Result<()> {
        match &mut self.frozen {
            Frozen::Adapter(id) => {
                let taken = policy.generation_adapter_snapshot(id.take(), 1.0)?;
                *id = Some(taken);
                self.fingerprint = format!("generation-adapter-{}", self.version + 1);
            }
            Frozen::Engine { engine, dir } => {
                let path = dir.join("judge-snapshot.gguf");
                policy.save_lora(&path)?;
                engine.load_lora(&path)?;
                self.fingerprint = retrograd_checkpoint::fingerprint_file(&path)?;
            }
        }
        self.version += 1;
        Ok(())
    }

    /// Refreshes when `update` has reached the next boundary. The first call -
    /// before any collection - freezes the starting policy, so every update is
    /// judged by one immutable version of the weights.
    pub fn maybe_refresh(&mut self, update: u32, policy: &mut Trainer) -> Result<()> {
        if update >= self.next_refresh {
            self.refresh(policy)?;
            self.next_refresh = update.saturating_add(self.refresh_every);
        }
        Ok(())
    }
}
