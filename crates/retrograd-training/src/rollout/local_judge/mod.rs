//! The in-process judge transport: the RULER protocol executed on the
//! training thread's own model, with no HTTP hop and no async runtime in the
//! path.
//!
//! This is what makes self-judging possible: pointing an HTTP judge at the
//! served run deadlocks, because the request waits on the training thread
//! while that thread waits on the request. Here the judge's requests are
//! rendered with the model's own chat template, tokenized, sampled under the
//! selected weights and detokenized - all on the thread that owns the
//! [`Trainer`].
//!
//! Generation goes through the step-wise scheduler
//! ([`retrograd_infer::Scheduler`]) on the same decode backend the rollouts
//! use ([`ScheduledJudgeModel`]): the judge's requests are admitted, packed
//! and prefix-cached exactly like rollout requests, bounded by the same slot
//! and token budgets, on the trainer's own thread and with no weight update
//! able to interleave. A `snapshot` judge generates on the run's own
//! generation context, under a frozen per-row copy of the adapter; only when
//! that context cannot serve it does it keep a separate engine, and the
//! scheduler is then built over that engine, not over the run's.
//!
//! The pieces are kept apart on purpose, one per file: `model` is the model
//! surface the transport drives ([`JudgeModel`], implemented by [`Trainer`]
//! and by [`retrograd_infer::TrainerBackend`], faked in tests), `transport`
//! is the wave planning ([`plan_wave`]) and the in-process
//! [`LocalJudgeTransport`], `snapshot` owns the frozen copy of the weights a
//! `snapshot` judge reads ([`SnapshotJudge`]); this file wires them into the
//! protocol with [`LocalJudge`] and applies the same failure policy as the
//! HTTP path.

mod model;
#[cfg(test)]
mod pointwise_tests;
#[cfg(test)]
mod scheduled_tests;
mod snapshot;
#[cfg(test)]
mod tests;
mod transport;

pub use model::{JudgeModel, ScheduledJudgeModel};
pub use snapshot::{SnapshotJudge, snapshot_on_generation_context};
pub use transport::{LocalJudgeTransport, WavePlan, plan_wave};

use std::path::{Path, PathBuf};

use retrograd_agent_core::config::JudgeFailurePolicy;
use retrograd_agent_core::trajectory::TrajectoryGroup;
use retrograd_core::{Error, Result, SamplingParams, TrainConfig};
use retrograd_engine::{JudgeWeights, Trainer};
use retrograd_infer::TrainerBackend;
use retrograd_judge::{
    JudgeBatchMetrics, JudgeCacheMode, RULER_PROTOCOL_VERSION, RulerConfig, RulerJudge,
    apply_group_scores,
};
use retrograd_metrics::MetricValue;

use super::driver::scheduler_options;
use super::sampling::RowLayout;

// Reached by the test modules below through `use super::*`.
#[cfg(test)]
use retrograd_core::SamplingParamsV2;
#[cfg(test)]
use retrograd_judge::{JudgeRequest, JudgeTransport, JudgeTransportError};

/// The cache-key identity of a local judge: everything a cached verdict
/// depends on besides the prompt - the model file (which carries the template
/// and the tokenizer), the weights, the sampling parameters and budgets, and
/// the protocol version.
fn local_cache_identity(
    model_fingerprint: &str,
    weights: JudgeWeights,
    snapshot_fingerprint: &str,
    sampling: SamplingParams,
    max_new_tokens: u32,
    judge_reasoning_budget: Option<u32>,
) -> String {
    format!(
        "local|model={model_fingerprint}|weights={weights:?}|snapshot={snapshot_fingerprint}|\
         sampling={sampling:?}|max_new_tokens={max_new_tokens}|judge_budget={judge_reasoning_budget:?}|\
         protocol={RULER_PROTOCOL_VERSION}"
    )
}

/// Verifies that every `pointwise_logprob` label is a single token in the
/// context of the model's chat template, and refuses the run when one is not:
/// a multi-token label would give a truncated first-token probability, which
/// is not a verdict anyone configured.
fn verify_pointwise_labels<M: JudgeModel + ?Sized>(model: &mut M) -> Result<()> {
    let rendered = model.render_chat_text("ping")?;
    let base = model.tokenize_text(&rendered)?;
    for label in retrograd_judge::POINTWISE_LABELS {
        let full = model.tokenize_text(&format!("{rendered}{label}"))?;
        if !matches!(full.strip_prefix(base.as_slice()), Some([_])) {
            return Err(Error::invalid(format!(
                "the pointwise label '{label}' is not a single token in this template's context \
                 ({} tokens for '{label}'): choose labels the tokenizer keeps whole, or drop the \
                 pointwise_logprob strategy",
                full.len().saturating_sub(base.len())
            )));
        }
    }
    Ok(())
}

/// A judge that executes the RULER protocol in process, on the training
/// thread's model, under a chosen set of weights.
pub struct LocalJudge {
    judge: RulerJudge,
    weights: JudgeWeights,
    snapshot: Option<SnapshotJudge>,
    sampling: SamplingParams,
    max_new_tokens: u32,
    batch_len: usize,
    judge_reasoning_budget: Option<u32>,
    model_fingerprint: String,
    /// The run's training geometry, kept to size the judge's scheduler (slot
    /// count, generation batch, admission mode) exactly like the rollouts'.
    training: TrainConfig,
    /// Whether the strategy is `pointwise_logprob`, whose labels are verified
    /// once against the model's template before the first group is scored.
    pointwise: bool,
    labels_verified: bool,
}

impl LocalJudge {
    /// Builds the local judge around a RULER configuration (rubrics, strategy,
    /// context budgets, compaction - the transport fields are unused, the
    /// selection itself was validated at load).
    ///
    /// `snapshot` weights need `snapshot_dir` and `refresh_every`; the first
    /// is refused at preflight when the run trains base weights.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ruler: RulerConfig,
        weights: JudgeWeights,
        sampling: SamplingParams,
        max_new_tokens: u32,
        batch_len: usize,
        model_path: &Path,
        training: &TrainConfig,
        snapshot_dir: Option<PathBuf>,
        refresh_every: u32,
        judge_reasoning_budget: Option<u32>,
    ) -> Result<Self> {
        ruler.validate_declaration()?;
        if max_new_tokens == 0 {
            return Err(Error::invalid(
                "the local judge needs a positive generation budget",
            ));
        }
        if batch_len == 0 {
            return Err(Error::invalid(
                "the local judge needs a positive batch length (training.generation_concurrency)",
            ));
        }
        let pointwise = ruler.strategy == retrograd_judge::JudgeStrategy::PointwiseLogprob;
        let snapshot = match weights {
            JudgeWeights::Snapshot => Some(SnapshotJudge::new(
                model_path,
                training,
                refresh_every,
                snapshot_dir,
                pointwise,
            )?),
            _ => None,
        };
        let model_fingerprint = retrograd_checkpoint::fingerprint_file_cached(model_path)?;
        // The cache follows the weights: `policy` moves under every update, so
        // no verdict may be reused at all; `snapshot` is refreshed, so verdicts
        // live in memory only and are re-keyed on the snapshot fingerprint;
        // `base` and `reference` are stable and keep the configured disk cache.
        let (mode, identity) = match weights {
            JudgeWeights::Policy => (JudgeCacheMode::Disabled, String::new()),
            JudgeWeights::Snapshot => (
                JudgeCacheMode::Memory,
                local_cache_identity(
                    &model_fingerprint,
                    weights,
                    "none-yet",
                    sampling,
                    max_new_tokens,
                    judge_reasoning_budget,
                ),
            ),
            _ => (
                JudgeCacheMode::Persistent,
                local_cache_identity(
                    &model_fingerprint,
                    weights,
                    "",
                    sampling,
                    max_new_tokens,
                    judge_reasoning_budget,
                ),
            ),
        };
        let judge =
            RulerJudge::with_cache(ruler, mode, identity).map_err(retrograd_core::Error::from)?;
        Ok(Self {
            judge,
            weights,
            snapshot,
            sampling,
            max_new_tokens,
            batch_len,
            judge_reasoning_budget,
            model_fingerprint,
            training: training.clone(),
            pointwise,
            labels_verified: false,
        })
    }

    pub fn weights(&self) -> JudgeWeights {
        self.weights
    }

    /// Scores every group in order, on `trainer`, through the local transport.
    ///
    /// Groups are judged one after another - a single model serves them - and
    /// the failure policy, the dropped-fraction threshold and the batch
    /// metrics are applied exactly as the HTTP path applies them: an
    /// unparsable answer is a failed group, nothing else.
    pub fn score_groups(
        &mut self,
        trainer: &mut Trainer,
        groups: &mut [TrajectoryGroup],
        failure_policy: JudgeFailurePolicy,
        max_dropped_fraction: f32,
        drop_degenerate_groups: bool,
    ) -> Result<JudgeBatchMetrics> {
        if self.weights == JudgeWeights::Snapshot
            && self
                .snapshot
                .as_ref()
                .is_some_and(|snapshot| snapshot.version() == 0)
        {
            self.maybe_refresh_snapshot(0, trainer)?;
        }
        // An attached reference can be a different model file, with its own
        // template and tokenizer. Its identity, rather than the policy's,
        // determines whether a persistent verdict can be reused.
        if self.weights == JudgeWeights::Reference {
            let fingerprint = match trainer.reference_path() {
                Some(path) => retrograd_checkpoint::fingerprint_file_cached(path)?,
                None => self.model_fingerprint.clone(),
            };
            self.judge.set_cache_identity(local_cache_identity(
                &fingerprint,
                self.weights,
                "",
                self.sampling,
                self.max_new_tokens,
                self.judge_reasoning_budget,
            ));
        }
        // A pointwise judge reads its labels as single tokens of the model's
        // own template: verified once, here, under the selected weights, and
        // refused for the whole run rather than per group when they are not.
        if self.pointwise && !self.labels_verified {
            let snapshot = self.snapshot.as_mut().and_then(SnapshotJudge::source);
            trainer.with_weights(self.weights, snapshot, |model| {
                verify_pointwise_labels(model)
            })?;
            self.labels_verified = true;
        }
        self.score_groups_inner(
            trainer,
            groups,
            failure_policy,
            max_dropped_fraction,
            drop_degenerate_groups,
        )
    }

    fn score_groups_inner(
        &mut self,
        trainer: &mut Trainer,
        groups: &mut [TrajectoryGroup],
        failure_policy: JudgeFailurePolicy,
        max_dropped_fraction: f32,
        drop_degenerate_groups: bool,
    ) -> Result<JudgeBatchMetrics> {
        let judge = &self.judge;
        let sampling = self.sampling;
        let max_new_tokens = self.max_new_tokens;
        let batch_len = self.batch_len;
        let weights = self.weights;
        let budget = self.judge_reasoning_budget;
        let training = &self.training;
        let pointwise = self.pointwise;
        // One weights selection for the whole judging session, not one per
        // group: every request of the update runs under the same weights -
        // `base` included - and the snapshot's version is immutable for the
        // whole update. The scheduler lives and dies inside this call, on the
        // trainer's own thread, so no weight update can interleave with a
        // judge request.
        let snapshot = self.snapshot.as_mut().and_then(SnapshotJudge::source);
        // The protocol speaks the agent façade; the training loop speaks the
        // core one, and the two convert at this boundary with the class kept.
        let results = trainer.with_weights(weights, snapshot, |model| {
            model.with_reasoning_budget(budget, |model| {
                // Label scoring uses the training context, not the generation
                // pool. Keep its own context limit and avoid initializing a
                // scheduler for a strategy that never generates.
                if pointwise {
                    let mut transport =
                        LocalJudgeTransport::new(model, sampling, max_new_tokens, batch_len);
                    return Ok(groups
                        .iter()
                        .map(|group| judge.score_group_via(&mut transport, group))
                        .collect::<Vec<_>>());
                }
                // The judge's requests go through the same step-wise
                // scheduler as the rollouts, over the same backend (the
                // run's trainer - for `snapshot`, with the snapshot adapter
                // selected on its generation context, or the snapshot's own
                // engine when it has one), sized like the rollouts': same
                // slots, same generation batch, same admission mode.
                let layout = RowLayout::resolve(model, training)?;
                let options = scheduler_options(
                    layout.rollout_admission,
                    layout.generation_batch,
                    layout.generation_slots,
                    layout.generation_slots,
                );
                let mut model = ScheduledJudgeModel::new(TrainerBackend(model), options)?;
                // A listwise group is judged only once complete: each
                // group's waves are submitted in turn, and within a wave
                // freed slots are refilled from the queue.
                let mut results: Vec<
                    std::result::Result<Vec<retrograd_judge::Score>, retrograd_agent_core::Error>,
                > = Vec::with_capacity(groups.len());
                for group in groups.iter() {
                    let mut transport =
                        LocalJudgeTransport::new(&mut model, sampling, max_new_tokens, batch_len);
                    results.push(judge.score_group_via(&mut transport, group));
                }
                Ok::<_, Error>(results)
            })
        })?;
        apply_group_scores(
            groups,
            results,
            failure_policy,
            max_dropped_fraction,
            drop_degenerate_groups,
        )
        .map_err(retrograd_core::Error::from)
    }

    /// Refreshes the snapshot at an update boundary, and re-keys the verdict
    /// cache on the new fingerprint so no verdict from the previous snapshot
    /// is read back.
    pub fn maybe_refresh_snapshot(&mut self, update: u32, policy: &mut Trainer) -> Result<()> {
        let Some(snapshot) = self.snapshot.as_mut() else {
            return Ok(());
        };
        let before = snapshot.version();
        snapshot.maybe_refresh(update, policy)?;
        if snapshot.version() != before {
            self.judge.set_cache_identity(local_cache_identity(
                &self.model_fingerprint,
                self.weights,
                snapshot.fingerprint(),
                self.sampling,
                self.max_new_tokens,
                self.judge_reasoning_budget,
            ));
        }
        Ok(())
    }

    pub fn metric_values(&self) -> Vec<MetricValue> {
        self.judge.metric_values()
    }
}
