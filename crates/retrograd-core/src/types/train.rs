//! Training contracts: master and feature dtypes, the train configuration, LoRA, metrics, the reward protocol and weighted batches.

use super::checkpoint::{CheckpointDtype, DEFAULT_CHECKPOINT_STRIDE};
use super::device::{Device, GenerationKvDtype, KvDtype};
use super::rir::FUSED_CE_K_MAX;
use crate::error::{Error, Result};
use crate::trainable::TrainableRunConfig;

/// Whether a half-precision base weight is trained through an F32 master copy.
///
/// Without one the update kernel reads the parameter, adds the step and rounds
/// the sum back onto the same grid, so a step below one ulp is a whole ulp
/// taken at random: the trajectory follows the rounding rather than the
/// gradient. That is what [`crate::MIN_BASE_STEP_ULPS`] refuses. A master copy
/// accumulates in F32 and writes the store through one cast, which makes those
/// rates trainable at four bytes per trained element.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum MasterWeights {
    /// On when this run marks a half-precision base tensor, off otherwise.
    #[default]
    Auto,
    /// One F32 copy per half-precision parameter this run trains, the adapter's
    /// factors included.
    F32,
    /// No master copy: the update is rounded back into the store it read, and
    /// a rate under the grid is refused.
    Off,
}

impl MasterWeights {
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::Auto => 0,
            Self::F32 => 1,
            Self::Off => 2,
        }
    }

    /// The spelling a document writes and a report prints.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::F32 => "f32",
            Self::Off => "off",
        }
    }
}

impl std::fmt::Display for MasterWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Storage precision for the PPO critic's host-side feature matrix.
///
/// The critic keeps one row of `hidden_dim` features per completion state for the
/// whole update - predictions, GAE and `value_epochs` passes of full-batch Adam all
/// read the same matrix - so the buffer is `total_completion_states * hidden_dim`
/// and it lives in host RAM, not on the device. A 16-bit row halves it; the fit
/// still runs in F32, one chunk converted at a time, so the arithmetic is unchanged
/// and only the stored rows are rounded.
///
/// Opt-in, and the reason is the same one [`CheckpointDtype`] gives: rounding the
/// features perturbs the value regression. That perturbation is benign in a way the
/// gradient one is not - the baseline only reduces the variance of the policy
/// gradient and never biases the update - but "benign" is not "absent", and the
/// current default stays until a measurement asks for the memory back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum FeatureDtype {
    /// Store the hidden states exactly as the runtime produced them.
    #[default]
    F32,
    /// 10-bit mantissa, 5-bit exponent. The most precise of the two 16-bit forms
    /// and the one to prefer while the residual stream stays inside its range.
    F16,
    /// 8-bit mantissa with F32's exponent range. Coarser, but a late-layer residual
    /// stream on a large model can exceed F16's 65504 and this cannot.
    Bf16,
}

/// Learning-rate schedule evaluated once for every AdamW update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LrScheduler {
    Constant,
    Linear,
    Cosine,
}

impl LrScheduler {
    /// Every scheduler, in declaration order.
    pub const ALL: [Self; 3] = [Self::Constant, Self::Linear, Self::Cosine];

    pub fn as_ffi(self) -> i32 {
        match self {
            Self::Constant => 0,
            Self::Linear => 1,
            Self::Cosine => 2,
        }
    }

    /// The configuration-file spelling of this scheduler.
    pub fn name(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Linear => "linear",
            Self::Cosine => "cosine",
        }
    }
}

/// Token chunk the fused cross-entropy is bounded to when nothing else says.
///
/// Large enough that a short run never splits (the chunk is a ceiling, not a
/// quantum), small enough that an 8k-token step stops carrying a tile
/// intermediate proportional to the whole context.
pub const DEFAULT_CE_SEQ_CHUNK: u32 = 512;

/// Physical number of completions that may share one prompt copy in a
/// differentiable optimizer graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SharedPrefixFanout {
    #[default]
    Auto,
    Off,
    Max,
    Exact(u32),
}

/// How rollout requests are admitted to the generation pool by the step-wise
/// scheduler. `Lockstep` (the default) admits a whole wave only when no
/// sequence is live, in the canonical order the batched continuous generator
/// uses, so results reproduce it bit for bit; `Continuous` refills a slot
/// freed at step N with the next queued group at step N+1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "snake_case")]
pub enum RolloutAdmission {
    #[default]
    Lockstep,
    Continuous,
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    /// Maximum number of independent sequences packed by the optimizer.
    /// GRPO sets this to its group size.
    pub n_seq_max: u32,
    pub shared_prefix_fanout: SharedPrefixFanout,
    /// Maximum number of rollout sequences decoded concurrently. This is
    /// independent from `n_seq_max`: GRPO groups may be sampled over several
    /// waves without changing their statistical meaning. Zero (the default)
    /// inherits `n_seq_max`: read it through
    /// [`TrainConfig::effective_generation_concurrency`]. TOML configs always
    /// resolve it to a positive value.
    pub generation_concurrency: u32,
    /// How the step-wise scheduler admits rollout requests to the generation
    /// pool: [`RolloutAdmission::Lockstep`] (the default) reproduces the
    /// batched continuous generator bit for bit and is what tests and
    /// reproducibility runs use; [`RolloutAdmission::Continuous`] refills a
    /// freed slot at the next step.
    pub rollout_admission: RolloutAdmission,
    /// Fast sampling context: builds the dedicated generation context with an
    /// F16 KV cache and flash-attention instead of the optimizer context's exact
    /// F32 / no-FA settings. Halves the KV footprint and speeds up decoding;
    /// the sampling distribution differs from the trained policy by ulp-level
    /// rounding. Enabled by default and explicitly disableable for bit-exact
    /// sampling.
    pub fast_generation_context: bool,
    /// KV-cache storage of the dedicated generation context. Requires
    /// `fast_generation_context` unless it is F16; see [`GenerationKvDtype`].
    pub generation_kv_dtype: GenerationKvDtype,
    /// KV-cache storage requested for the differentiable optimizer context.
    ///
    /// F16 is the default: it halves the term that grows with the context, and
    /// the runtime never applies it blind - `retro_backend` probes the device
    /// for differentiable Flash Attention at this model's head geometry and
    /// rebuilds the context on F32 when the probe declines, reporting which of
    /// the two it got as `training_kv_f16`. Pin `f32` when the KV cache must be
    /// bit-identical to the forward the estimate assumed.
    pub kv_dtype: KvDtype,
    /// CPU worker threads. Zero automatically selects performance cores when
    /// available. `RETRO_THREADS` takes precedence at runtime.
    pub threads: u32,
    pub epochs: u32,
    pub learning_rate: f32,
    pub weight_decay: f32,
    /// Maximum global L2 norm of all trainable gradients before an optimizer
    /// step. Gradients above this norm are scaled together, preserving their
    /// relative direction.
    pub max_grad_norm: f32,
    pub lr_scheduler: LrScheduler,
    pub warmup_steps: u64,
    pub verbose: bool,
    pub device: Device,
    /// Fused/chunked vocabulary cross-entropy for the packed GRPO optimizer
    /// step. The loss and its gradient are computed by streaming the vocabulary
    /// in tiles, so the full `[n_vocab, n_tokens]` logits are never
    /// materialized.
    ///
    /// On by default. It is not a memory-for-speed trade: never building the
    /// `[n_vocab, n_tokens]` tensor removes the write *and* the read of the
    /// largest tensor in the step, which is bandwidth the tile recompute does
    /// not spend back. Every backend the project ships carries both fused nodes
    /// (`FUSED_SPARSE_CE` and `_BACK`), and the runtime probes them for the real
    /// head geometry before the run: `cap_fused_sparse_ce` in the report says
    /// whether this device took the fused path, and `require_gpu_resident`
    /// turns a decline into a failure instead of a quiet CPU tail. Only the
    /// packed path is affected.
    pub chunked_cross_entropy: bool,
    /// Number of vocabulary tiles `C` for the fused cross-entropy. Higher `C`
    /// lowers the peak logits footprint (~`n_vocab / C`) at the cost of more
    /// recomputation. Ignored unless `chunked_cross_entropy` is set.
    pub chunked_ce_tiles: u32,
    /// Flattened `(batch × seq)` token chunk size for the fused cross-entropy.
    /// `0` processes all tokens at once; `> 0` bounds the tiled logits
    /// intermediate to this many tokens, capping the peak footprint
    /// independently of the sequence length. Ignored unless
    /// `chunked_cross_entropy` is set.
    ///
    /// Defaults to [`DEFAULT_CE_SEQ_CHUNK`] rather than `0`: vocabulary tiling
    /// alone leaves the tile intermediate growing as `tile × n_tokens`, so a
    /// long context walks the peak back up the axis the tiles do not cover.
    /// A chunk at or above the token count is one chunk, i.e. the old
    /// behaviour, so short runs pay nothing for the default.
    ///
    /// When a chunk bounds the staging buffer, the backward pass writes `grad_h`
    /// over the hidden states instead of into a second `[n_embd, n_tokens]`
    /// buffer. The engine derives this behavior from the chunk size.
    pub chunked_ce_seq_chunk: u32,
    /// Recompute transformer-layer activations during the packed PPO/GRPO
    /// backward pass, retaining only selected layer outputs as checkpoints.
    /// This trades additional forward computation for a lower activation peak.
    pub gradient_checkpointing: bool,
    /// Keep one activation checkpoint every N transformer layers. Ignored
    /// unless `gradient_checkpointing` is enabled.
    ///
    /// Not `1`. A stride of one stores *every* layer boundary - the largest
    /// retained term checkpointing can produce - and still recomputes each
    /// layer's internals, so it buys the least memory for the same extra
    /// forward. The peak is `boundaries + one segment`, i.e. proportional to
    /// `n_layer / stride + stride`, which bottoms out at `sqrt(n_layer)`;
    /// [`checkpoint_stride_for`](super::checkpoint::checkpoint_stride_for) is
    /// that rule, and the resolver narrows it to
    /// the smallest stride that actually clears the budget.
    pub checkpoint_every_n_layers: u32,
    /// Precision the retained checkpoints are held in. `F16` halves that term at
    /// the cost of recompute bit-parity and ~1e-3 of gradient fidelity, so it
    /// stays opt-in. Rejected at load time unless `gradient_checkpointing` is
    /// enabled - it has no effect without it, and silently ignoring a request
    /// for lower precision reads as if it had been honoured.
    pub checkpoint_dtype: CheckpointDtype,
    /// Whether half-precision base weights are trained through an F32 master
    /// copy. Structural: it decides whether a per-parameter slot exists, so it
    /// is fixed when the optimizer context is created.
    pub master_weights: MasterWeights,
    /// Fail the training preflight instead of letting the scheduler send a
    /// training-graph op back to the CPU. Off by default: a fallback is correct,
    /// it only costs a scheduler split and a device↔host round trip per node.
    /// Turn it on when that cost is what is being measured or guarded against,
    /// e.g. `chunked_cross_entropy` on Metal, where both fused-CE nodes fall
    /// back silently.
    pub require_gpu_resident: bool,
    /// Batch/ubatch geometry of the dedicated generation context. Sampling has
    /// no backward graph, so it has no reason to inherit `n_batch`/`n_ubatch`,
    /// which size the optimizer's activations: a prompt prefilled in 16-token
    /// chunks pays one full sweep of the quantized weights per chunk. Zero
    /// derives the largest value that keeps the output-logits buffer within a
    /// 64 MiB budget, capped by `n_ctx` and 512, then raises it to
    /// `generation_concurrency` so a decode wave always fits one launch.
    /// Generation compute memory grows with this value. See
    /// `docs/engineering/optims/SAMPLING.md`.
    pub generation_batch: u32,
    /// Permute the SFT training rows at the start of every epoch. On by
    /// default: an SFT file is almost always ordered - by source, by length, by
    /// whatever the generator emitted last - and replaying that same order
    /// every epoch both correlates the rows inside a micro-batch and makes the
    /// per-epoch metrics an artefact of the file rather than of the model.
    /// Only the training part is permuted; the evaluation rows of a split
    /// dataset keep their order, so the eval loss stays comparable.
    ///
    /// Turn it off (`sft.shuffle = false`) to reproduce an unshuffled run, or when
    /// the row order is itself the curriculum.
    pub shuffle_dataset: bool,
    /// Seeds that permutation; the CLI fills it from `lora.seed`. Epoch `N`'s
    /// permutation is a pure function of `(shuffle_seed, N)`, so a resumed run
    /// draws exactly what an uninterrupted one would have drawn - the shuffle
    /// does not depend on the RNG state a checkpoint carries.
    pub shuffle_seed: u64,
    /// Upper bound on the fraction of wall time this trainer spends with GPU
    /// work submitted and in flight, so another workload can use the device in
    /// between. `None` - the default, and what an omitted or explicit `1.0`
    /// normalizes to - is the unthrottled path: no clock read, no sleep and, in
    /// particular, no added decode synchronization.
    ///
    /// It releases *compute* time, not device memory: weights, KV caches,
    /// retained activations and optimizer state stay allocated while the
    /// trainer sleeps. A neighbour that needs VRAM still needs a smaller
    /// `n_ubatch` or a lower generation concurrency.
    ///
    /// Deliberately absent from the trajectory signature: sleeping cannot alter
    /// the training problem or the serialized optimizer state, and a checkpoint
    /// may be resumed under a different duty cycle. It is still part of resolved
    /// configuration, so an observed throughput remains explainable.
    ///
    /// Enabling it costs the overlap between host-side sampling and the previous
    /// decode, once, before any sleep - so `0.99` is not approximately `1.0`.
    /// It is worth its overhead at `0.75` and below.
    pub max_gpu_duty_cycle: Option<f32>,
    /// What this run trains and what updates it: the policy, the base selection
    /// it implies, and the optimizer.
    ///
    /// Here rather than beside this structure, because both halves describe the
    /// training problem and both have to reach the runtime: the policy decides
    /// whether the weights are mapped read-only or loaded into owned writable
    /// buffers, and the optimizer decides which update step the graph builds.
    /// The selector stays Rust-side - it is resolved against the model's
    /// inventory before the runtime is told anything.
    pub trainable: TrainableRunConfig,
    /// The chosen optimizer's own coefficients, at the values this run reads
    /// them: its declared vector with whatever `[optimizer.<name>]` set.
    ///
    /// Beside `trainable.optimizer` rather than inside it because the vector
    /// belongs to an optimizer and the three universal scalars above are the
    /// run's - `learning_rate`, `weight_decay` and `max_grad_norm` are mirrored
    /// into it when the document is built, so the runtime reads one answer.
    /// [`TrainConfig::optimizer_hyperparameter`] is how a caller asks for a row
    /// without asserting the vector belongs to the optimizer it expects.
    pub optimizer_hyperparameters: crate::optimizer::HyperparameterVector,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            n_ctx: 128,
            n_batch: 128,
            n_ubatch: 32,
            n_seq_max: 1,
            shared_prefix_fanout: SharedPrefixFanout::Auto,
            generation_concurrency: 0,
            rollout_admission: RolloutAdmission::default(),
            fast_generation_context: true,
            generation_kv_dtype: GenerationKvDtype::F16,
            kv_dtype: KvDtype::F16,
            threads: 0,
            epochs: 1,
            learning_rate: 1.0e-4,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            lr_scheduler: LrScheduler::Constant,
            warmup_steps: 0,
            verbose: false,
            device: Device::Auto,
            chunked_cross_entropy: true,
            chunked_ce_tiles: 8,
            chunked_ce_seq_chunk: DEFAULT_CE_SEQ_CHUNK,
            gradient_checkpointing: false,
            checkpoint_every_n_layers: DEFAULT_CHECKPOINT_STRIDE,
            checkpoint_dtype: CheckpointDtype::F32,
            master_weights: MasterWeights::Auto,
            require_gpu_resident: false,
            generation_batch: 0,
            shuffle_dataset: true,
            // Matches the `lora.seed` default, so a programmatic run that never
            // names a seed shuffles the same way a configured one does.
            shuffle_seed: 42,
            max_gpu_duty_cycle: None,
            trainable: TrainableRunConfig::default(),
            optimizer_hyperparameters: crate::optimizer::OptimizerKind::default()
                .declared_hyperparameters(),
        }
    }
}

impl TrainConfig {
    /// `generation_concurrency`, with zero resolved to `n_seq_max`.
    pub fn effective_generation_concurrency(&self) -> u32 {
        if self.generation_concurrency == 0 {
            self.n_seq_max
        } else {
            self.generation_concurrency
        }
    }

    /// One declared row of the chosen optimizer's vector, or `None` when this
    /// optimizer does not declare it or the vector belongs to another one.
    ///
    /// The guard matters: a caller that changed `trainable.optimizer` without
    /// rebuilding the vector would otherwise read AdamW's `beta1` as Gefen's.
    pub fn optimizer_hyperparameter(
        &self,
        name: &str,
    ) -> Option<crate::optimizer::HyperparameterValue> {
        if self.optimizer_hyperparameters.optimizer() != self.trainable.optimizer {
            return None;
        }
        self.optimizer_hyperparameters.get(name)
    }

    /// The same row as a scalar, or the optimizer's declared default.
    pub fn optimizer_scalar(&self, name: &str) -> f32 {
        match self.optimizer_hyperparameter(name) {
            Some(crate::optimizer::HyperparameterValue::Scalar(value)) => value,
            _ => self
                .trainable
                .optimizer
                .hyperparameters()
                .iter()
                .find_map(|declared| match (declared.name, declared.default) {
                    (found, crate::optimizer::HyperparameterValue::Scalar(value))
                        if found == name =>
                    {
                        Some(value)
                    }
                    _ => None,
                })
                .unwrap_or(0.0),
        }
    }

    /// The same row as a structural integer, saturated into `u32` for the wire.
    pub fn optimizer_structural(&self, name: &str) -> u32 {
        match self.optimizer_hyperparameter(name) {
            Some(crate::optimizer::HyperparameterValue::Structural(value)) => {
                u32::try_from(value).unwrap_or(u32::MAX)
            }
            _ => 0,
        }
    }

    /// The same row as a toggle, or `default` when it is absent.
    pub fn optimizer_toggle(&self, name: &str, default: bool) -> bool {
        match self.optimizer_hyperparameter(name) {
            Some(crate::optimizer::HyperparameterValue::Toggle(value)) => value,
            _ => default,
        }
    }

    /// Micro-batches accumulated before one optimizer step - the configuration
    /// spells this as `training.gradient_accumulation`, the runtime stores the
    /// product it implies. Zero-safe so it can be used inside diagnostics.
    pub fn gradient_accumulation(&self) -> u32 {
        self.n_batch / self.n_ubatch.max(1)
    }

    /// Geometry rules every training path shares, whatever frontend built the
    /// configuration.
    ///
    /// `n_ubatch` is the physical forward/backward width (`training.micro_batch`
    /// in a configuration file, TRL's `per_device_train_batch_size`), `n_batch`
    /// the token window one optimizer step trains - `micro_batch *
    /// gradient_accumulation` - and `n_ctx` the trained window. Hence the two
    /// divisibility rules: a step is a whole number of micro-batches, and a row
    /// is a whole number of steps.
    pub fn validate_geometry(&self) -> Result<()> {
        if self.n_ctx == 0 || self.n_batch == 0 || self.n_ubatch == 0 {
            return Err(Error::invalid(
                "training.ctx, training.micro_batch and training.gradient_accumulation must all \
                 be greater than zero",
            ));
        }
        if !self.n_batch.is_multiple_of(self.n_ubatch) {
            return Err(Error::invalid(format!(
                "one optimizer step spans {} tokens, which is not a whole number of \
                 training.micro_batch ({}) micro-batches",
                self.n_batch, self.n_ubatch,
            )));
        }
        if !self.n_ctx.is_multiple_of(self.n_batch) {
            return Err(Error::invalid(format!(
                "training.ctx ({}) must be a multiple of the optimizer window \
                 training.micro_batch * training.gradient_accumulation ({} * {} = {})",
                self.n_ctx,
                self.n_ubatch,
                self.gradient_accumulation(),
                self.n_batch,
            )));
        }
        Ok(())
    }

    /// The additional rule a rollout objective (PPO, GRPO, agentic GRPO)
    /// imposes on top of [`Self::validate_geometry`]. Every frontend that
    /// builds a rollout run must go through this - the TOML loader, the
    /// planner, and the agentic binary - because it is the objective's
    /// assumption, not one loader's policy.
    ///
    /// A packed row is one rollout and the runtime takes one optimizer step per
    /// `n_batch` tokens of it, so an optimizer window below `n_ctx` turns a
    /// single completion into several AdamW steps - most of them over prompt
    /// positions that carry no label at all - and the policy leaves the trust
    /// region the clipped surrogate assumes inside the first update. That window
    /// is not the memory lever: it only sizes llama.cpp's host-side output
    /// buffer, while `n_ubatch` is what bounds activation memory.
    pub fn validate_rollout_geometry(&self) -> Result<()> {
        self.validate_whole_window_step(
            "a rollout algorithm takes exactly one optimizer step per rollout",
            "completion",
        )
    }

    /// [`Self::validate_geometry`], plus the rule of an objective whose step
    /// must cover the whole trained window: `n_batch == n_ctx`.
    ///
    /// `what` is the sentence that says why the objective needs it, and `unit`
    /// what one row of it holds, so the refusal names the right thing for each.
    pub fn validate_whole_window_step(&self, what: &str, unit: &str) -> Result<()> {
        self.validate_geometry()?;
        if self.n_batch != self.n_ctx {
            return Err(Error::invalid(format!(
                "{what}, so the step \
                 must span the whole context: training.micro_batch * \
                 training.gradient_accumulation is {} * {} = {} but training.ctx is {}, which \
                 silently takes {} steps per {unit}. Omit training.gradient_accumulation - it \
                 is pinned to ctx / micro_batch = {} here - and lower training.micro_batch to \
                 bound activation memory instead.",
                self.n_ubatch,
                self.gradient_accumulation(),
                self.n_batch,
                self.n_ctx,
                self.n_ctx.div_ceil(self.n_batch),
                self.n_ctx.div_ceil(self.n_ubatch),
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetSet {
    /// Resolve architecture-specific default targets in the C++ runtime.
    Auto,
    /// Attention query and value projections only (`attn_q`, `attn_v`).
    QV,
    /// Explicit glob patterns over tensor names.
    Patterns(Vec<String>),
}

/// Storage precision for trainable LoRA A/B matrices. Gradients and optimizer
/// state remain F32 for both variants.
///
/// Deserializes from `"f32"` / `"f16"` so every TOML frontend spells it the
/// same way and none of them can silently drop the field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum LoraDtype {
    F32,
    /// The default: gradients and optimizer state stay F32, so halving the A/B
    /// storage costs nothing that shows up in training quality.
    #[default]
    F16,
}

impl LoraDtype {
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
        }
    }
}

impl TargetSet {
    pub fn patterns(&self) -> Vec<String> {
        match self {
            TargetSet::Auto => Vec::new(),
            TargetSet::QV => vec![
                "blk.*.attn_q.weight".to_string(),
                "blk.*.attn_v.weight".to_string(),
            ],
            TargetSet::Patterns(patterns) => patterns.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoraConfig {
    pub rank: u32,
    pub alpha: f32,
    pub dropout: f32,
    pub seed: u32,
    pub targets: TargetSet,
    pub dtype: LoraDtype,
}

impl LoraConfig {
    pub fn auto(rank: u32, alpha: f32) -> Self {
        Self {
            rank,
            alpha,
            dropout: 0.0,
            seed: 42,
            targets: TargetSet::Auto,
            dtype: LoraDtype::default(),
        }
    }

    pub fn qv(rank: u32, alpha: f32) -> Self {
        Self {
            rank,
            alpha,
            dropout: 0.0,
            seed: 42,
            targets: TargetSet::QV,
            dtype: LoraDtype::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrainMetrics {
    pub epoch: u32,
    pub epoch_complete: bool,
    pub global_step: u64,
    pub train_loss: f32,
    pub eval_loss: f32,
    pub tokens_per_second: f32,
    pub learning_rate: f32,
}

/// Aggregate forward-only score over an SFT dataset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EvalMetrics {
    pub negative_log_likelihood: f64,
    pub supervised_tokens: u64,
}

impl EvalMetrics {
    /// Mean token-level cross-entropy over non-ignored labels.
    pub fn loss(self) -> f64 {
        self.negative_log_likelihood / self.supervised_tokens as f64
    }

    /// Exponential of [`Self::loss`].
    pub fn perplexity(self) -> f64 {
        self.loss().exp()
    }
}

crate::wire_enum! {
    /// How the reward command is spoken to.
    ///
    /// The protocol on the wire is the same in both: one JSON request per line
    /// in, one JSON response per line out, in order. What differs is the
    /// lifetime of the process that speaks it - and with it, who pays the
    /// command's startup.
    ///
    /// `rename_all` is for the schema, which reads the container rule and not
    /// the per-variant spelling; the spellings below are already lowercase.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
    #[serde(rename_all = "lowercase")]
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    pub enum RewardMode: serde {
        /// One process for the whole loop, kept alive between batches after a
        /// version handshake. The default: a rollout algorithm calls its reward
        /// once per sampling wave - up to `max_resample_factor` times per
        /// update - so a one-shot command pays its interpreter, its imports and
        /// whatever model or dataset it loads several hundred times a run, for
        /// work that is identical every time.
        ///
        /// The command must write each response line *and flush it*: nothing
        /// closes its stdin between batches, so an answer still sitting in a
        /// buffer is an answer the trainer never receives.
        #[default]
        Persistent = "persistent",
        /// One process per batch, stdin closed after the requests. What every
        /// reward command did before the persistent mode existed, and what a
        /// command that cannot hold state - or cannot flush per line - still
        /// wants.
        OneShot = "oneshot",
    }
}

crate::wire_enum! {
    /// Level at which the clipped surrogate's importance ratio is taken.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
    // For the schema, which reads the container rule and not the per-variant
    // spelling; the spellings below already follow it.
    #[serde(rename_all = "snake_case")]
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    pub enum ImportanceSamplingLevel: serde {
        /// One ratio per token (PPO / GRPO).
        #[default]
        Token = "token",
        /// One length-normalized ratio per sequence (GSPO: Zheng et al.,
        /// "Group Sequence Policy Optimization", 2025).
        Sequence = "sequence",
    }
}

/// How the reward command is spoken to, and for how long it may take.
///
/// The timeout bounds one batch: the whole exchange in [`RewardMode::OneShot`],
/// and - because a persistent worker's startup is paid inside its first
/// exchange - the handshake plus the batch on the first call of
/// [`RewardMode::Persistent`]. A reward that loads a model must therefore be
/// given a timeout that covers loading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RewardProtocol {
    pub mode: RewardMode,
    pub timeout: std::time::Duration,
}

/// Default batch timeout for a reward command. Generous on purpose: it is a
/// deadlock guard, not a performance budget, and the first call of a persistent
/// worker also pays whatever the command loads at startup.
pub const DEFAULT_REWARD_TIMEOUT_SECONDS: u64 = 300;

impl Default for RewardProtocol {
    fn default() -> Self {
        Self {
            mode: RewardMode::default(),
            timeout: std::time::Duration::from_secs(DEFAULT_REWARD_TIMEOUT_SECONDS),
        }
    }
}

/// Fixed-shape weighted training rows: `labels` mirrors `tokens` shifted by
/// one (-1 = ignored) and `weights` scales each label position's loss
/// contribution (0 = ignored). The runtime gradient per position is
/// `weight * (softmax - one_hot)`, which is the differentiable PPO objective
/// once the weights carry the detached clipped-surrogate coefficients.
#[derive(Clone, Debug)]
pub struct WeightedBatch {
    pub tokens: Vec<i32>,
    pub labels: Vec<i32>,
    pub weights: Vec<f32>,
    pub n_rows: usize,
    pub n_ctx: usize,
    /// Sparse targets per position. `1` is one target per
    /// position - the policy-gradient objective above. Above `1`, `labels` and
    /// `weights` hold `n_rows * n_ctx * n_topk` values, entry `j` of position
    /// `p` of row `r` at `(r * n_ctx + p) * n_topk + j`, and the weights are the
    /// teacher's renormalized probabilities: the objective is then the sparse
    /// cross-entropy against that distribution. Duplicate IDs at a position
    /// contribute the sum of their weights on both dense and fused paths.
    pub n_topk: usize,
}

impl WeightedBatch {
    pub fn validate(&self) -> Result<()> {
        if self.n_rows == 0 || self.n_ctx == 0 {
            return Err(Error::invalid("weighted batch must contain rows"));
        }
        let expected = self
            .n_rows
            .checked_mul(self.n_ctx)
            .ok_or_else(|| Error::overflow("weighted batch shape overflows usize"))?;
        if self.n_topk == 0 || self.n_topk > FUSED_CE_K_MAX {
            return Err(Error::invalid(format!(
                "weighted batch n_topk must be in 1..={FUSED_CE_K_MAX}, got {}",
                self.n_topk
            )));
        }
        let entries = expected
            .checked_mul(self.n_topk)
            .ok_or_else(|| Error::overflow("weighted batch shape overflows usize"))?;
        expected
            .checked_mul(std::mem::size_of::<i32>())
            .and_then(|_| entries.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| Error::overflow("weighted batch byte size overflows usize"))?;
        u32::try_from(self.n_ctx)
            .map_err(|_| Error::overflow("weighted batch context exceeds u32"))?;
        if self.tokens.len() != expected
            || self.labels.len() != entries
            || self.weights.len() != entries
        {
            return Err(Error::invalid("invalid weighted batch shape"));
        }
        Ok(())
    }
}
