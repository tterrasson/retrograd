//! The document schema: the exact shape of the TOML file, section by section.
//!
//! Every type here is a DTO - what serde reads and writes. The engine-shaped
//! types they build into live beside their `build_*` function, one module per
//! section.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use retrograd_core::{
    CheckpointDtype, Device, GenerationKvDtype, KvDtype, LoraDtype, MasterWeights, RolloutAdmission,
};

use crate::agent::AgentToml;
use crate::decision::DecisionToml;
use crate::distill::DistillToml;
use crate::grpo::GrpoToml;
use crate::ppo::PpoToml;
use crate::preference::PreferenceToml;
use crate::sft::SftToml;

/// The configuration *document*: the exact schema of the CLI's TOML file.
///
/// Public because it is the one schema three frontends share: the CLI reads it
/// from TOML, the server accepts it as JSON, and the resolver renders its own
/// output back through it. The resolver builds one of these instead of a
/// [`RunConfig`](crate::RunConfig) directly, so that "the resolver cannot
/// produce a config the CLI would refuse" holds *by construction*: the only way
/// from a document to a `RunConfig` is [`build`](crate::build()), which is what
/// `load` calls.
///
/// [`RunConfig`](crate::RunConfig), by contrast, stays internal: it is the
/// engine's shape and changes at the engine's pace.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ConfigDocument {
    pub run: RunToml,
    #[serde(default)]
    pub model: ModelToml,
    /// `[lora]`: required by `lora` and `hybrid`, refused by `full` and
    /// `partial`. Optional as a *document* section because a run that trains
    /// base tensors has no adapter at all, and demanding rank, alpha and
    /// targets from it would be demanding the shape of something it does not
    /// create.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraToml>,
    /// `[output]`: where the run's result goes, and which kind of result it is.
    /// The kind is defaulted from the policy when absent; the path is not, so
    /// a document that names no output is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<OutputToml>,
    #[serde(default)]
    pub training: TrainingToml,
    /// `[trainable]`: which base tensors a `partial` or `hybrid` run selects.
    /// Absent for `lora`, and refused when present alongside it - a selector a
    /// policy ignores is a selector the user believes is in effect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainable: Option<TrainableToml>,
    #[serde(default, skip_serializing_if = "MetricsToml::is_empty")]
    pub metrics: MetricsToml,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<EvaluationToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sft: Option<SftToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ppo: Option<PpoToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grpo: Option<GrpoToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distill: Option<DistillToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<AgentToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preference: Option<PreferenceToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observe: Option<ObserveToml>,
    /// `[reference]`: the frozen model a KL penalty is scored against. Its own
    /// section rather than a field of `[ppo]` or `[grpo]`, because one file
    /// serves every objective that declares a KL term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceToml>,
    /// `[optimizer.<name>]`: the chosen optimizer's own knobs. A table for an
    /// optimizer the run did not choose is refused at build time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer: Option<OptimizerToml>,
    /// `[serving]`: how the run's weights are served once they exist. Applies
    /// to every algorithm - it describes the result, not the training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serving: Option<ServingToml>,
}

/// `[serving]`: the serving half of a run, read when its weights are served
/// back. Absent means the defaults: the placement `device`, no expert cache.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ServingToml {
    #[serde(default, skip_serializing_if = "ExpertsToml::is_empty")]
    pub experts: ExpertsToml,
}

impl ServingToml {
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }
}

/// `[serving.experts]`: the expert placement requested for serving, in the
/// operator's spellings. `auto` is resolved by the planner when the run is
/// created; the resolved placement is what the run record carries.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ExpertsToml {
    /// `device`, `host` or `auto` (resolved by the planner).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<String>,
    /// MoE layers whose expert banks stay in host memory, counted from the
    /// end; 0 = all of them. Ignored unless the placement is `host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_layers: Option<u32>,
    /// Budget of the expert device cache: a byte count (`"6GiB"`, `4096`), `0`
    /// to disable, or `auto`. Ignored unless the placement is `host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_cache: Option<toml::Value>,
    /// Directory for expert routing counts. Absent disables telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<String>, format = "path"))]
    pub history_dir: Option<PathBuf>,
    /// Count one micro-batch in N when history is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(minimum = 1))]
    pub route_sample_every: Option<u32>,
    /// Pin the hottest experts in the device cache, seeded from the history
    /// and revised every N decoded rows. Requires `history_dir`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(minimum = 1))]
    pub repin_every: Option<u32>,
}

impl ExpertsToml {
    pub fn is_empty(&self) -> bool {
        self.placement.is_none()
            && self.host_layers.is_none()
            && self.device_cache.is_none()
            && self.history_dir.is_none()
            && self.route_sample_every.is_none()
            && self.repin_every.is_none()
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct OptimizerToml {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muon: Option<MuonToml>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gefen: Option<GefenToml>,
}

/// `[optimizer.muon]`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct MuonToml {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub momentum: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nesterov: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ns_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ns_epsilon: Option<f32>,
    /// The rate the parameters Muon declines are updated at: its own value,
    /// not a ratio of `training.lr`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_learning_rate: Option<f32>,
}

/// `[optimizer.gefen]`. `variant` selects a slot table, so it moves the
/// layout version rather than appearing as a declared hyperparameter.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct GefenToml {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_numel: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codebook: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codebook_levels: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta2: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps: Option<f32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct RunToml {
    #[cfg_attr(feature = "openapi", schema(schema_with = crate::schema::algorithm))]
    pub algorithm: String,
    #[serde(default)]
    pub verbose: bool,
}
/// `[model]` is optional as a *document* section because a frontend may supply
/// the base model itself - the CLI's `--model`/`--device`, a request field.
/// What is not optional is the resolved
/// [`RunConfig::model`](crate::RunConfig::model): [`build_with`](crate::build_with)
/// refuses a document whose path is neither written nor overridden.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ModelToml {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<String>, format = "path"))]
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(schema_with = crate::schema::device))]
    pub device: Option<String>,
}
/// `[output]`: the run's result.
///
/// `path` is where it is written; `kind` is what it is. The two are separate
/// because they answer different questions and only the second can be wrong:
/// a `model` export of a hybrid run would silently drop the adapter, and an
/// `adapter` export of a full run would be an empty file.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct OutputToml {
    #[cfg_attr(feature = "openapi", schema(value_type = String, format = "path"))]
    pub path: PathBuf,
    /// `adapter`, `trainable` or `model`. Defaults to `adapter` for a `lora`
    /// run and `trainable` for every policy that trains base tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(schema_with = crate::schema::output_kind))]
    pub kind: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct LoraToml {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<String>, format = "path"))]
    pub init_adapter: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<LoraDtype>,
}
#[derive(Clone, Debug, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct TrainingToml {
    /// Which family of parameters this run trains: `"lora"` (the default),
    /// `"full"`, `"partial"` or `"hybrid"`. See `retrograd_core::TrainablePolicy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainable: Option<String>,
    /// Which optimizer updates them: `"adamw"` (the default), `"sgd"`,
    /// `"muon"` or `"gefen"`. A name this build cannot honour is refused
    /// rather than accepted and ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u32>,
    /// Physical forward/backward width, in tokens - llama.cpp's `n_ubatch` and
    /// the equivalent of TRL's `per_device_train_batch_size`. This is the
    /// activation-memory lever.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub micro_batch: Option<u32>,
    /// Physical completion fanout for differentiable shared-prefix training:
    /// "auto", "off", "max", or an integer >= 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_prefix_fanout: Option<SharedPrefixFanoutToml>,
    /// Micro-batches accumulated before one optimizer step - TRL's
    /// `gradient_accumulation_steps`. `micro_batch * gradient_accumulation` is
    /// the token window one AdamW step trains, and it must divide `ctx`.
    /// Optional on a rollout algorithm, where it is pinned to
    /// `ctx / micro_batch` (one step never spans less than a whole rollout).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_accumulation: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epochs: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_decay: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_grad_norm: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(schema_with = crate::schema::lr_scheduler))]
    pub lr_scheduler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_steps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fast_sampling_context: Option<bool>,
    /// KV-cache storage of the fast sampling context: `"f16"` (default),
    /// `"q8_0"` or `"q4_0"`. The quantized types require it on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_kv_dtype: Option<GenerationKvDtype>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_dtype: Option<KvDtype>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_concurrency: Option<u32>,
    /// How rollout requests are admitted to the generation pool: `"lockstep"`
    /// (the default) or `"continuous"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout_admission: Option<RolloutAdmission>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_batch: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunked_cross_entropy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunked_ce_tiles: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunked_ce_seq_chunk: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_checkpointing: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_every_n_layers: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_dtype: Option<CheckpointDtype>,
    /// Train half-precision base weights through an F32 master copy:
    /// `"auto"` (default), `"f32"` or `"off"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub master_weights: Option<MasterWeights>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_gpu_resident: Option<bool>,
    /// Upper target for the fraction of wall time this trainer spends waiting
    /// on GPU work it submitted, so a neighbouring workload gets regular
    /// compute windows. Finite, in `(0, 1]`; `1.0` is the unthrottled default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gpu_duty_cycle: Option<f32>,
}

/// `[trainable]`: the base selection of a `partial` or `hybrid` run.
///
/// Every selector is off by default and an omitted `layers` means all blocks,
/// so an empty section selects nothing - which `build` refuses rather than
/// resolving to the empty set.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct TrainableToml {
    /// `"all"`, `"last:<count>"` or an inclusive `"<first>..<last>"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<String>,
    /// Module aliases (`"attn"`, `"ffn"`), individual stems (`"attn_q"`) or
    /// explicit tensor patterns. Norms are not modules: they follow `norms`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modules: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norms: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub biases: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_head: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum SharedPrefixFanoutToml {
    Name(String),
    Exact(u32),
}
#[derive(Clone, Debug, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct MetricsToml {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<String>, format = "path"))]
    pub tensorboard_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<String>, format = "path"))]
    pub wandb_export_dir: Option<PathBuf>,
}

impl MetricsToml {
    fn is_empty(&self) -> bool {
        self.tensorboard_dir.is_none() && self.wandb_export_dir.is_none()
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct EvaluationToml {
    #[cfg_attr(feature = "openapi", schema(value_type = String, format = "path"))]
    pub data: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every_iterations: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patience: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_examples: Option<usize>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct CheckpointToml {
    #[cfg_attr(feature = "openapi", schema(value_type = String, format = "path"))]
    pub directory: PathBuf,
    #[cfg_attr(feature = "openapi", schema(schema_with = crate::schema::checkpoint_mode))]
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every_steps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<String>, format = "path"))]
    pub resume_from: Option<PathBuf>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ObserveToml {
    #[cfg_attr(feature = "openapi", schema(value_type = String, format = "path"))]
    pub directory: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_text_chars: Option<usize>,
    /// `false` turns the export off while keeping the table: how a client
    /// declines an export the server would otherwise add. Absent means on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}
/// `[reference]`: the anchor, and the width it runs at.
///
/// The anchor's precision is the one in its file: a quantization key here
/// would make the scores depend on a setting rather than on the model the
/// path names.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ReferenceToml {
    #[cfg_attr(feature = "openapi", schema(value_type = String, format = "path"))]
    pub model: PathBuf,
    /// Context width of the anchor. Absent follows `[training].ctx`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct SamplingToml {
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: u32,
    pub seed: u32,
}

/// What a frontend may substitute for `[model]` without editing the document.
///
/// It is an *input* to [`build_with`](crate::build_with) rather than a patch
/// applied to the resulting [`RunConfig`](crate::RunConfig): a document that
/// names no `[model].path` must still build when the caller supplies one, and
/// that decision belongs to the same
/// function that would otherwise refuse it. A path here comes from the caller's
/// working directory, not the document's, so it is used as given.
#[derive(Clone, Debug, Default)]
pub struct ModelOverride {
    pub path: Option<PathBuf>,
    pub device: Option<Device>,
}
