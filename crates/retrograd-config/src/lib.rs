//! Strict TOML configuration used by the training CLI.
//!
//! One document, one schema, whichever frontend reads it. `[model]`, `[lora]`,
//! `[training]`, `[metrics]`, `[evaluation]` and `[checkpoint]` are shared;
//! `[run].algorithm` selects which of `[sft]`, `[ppo]`, `[grpo]`, `[distill]`,
//! `[agent]`, `[preference]` or `[decision]` is the run's own section, and
//! exactly that one may be present.

//!
//! One module per section of the document, each holding that section's schema,
//! the engine-shaped type it builds into, and the function between them -
//! `[agent]` was already written that way. What stays here is what a run has
//! whichever algorithm it runs; `build` owns the document-wide assembly and the
//! rules that cross two sections.

mod agent;
mod build;
mod common;
mod decision;
mod distill;
mod document;
mod grpo;
mod optimizer;
mod ppo;
mod preference;
mod reference;
#[cfg(feature = "openapi")]
pub mod schema;
mod sft;

#[cfg(test)]
mod round_trip;
#[cfg(test)]
mod tests;

use std::path::PathBuf;

use retrograd_core::{Error, LoraConfig, Result, TargetSet, TrainConfig};

pub use agent::{AgentRunConfig, AgentToml, CollectApiConfig, ScenarioGenerationConfig};
pub use build::{build, build_with, load, load_with, parse_toml};
pub use decision::{DEFAULT_QUESTIONS_PER_BATCH, DecisionConfig, DecisionToml};
pub use distill::{
    DEFAULT_DISTILL_CLIP_RANGE_HIGH, DEFAULT_DISTILL_CLIP_RANGE_LOW, DEFAULT_DISTILL_EPOCHS,
    DEFAULT_DISTILL_WEIGHT_CLIP, DistillConfig, DistillMode, DistillToml, OfflineDistillConfig,
};
pub use document::{
    CheckpointToml, ConfigDocument, EvaluationToml, ExpertsToml, GefenToml, LoraToml, MetricsToml,
    ModelOverride, ModelToml, MuonToml, ObserveToml, OptimizerToml, OutputToml, ReferenceToml,
    RunToml, SamplingToml, ServingToml, SharedPrefixFanoutToml, TrainableToml, TrainingToml,
};
pub use grpo::{
    AdvantageBaseline, DEFAULT_MAX_STALLED_UPDATES, DynamicSampling, GrpoConfig, GrpoJudge,
    GrpoToml, KlSchedule, KlScheduleToml, OverlongPenalty,
};
pub use optimizer::{ResolvedOptimizer, build_optimizer};
pub use ppo::{CriticConfig, CriticToml, PpoConfig, PpoToml};
pub use preference::{
    DEFAULT_LOGPS_DROP_WARN, PreferenceConfig, PreferenceLoss, PreferenceToml, ReferenceSource,
};
pub use reference::ReferenceConfig;
pub use sft::{SftConfig, SftToml};
/// Every `run.algorithm` a document may name.
pub const ALGORITHMS: &[&str] = &[
    "sft",
    "ppo",
    "grpo",
    "distill",
    "agent_grpo",
    "preference",
    "decision",
];

/// The sections that belong to some algorithms only, and which. A document
/// whose `run.algorithm` is not listed for a section it carries is refused.
pub const SECTION_ALGORITHMS: &[(&str, &[&str])] = &[
    ("sft", &["sft"]),
    ("ppo", &["ppo"]),
    ("grpo", &["grpo"]),
    ("distill", &["distill"]),
    ("agent", &["agent_grpo"]),
    ("preference", &["preference"]),
    ("decision", &["decision"]),
    // Only the rollout algorithms generate something to export.
    ("observe", &["ppo", "grpo", "agent_grpo"]),
];

/// The engine-shaped configuration a run is built from. Produced from a
/// [`ConfigDocument`] by [`build`]/[`build_with`], which is the only path a
/// document may reach it by - see [`ConfigDocument`] for why.
#[derive(Clone, Debug)]
pub struct RunConfig {
    pub algorithm: Algorithm,
    pub model: PathBuf,
    /// The adapter this run trains, when it trains one. `None` for `full` and
    /// `partial`, which have no adapter at all - not an adapter of rank zero.
    pub lora: Option<LoraRunConfig>,
    /// What the run writes when it finishes, and what kind of thing that is.
    pub output: OutputConfig,
    pub training: TrainConfig,
    pub metrics: MetricsConfig,
    pub evaluation: Option<EvaluationConfig>,
    pub checkpoint: Option<CheckpointConfig>,
    pub observe: Option<ObserveConfig>,
    /// The frozen anchor a KL term scores against, when the document declares
    /// one. `None` means the reference is this model with its adapter
    /// disabled, valid only while the base weights stay frozen.
    pub reference: Option<ReferenceConfig>,
    /// The `[serving]` section: how the run's weights are served once they
    /// exist. `None` = the defaults (placement `device`, no expert cache).
    pub serving: Option<ServingConfig>,
}

/// The `[serving]` section of a run, validated at build. The operator's
/// spellings are kept as written - `auto` included - because the planner
/// resolves them when the run is created, and the resolved placement is what
/// the run record carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServingConfig {
    pub experts: ExpertsConfig,
}

/// `[serving.experts]`: the expert placement requested for serving.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertsConfig {
    /// `device`, `host` or `auto` (validated at build; `auto` needs the planner).
    pub placement: Option<String>,
    /// MoE layers kept on the host, counted from the end; 0 = all. Ignored
    /// unless the placement is `host`.
    pub host_layers: Option<u32>,
    /// The expert device-cache budget as spelled, or `auto`.
    pub device_cache: Option<DeviceCacheRequest>,
    pub history_dir: Option<PathBuf>,
    pub route_sample_every: Option<std::num::NonZeroU32>,
    /// Decoded rows between two revisions of the expert pins; `None` pins
    /// nothing.
    pub repin_every: Option<std::num::NonZeroU32>,
}

/// A device-cache budget as the configuration spells it: `auto`, or a byte
/// count (`"6GiB"`, `4096`, `"0"` = disabled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceCacheRequest {
    Auto,
    Bytes(u64),
}

impl ExpertsConfig {
    /// Whether any field asks the planner for its proposal (`auto`).
    pub fn needs_planner(&self) -> bool {
        self.placement.as_deref() == Some("auto")
            || (self.placement.as_deref() == Some("host")
                && self.device_cache == Some(DeviceCacheRequest::Auto))
    }

    /// The resolved placement when no `auto` spelling is left; `Err(field)`
    /// names the field the planner has to resolve. The spellings were
    /// validated at build, so an unknown one cannot reach here.
    pub fn to_placement(&self) -> std::result::Result<retrograd_core::ExpertPlacement, String> {
        use retrograd_core::ExpertPlacementMode;
        let mode = match self.placement.as_deref() {
            None | Some("device") => ExpertPlacementMode::Device,
            Some("host") => ExpertPlacementMode::Host,
            Some("auto") => return Err("serving.experts.placement".into()),
            Some(other) => return Err(format!("serving.experts.placement = `{other}`")),
        };
        if mode == ExpertPlacementMode::Device {
            return Ok(retrograd_core::ExpertPlacement::device());
        }
        let device_cache_bytes = match self.device_cache {
            None => 0,
            Some(DeviceCacheRequest::Bytes(bytes)) => bytes,
            Some(DeviceCacheRequest::Auto) => return Err("serving.experts.device_cache".into()),
        };
        Ok(retrograd_core::ExpertPlacement {
            mode,
            host_layers: self.host_layers.unwrap_or(0),
            device_cache_bytes,
        })
    }
}

impl RunConfig {
    /// The chat-template variables this run renders its conversations with, as
    /// the JSON object the runtime takes. `None` when it sets none: serving the
    /// run's weights through their template must render what training
    /// rendered, `enable_thinking = false` included.
    pub fn chat_template_variables_json(&self) -> Option<String> {
        match &self.algorithm {
            Algorithm::Sft(sft) if !sft.template_variables.is_empty() => {
                Some(sft.template_variables_json())
            }
            Algorithm::AgentGrpo(agent) if !agent.template_variables.is_empty() => {
                Some(agent.template_variables_json())
            }
            _ => None,
        }
    }
}

/// Which training objective a run carries, with that objective's own settings.
#[derive(Clone, Debug)]
pub enum Algorithm {
    Sft(SftConfig),
    Ppo(PpoConfig),
    Grpo(GrpoConfig),
    /// On-policy distillation against a frozen teacher. A rollout objective
    /// like `Grpo`, with the teacher's log-probability of the student's own
    /// token in place of a reward.
    Distill(DistillConfig),
    /// Multi-turn GRPO against a judge and an environment. A rollout objective
    /// like `Grpo`, with a trajectory in place of a completion.
    ///
    /// Boxed: `AgentRunConfig` carries the whole agentic declaration - scenario
    /// generation, environment, MCP servers - and inlining it would make every
    /// `Algorithm` the size of the largest variant, including the SFT run that
    /// holds three fields.
    AgentGrpo(Box<AgentRunConfig>),
    /// Offline preference optimization: supervised, with two sequences per
    /// example (a chosen and a rejected response to one prompt) and nothing
    /// generated.
    Preference(PreferenceConfig),
    /// Typed questions to a decision model: the options of each question
    /// scored in one forward pass, trained through a softmax over them.
    Decision(DecisionConfig),
}

#[derive(Clone, Debug)]
pub struct LoraRunConfig {
    pub config: LoraConfig,
    /// Existing adapter GGUF to resume training from, instead of creating a
    /// fresh adapter. Rank, alpha, and targets then come from the file.
    pub init_adapter: Option<PathBuf>,
}

/// What a finished run writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputConfig {
    pub path: PathBuf,
    pub kind: OutputKind,
}

/// Which kind of result an output path holds.
///
/// Not interchangeable, and not inferable from the extension: three different
/// things are GGUFs here, and only one of them loads with
/// `llama_adapter_lora_init`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputKind {
    /// A portable LoRA adapter. The only kind a `lora` run produces.
    Adapter,
    /// A Retrograd bundle: the trained base tensors by absolute value, plus the
    /// adapter when the run has one. Requires the matching base model and this
    /// loader; it is not a standalone model.
    Trainable,
    /// A standalone model GGUF: the model written back out with the trained
    /// weights in it, readable by any GGUF loader.
    ///
    /// Only for policies that train base tensors and no adapter. The
    /// architecture is checked against the model, because a document has none.
    Model,
}

impl OutputKind {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 3] = [Self::Adapter, Self::Trainable, Self::Model];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Adapter => "adapter",
            Self::Trainable => "trainable",
            Self::Model => "model",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "adapter" => Ok(Self::Adapter),
            "trainable" => Ok(Self::Trainable),
            "model" => Ok(Self::Model),
            other => Err(Error::config(format!(
                "output.kind must be adapter, trainable or model; got '{other}'"
            ))),
        }
    }
}

impl std::fmt::Display for OutputKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug)]
pub struct MetricsConfig {
    pub tensorboard_dir: Option<PathBuf>,
    pub wandb_export_dir: Option<PathBuf>,
}

/// `[observe]`: live export of the rollouts of PPO, GRPO and agentic GRPO.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObserveConfig {
    pub directory: PathBuf,
    /// Exports the texts of one update in `every`, counted from one.
    pub every: u32,
    /// Cut applied to every exported text; `0` keeps them whole.
    pub max_text_chars: usize,
}

/// Evaluation policy shared by SFT, PPO, and GRPO. An iteration is one SFT
/// epoch or one PPO/GRPO rollout update.
#[derive(Clone, Debug)]
pub struct EvaluationConfig {
    pub data: PathBuf,
    pub every_iterations: u32,
    pub patience: Option<u32>,
    pub min_delta: f64,
    /// Caps a rollout evaluation at this many prompts, taken evenly spaced
    /// across the dataset. Rollout evaluations generate one completion per
    /// prompt, so their cost scales with the dataset; SFT evaluation is a
    /// forward pass and ignores this.
    pub max_examples: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointMode {
    Steps,
    BestEval,
    StepsAndBestEval,
}

impl CheckpointMode {
    /// The `checkpoint.mode` spellings, in declaration order.
    pub const NAMES: [&'static str; 3] = ["steps", "best_eval", "steps_and_best_eval"];

    pub fn includes_steps(self) -> bool {
        matches!(self, Self::Steps | Self::StepsAndBestEval)
    }

    pub fn includes_best_eval(self) -> bool {
        matches!(self, Self::BestEval | Self::StepsAndBestEval)
    }
}

#[derive(Clone, Debug)]
pub struct CheckpointConfig {
    pub directory: PathBuf,
    pub mode: CheckpointMode,
    pub every_steps: Option<u64>,
    /// Complete checkpoint to resume from: the `.state` directory, or the
    /// adapter GGUF whose sibling `.state` directory resolves unambiguously.
    /// A GGUF on its own is a cold adapter load (`lora.init_adapter`), never a
    /// resume, so the two are mutually exclusive.
    pub resume_from: Option<PathBuf>,
}
/// Order in which training prompts are drawn across updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptOrder {
    /// Strict round-robin over the prompt file (bit-exact reference behavior).
    Sequential,
    /// A seeded permutation re-drawn each full pass over the dataset, so
    /// correlated adjacent prompts do not always land in the same update.
    Shuffled,
}
/// Seed a run gets when no `[lora].seed` names one: the dataset permutation
/// and the adapter initialization share it, so a run that trains base tensors
/// and has no `[lora]` section still shuffles reproducibly.
pub const DEFAULT_SEED: u32 = 42;
/// Target set a config gets when `lora.targets` is absent: every attention and
/// feed-forward projection, the set that actually trains well. `targets =
/// ['auto']` is still how you defer to the runtime's per-architecture choice.
pub const DEFAULT_TARGETS: [&str; 7] = ["q", "k", "v", "o", "ffn_up", "ffn_down", "ffn_gate"];
/// Expands LoRA target aliases (`q`, `v`, `qkv`, `ffn_up`,...) into tensor patterns.
/// Shared by the TOML config and the `preflight` CLI command.
pub fn parse_targets(values: &[String]) -> Result<TargetSet> {
    if values.is_empty()
        || values
            .iter()
            .any(|value| value.eq_ignore_ascii_case("auto"))
    {
        if values.len() <= 1 {
            return Ok(TargetSet::Auto);
        }
        return Err(Error::config(
            "lora.targets = ['auto'] cannot be combined with other targets",
        ));
    }
    let mut patterns = Vec::new();
    for value in values {
        let pattern = match value.as_str() {
            "q" => "blk.*.attn_q.weight",
            "k" => "blk.*.attn_k.weight",
            "v" => "blk.*.attn_v.weight",
            // The fused projection of the architectures that have one
            // (ModernBERT): `q`, `k` and `v` match nothing there.
            "qkv" => "blk.*.attn_qkv.weight",
            "o" => "blk.*.attn_output.weight",
            "ffn_up" => "blk.*.ffn_up.weight",
            "ffn_down" => "blk.*.ffn_down.weight",
            "ffn_gate" => "blk.*.ffn_gate.weight",
            custom if custom.contains('*') || custom.contains(".weight") => custom,
            _ => return Err(Error::config(format!("unknown LoRA target '{value}'"))),
        };
        patterns.push(pattern.to_string());
    }
    Ok(TargetSet::Patterns(patterns))
}
