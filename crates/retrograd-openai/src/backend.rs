//! The serving backend: a [`DecodeBackend`] that can also render prompts,
//! driven by the session's scheduler on the one thread that owns the weights.
//!
//! [`Engine`] is the production implementation -
//! inference only, no optimizer, no training state - so a `Target::Cold`
//! request is served by the same step-wise engine the rollouts run on.
//! [`EngineLoader`] builds it from a [`WeightsSpec`]; the crate's tests use
//! [`crate::testing::FakeLoader`]'s fake instead.

use retrograd_core::{EngineConfig, Result as CoreResult, TrainConfig};
use retrograd_decision::request::SystemOneRequest;
use retrograd_engine::{
    Decision, DecisionInfo, Engine, EngineOptions, ExpertCacheOp, decision_metadata,
    generation_batch,
};
use retrograd_infer::experts::pins::{ExpertPinner, PinChange, PinGroup};
use retrograd_infer::experts::{Bank, ExpertHistory, ModelShards};
use retrograd_infer::{DecodeBackend, SchedulerOptions};

use crate::error::OpenAiError;
use crate::experts::ExpertRoutes;
use crate::render::PromptModel;
use crate::request::ToolConstraint;
use crate::session::WeightsSpec;

/// A decode backend that also answers the read-only prompt-rendering queries:
/// what the session drives through the scheduler.
pub trait ServeBackend: DecodeBackend + PromptModel {
    /// Sets the engine-level reasoning budget (tokens; `-1`: the model
    /// decides). The runtime builds each request's budget machine from the
    /// engine's plan. The serving session drains requests before changing it.
    fn set_reasoning_budget(&mut self, budget: i32) -> CoreResult<()>;
    /// Whether the loaded model declares a pooling mode, i.e. can produce a
    /// sequence embedding at all. A causal chat model without one gets no
    /// embedding invented by averaging.
    fn supports_embeddings(&self) -> CoreResult<bool>;
    /// The pooled embedding of one token sequence. Prefill-only: the runtime
    /// clears the KV before and after, so it never shares KV with a
    /// generation whose attention mode differs.
    fn embed(&mut self, tokens: &[i32]) -> CoreResult<Vec<f32>>;
    /// Answers the questions of `request` with the decision head `info`
    /// describes: one forward pass per question variant, no generation slot,
    /// the active adapter applied. Only called on a backend loaded with
    /// [`ServingBackend::decision`] set.
    fn decide(
        &mut self,
        info: &DecisionInfo,
        request: &SystemOneRequest,
    ) -> Result<Decision, OpenAiError>;
    /// The routing counts since the last call, one row per bank in the order
    /// the loader reported, and clears them. Empty without telemetry.
    fn take_expert_routes(&mut self) -> CoreResult<Vec<Vec<u32>>> {
        Ok(Vec::new())
    }
    /// Unpins, then pins, each change in order, between two steps. Returns
    /// the experts the cache could not pin, by layer.
    fn apply_expert_pins(&mut self, _changes: &[PinChange]) -> CoreResult<Vec<(u32, Vec<u32>)>> {
        Ok(Vec::new())
    }
    /// What the adapter file at `path` carries about the decision head it was
    /// trained for (`adapter.decision.*`, the prefix removed); empty when it
    /// carries nothing.
    fn adapter_decision_metadata(
        &self,
        _path: &std::path::Path,
    ) -> CoreResult<std::collections::BTreeMap<String, String>> {
        Ok(std::collections::BTreeMap::new())
    }
}

impl ServeBackend for Engine {
    fn take_expert_routes(&mut self) -> CoreResult<Vec<Vec<u32>>> {
        let snapshot = self.expert_route_counts()?;
        self.reset_expert_route_counts()?;
        Ok(snapshot.banks.into_iter().map(|bank| bank.counts).collect())
    }

    fn apply_expert_pins(&mut self, changes: &[PinChange]) -> CoreResult<Vec<(u32, Vec<u32>)>> {
        let mut rejected = Vec::new();
        for change in changes {
            self.expert_cache_apply(ExpertCacheOp::Unpin, change.layer, &change.unpin)?;
            let resident =
                self.expert_cache_apply(ExpertCacheOp::Pin, change.layer, &change.pin)?;
            // Pinning stops at the first expert that finds no slot.
            if let Some(refused) = change.pin.get(resident..).filter(|rest| !rest.is_empty()) {
                rejected.push((change.layer, refused.to_vec()));
            }
        }
        Ok(rejected)
    }

    fn set_reasoning_budget(&mut self, budget: i32) -> CoreResult<()> {
        Ok(Engine::set_reasoning_budget(self, budget)?)
    }

    fn supports_embeddings(&self) -> CoreResult<bool> {
        Ok(Engine::supports_embeddings(self)?)
    }

    fn embed(&mut self, tokens: &[i32]) -> CoreResult<Vec<f32>> {
        Ok(Engine::embed(self, tokens)?)
    }

    fn decide(
        &mut self,
        info: &DecisionInfo,
        request: &SystemOneRequest,
    ) -> Result<Decision, OpenAiError> {
        Ok(Engine::decide(self, info, request)?)
    }

    fn adapter_decision_metadata(
        &self,
        path: &std::path::Path,
    ) -> CoreResult<std::collections::BTreeMap<String, String>> {
        retrograd_engine::adapter_decision_metadata(path)
    }
}

impl PromptModel for Engine {
    fn supports_native_tools(&self) -> CoreResult<bool> {
        Ok(Engine::chat_template_supports_tools(self)?)
    }

    fn tool_call_parser(&self, tools_json: &str) -> CoreResult<Option<String>> {
        Ok(Engine::tool_call_parser(self, Some(tools_json))?)
    }

    fn tool_call_grammar(
        &self,
        tools_json: &str,
        constraint: &ToolConstraint,
    ) -> CoreResult<Option<String>> {
        let (mode, forced) = match constraint {
            ToolConstraint::Required => (0, None),
            ToolConstraint::Forced(name) => (1, Some(name.as_str())),
            ToolConstraint::AtMostOne => (2, None),
        };
        Ok(Engine::tool_call_grammar(self, tools_json, mode, forced)?)
    }

    fn format_chat(&self, messages_json: &str, tools_json: Option<&str>) -> CoreResult<String> {
        Ok(Engine::format_chat_messages(
            self,
            messages_json,
            tools_json,
            true,
        )?)
    }

    fn tokenize(&self, text: &str) -> CoreResult<Vec<i32>> {
        Ok(Engine::tokenize_text(self, text)?)
    }

    fn context_size(&self) -> CoreResult<usize> {
        // Widening u32 -> usize.
        Ok(Engine::context_size(self)? as usize)
    }
}

fn history_shards(model: &std::path::Path) -> Option<ModelShards> {
    let result = (|| -> CoreResult<ModelShards> {
        let first = ModelShards::capture([model.to_path_buf()])?;
        let shards = ModelShards::capture(retrograd_engine::gguf_shard_paths(model)?)?;
        first.verify()?;
        Ok(shards)
    })();
    match result {
        Ok(shards) => Some(shards),
        Err(error) => {
            tracing::warn!(model = %model.display(), %error, "could not identify model shards; using in-memory telemetry");
            None
        }
    }
}

/// A loaded serving backend plus the scheduler options its geometry implies.
pub struct ServingBackend {
    pub backend: Box<dyn ServeBackend>,
    pub scheduler: SchedulerOptions,
    /// Routing telemetry, its history and the expert pins.
    pub experts: ExpertRoutes,
    /// The decision head, with the spec's options applied, when the model is
    /// a decision model. Such a backend answers decisions only: the session
    /// neither initializes nor pumps its scheduler.
    pub decision: Option<DecisionInfo>,
}

/// Builds the serving backend from a weights spec, on the thread that will own
/// it (the backend never crosses a thread boundary, so it need not be `Send`
/// beyond the box).
pub trait Loader: Send + Sync + 'static {
    fn load(
        &self,
        spec: &WeightsSpec,
        queue: usize,
        admission: retrograd_infer::AdmissionMode,
    ) -> Result<ServingBackend, OpenAiError>;
}

/// The name a spec's adapter is registered under: its path, which is what the
/// model ids of a frontend name it by. Two specs naming the same adapter file
/// share the registered adapter - the base is not reloaded for a checkpoint
/// change.
pub fn adapter_name(adapter: &std::path::Path) -> String {
    adapter.to_string_lossy().into_owned()
}

/// Sequence slots of a serving pool when the configuration names none.
///
/// The pool's KV holds `n_ctx` cells per slot, so this is also a memory
/// multiplier; every frontend lets the operator lower it.
pub const DEFAULT_SERVING_SLOTS: u32 = 8;

/// Loads with a [`retrograd_engine::Engine`], configured for inference the way
/// `retrograd chat` configures it: the geometry of a run's dedicated generation
/// context, so serving is bit-identical to what a trainer would generate.
pub struct EngineLoader;

impl Loader for EngineLoader {
    fn load(
        &self,
        spec: &WeightsSpec,
        queue: usize,
        admission: retrograd_infer::AdmissionMode,
    ) -> Result<ServingBackend, OpenAiError> {
        // The header alone says whether this is a decision model, before any
        // weight is mapped.
        if decision_metadata(&spec.model)?.decision_type.is_some() {
            return load_decision(spec, queue, admission);
        }
        if spec.decision != crate::session::DecisionOptions::default() {
            return Err(OpenAiError::invalid(format!(
                "{} is not a decision model: the decision options do not apply to it",
                spec.model.display()
            )));
        }
        let defaults = TrainConfig::default();
        // Generation decodes the prompt in `n_batch` chunks inside one context,
        // so the batch only has to stay within the window.
        let n_batch = defaults.n_batch.min(spec.n_ctx);
        let training = TrainConfig {
            n_ctx: spec.n_ctx,
            n_batch,
            n_ubatch: defaults.n_ubatch.min(n_batch),
            device: spec.device,
            generation_concurrency: spec.n_seq_max.unwrap_or(DEFAULT_SERVING_SLOTS),
            ..defaults
        };
        // The expert placement travels beside the geometry: it is an inference
        // option, not part of the training configuration the geometry derives from.
        let shards = spec
            .expert_history
            .as_ref()
            .and_then(|_| history_shards(&spec.model));
        let mut engine = Engine::from_train_config_with(
            &spec.model,
            &training,
            &EngineOptions {
                experts: spec.experts.clone(),
            },
        )?;
        if let Some(adapter) = &spec.adapter {
            // Registered under its name, not applied: the scheduler activates
            // the adapter each request asks for, so several checkpoints of this
            // base can be resident and switched without a reload.
            engine.load_lora_named(&adapter_name(adapter), adapter)?;
        }
        if let Some(variables) = &spec.chat_template_variables {
            engine.set_chat_template_variables(variables)?;
        }
        let experts = if let Some(options) = &spec.expert_history {
            engine.set_expert_route_sampling(options.sample_every.get())?;
            let banks: Vec<Bank> = engine
                .expert_route_counts()?
                .banks
                .into_iter()
                .map(|route| Bank {
                    layer: route.bank.layer,
                    role: route.bank.role,
                    n_expert: route.counts.len(),
                })
                .collect();
            let pins = match options.repin_every {
                Some(repin_every) => expert_pinner(&engine, &banks, repin_every)?,
                None => None,
            };
            let history = shards.and_then(|shards| {
                match ExpertHistory::start(options.dir.clone(), shards, banks.clone()) {
                    Ok(history) => Some(history),
                    Err(error) => {
                        tracing::warn!(%error, "could not start expert history; using in-memory telemetry");
                        None
                    }
                }
            });
            ExpertRoutes::new(banks, history, pins)
        } else {
            ExpertRoutes::default()
        };
        let n_vocab = engine.vocab_size()?;
        let scheduler = SchedulerOptions {
            mode: admission,
            n_batch: generation_batch(&training, n_vocab) as usize,
            queue_capacity: queue.max(1),
            ..SchedulerOptions::default()
        };
        Ok(ServingBackend {
            backend: Box::new(engine),
            scheduler,
            experts,
            decision: None,
        })
    }
}

/// The pin policy over the engine's cache groups; `None`, with a warning,
/// when no group can hold a pin (no device cache, or one too small to keep
/// a victim outside its pins).
fn expert_pinner(
    engine: &Engine,
    banks: &[Bank],
    repin_every: std::num::NonZeroU32,
) -> CoreResult<Option<ExpertPinner>> {
    let stats = engine.expert_stats()?;
    let mut groups: Vec<PinGroup> = stats
        .groups
        .iter()
        .map(|group| PinGroup {
            layers: Vec::new(),
            // Negative counts would be a runtime bug; they give no pins.
            n_expert: u32::try_from(group.n_expert).unwrap_or(0),
            pin_limit: usize::try_from(group.pin_limit).unwrap_or(0),
        })
        .collect();
    let mut layers: Vec<u32> = banks.iter().map(|bank| bank.layer).collect();
    layers.dedup();
    for layer in layers {
        if let Some(group) = engine
            .expert_cache_group(layer)?
            .and_then(|id| groups.get_mut(id))
        {
            group.layers.push(layer);
        }
    }
    let pins = ExpertPinner::new(groups, repin_every);
    if pins.is_active() {
        Ok(Some(pins))
    } else {
        tracing::warn!("expert pins have no effect: no expert cache group has room for a pin");
        Ok(None)
    }
}

/// Loads a decision model in the geometry its answers were checked in: the
/// engine defaults (one 512-token micro-batch, the longest prompt an encoder
/// reads in one pass, as llama-server's default), the spec's context, device
/// and slots. The template override and the head options are applied here, so
/// a template that does not parse or an option the head refuses fails the
/// load, not a client's request. Adapters are registered by the session on
/// first use.
fn load_decision(
    spec: &WeightsSpec,
    queue: usize,
    admission: retrograd_infer::AdmissionMode,
) -> Result<ServingBackend, OpenAiError> {
    // A decision model is an encoder: it has no expert banks to place, and the
    // placement fields are refused rather than ignored.
    if spec.experts != Default::default() {
        return Err(OpenAiError::invalid(format!(
            "{} is a decision model: expert placement does not apply to it (device only)",
            spec.model.display()
        )));
    }
    if spec.expert_history.is_some() {
        return Err(OpenAiError::invalid(format!(
            "{} is a decision model: expert history does not apply to it",
            spec.model.display()
        )));
    }
    let n_seq_max = spec.n_seq_max.unwrap_or(DEFAULT_SERVING_SLOTS);
    let mut engine = Engine::new(
        &spec.model,
        &EngineConfig {
            n_ctx: spec.n_ctx,
            n_seq_max,
            device: spec.device,
            ..EngineConfig::default()
        },
    )?;
    let options = &spec.decision;
    if let Some(path) = &options.template {
        let source = std::fs::read_to_string(path).map_err(|error| {
            retrograd_core::Error::config(format!(
                "cannot read the decision template {}: {error}",
                path.display()
            ))
        })?;
        engine.set_decision_template(Some(&source))?;
    }
    let mut info = engine.decision_info()?;
    if let Some(max_head_tokens) = options.max_head_tokens {
        info = info.with_max_head_tokens(max_head_tokens)?;
    }
    if let Some(pack) = options.pack {
        // Widening u32 -> usize.
        let slots = n_seq_max as usize;
        if pack == 0 || pack > slots {
            return Err(OpenAiError::invalid(format!(
                "decision pack must be between 1 and the {slots} sequence slots; got {pack}"
            )));
        }
        info = info.with_packing(pack);
    }
    Ok(ServingBackend {
        backend: Box::new(engine),
        scheduler: SchedulerOptions {
            mode: admission,
            queue_capacity: queue.max(1),
            ..SchedulerOptions::default()
        },
        decision: Some(info),
        experts: ExpertRoutes::default(),
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use retrograd_core::{Device, ExpertPlacement, ExpertPlacementMode};

    use super::*;
    use crate::session::WeightsSpec;

    fn decision_fixture() -> Option<PathBuf> {
        std::env::var_os("RETRO_TINYLAYA_FIXTURE")
            .map(PathBuf::from)
            .or_else(|| {
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures/decision/tinylaya-for-testing-Q8_0.gguf");
                path.is_file().then_some(path)
            })
    }

    #[test]
    fn a_decision_model_refuses_a_non_device_expert_placement() {
        let Some(model) = decision_fixture() else {
            eprintln!("skipping: no decision fixture");
            return;
        };
        let spec = WeightsSpec {
            model,
            adapter: None,
            n_ctx: 512,
            device: Device::Cpu,
            n_seq_max: None,
            chat_template_variables: None,
            decision: Default::default(),
            expert_history: None,
            experts: ExpertPlacement {
                mode: ExpertPlacementMode::Host,
                host_layers: 0,
                device_cache_bytes: 0,
            },
        };
        let error = match EngineLoader.load(&spec, 8, retrograd_infer::AdmissionMode::Continuous) {
            Ok(_) => panic!("a decision model must refuse a host expert placement"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("decision model"), "{error}");
    }
}
