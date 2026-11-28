//! The public contracts of the serving session: what a request names
//! ([`WeightsSpec`]), what holding the device looks like ([`DeviceLease`],
//! [`Lease`]), what a submitted request hands back ([`ServingJob`]) and what a
//! stats call reports ([`EngineStats`]).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use retrograd_agent_core::parser::ToolCallParser;
use retrograd_core::{Device, ExpertPlacement};
use retrograd_engine::{AdapterRowsInfo, EngineMemory};
use retrograd_infer::{AdmissionMode, EventStream, KvStats};

use crate::error::OpenAiError;

/// Everything needed to rebuild the weights one model id names. Equality of
/// the *base* fields (model, context, device, chat-template variables) is
/// what decides whether the loaded backend can answer without a reload; the
/// adapter is switched without one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightsSpec {
    /// The base GGUF, or a full-weight export.
    pub model: PathBuf,
    /// `None` serves the model alone.
    pub adapter: Option<PathBuf>,
    pub n_ctx: u32,
    pub device: Device,
    /// Sequence slots of the serving pool (the `n_seq_max` of the engine).
    /// `None` is [`DEFAULT_SERVING_SLOTS`](crate::backend::DEFAULT_SERVING_SLOTS).
    pub n_seq_max: Option<u32>,
    /// The chat-template variables the run rendered its data with, as JSON.
    pub chat_template_variables: Option<String>,
    /// What replaces the decision head's own settings, for a decision model.
    /// All absent: the model's.
    pub decision: DecisionOptions,
    /// Where the routed expert banks of a MoE model live. A different
    /// placement is a different set of resident weights, so it is part of the
    /// base identity: two specs differing only here do NOT share a loaded
    /// backend. `device` (the default) is today's behaviour.
    pub experts: ExpertPlacement,
    /// Routing telemetry and its state directory, when enabled.
    pub expert_history: Option<retrograd_infer::experts::ExpertHistoryOptions>,
}

impl WeightsSpec {
    /// Whether `other` runs on the same loaded base (adapter excluded).
    pub(crate) fn same_base(&self, other: &WeightsSpec) -> bool {
        self.model == other.model
            && self.n_ctx == other.n_ctx
            && self.device == other.device
            && self.n_seq_max == other.n_seq_max
            && self.chat_template_variables == other.chat_template_variables
            && self.decision == other.decision
            && self.experts == other.experts
            && self.expert_history == other.expert_history
    }
}

/// The settings of a decision head an operator may replace. Each one changes
/// the answers, so the defaults are the model's: what llama-server serves from
/// the same file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecisionOptions {
    /// A Jinja source rendered in place of the model's `systemone` template.
    /// It takes the same context, so it must keep one marker per option.
    pub template: Option<PathBuf>,
    /// Replaces `<arch>.decision.max_head_tokens`, for a model that reads its
    /// options at markers: how many tokens of the question and its options
    /// survive the truncation.
    pub max_head_tokens: Option<usize>,
    /// How many questions one forward pass may evaluate together, within the
    /// sequence slots. 1 when absent: several sequences in one pass change the
    /// shapes of the matrix products, so an answer would depend on the other
    /// questions of its request and drift from llama-server's (by 1e-1 on a
    /// sensitive model). Raise it for throughput only.
    pub pack: Option<usize>,
}

/// What holding the device looks like to whoever lends it. Dropped to give it
/// back.
pub type Lease = Box<dyn std::any::Any + Send>;

/// Whoever decides who may use the device. A server lends it from the permit
/// its training runs queue on; a process serving one model owns it outright.
pub trait DeviceLease: Send + Sync + 'static {
    /// Takes the device, or refuses with the reason a client can act on.
    fn acquire(&self) -> Result<Lease, OpenAiError>;
}

/// The lease of a process with nothing else to share the device with.
pub struct Unshared;

impl DeviceLease for Unshared {
    fn acquire(&self) -> Result<Lease, OpenAiError> {
        Ok(Box::new(()))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SessionOptions {
    /// How long a loaded model may sit unused before it is dropped and the
    /// device given back. `None` keeps it for the life of the process.
    pub idle: Option<Duration>,
    /// Requests waiting for admission. One more is refused with a 503.
    pub queue: usize,
    /// How queued requests are admitted. Serving defaults to `Continuous` (a
    /// freed slot is refilled at the next step); `Lockstep` is for evaluation
    /// and tests that need the canonical wave order.
    pub admission: AdmissionMode,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            idle: Some(Duration::from_secs(300)),
            queue: 8,
            admission: AdmissionMode::Continuous,
        }
    }
}

/// A submitted chat request, rendered and queued: the caller reads the answer
/// off `stream` while the session thread decodes.
pub struct ServingJob {
    pub stream: EventStream,
    pub prompt_tokens: usize,
    /// The tool-call reader the rendering chose, if any.
    pub reader: Option<Arc<dyn ToolCallParser>>,
}

/// One input of an embeddings request: a text (tokenized on the session's
/// thread, with the model's own tokenizer) or a token list as the client sent
/// it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedItem {
    Text(String),
    Tokens(Vec<i32>),
}

/// The answer to an embeddings request: one vector per input, and each
/// input's token count for the usage.
#[derive(Clone, Debug)]
pub struct EmbeddingOutcome {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: Vec<usize>,
}

/// A point-in-time report of the serving session, for a stats endpoint.
#[derive(Clone, Debug)]
pub struct EngineStats {
    /// The weights currently loaded.
    pub spec: WeightsSpec,
    /// The adapters registered on the backend, by name.
    pub adapters: Vec<String>,
    /// Prefix-cache counters.
    pub kv: KvStats,
    /// KV-pool occupancy.
    pub memory: EngineMemory,
    /// Requests waiting for admission.
    pub queued: usize,
    /// Live sequences.
    pub live: usize,
    /// The active adapter, `None` for the base model.
    pub adapter: Option<String>,
    /// The adapters served per row (sharing decodes), by name.
    pub row_adapters: Vec<String>,
    /// What the per-row adapters cost on the device.
    pub adapter_rows: AdapterRowsInfo,
}
