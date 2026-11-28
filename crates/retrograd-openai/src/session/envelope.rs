//! The messages of the session thread's inbox: one per request kind, plus the
//! control messages (stats, wake, shutdown).

use retrograd_decision::Json;
use retrograd_engine::Decision;
use tokio::sync::oneshot;

use crate::error::OpenAiError;
use crate::request::GenerationRequest;

use super::types::{EmbedItem, EmbeddingOutcome, EngineStats, ServingJob, WeightsSpec};

pub(crate) enum Envelope {
    Job(Job),
    /// Prefill-only embedding extraction on the loaded backend: no generation
    /// slot is taken, and live requests are drained first.
    Embed {
        spec: WeightsSpec,
        inputs: Vec<EmbedItem>,
        reply: oneshot::Sender<Result<EmbeddingOutcome, OpenAiError>>,
    },
    /// A `/v1/systemone` request on a decision model: one forward pass per
    /// question, on the session's thread. The body is validated there, against
    /// the readout of the loaded model.
    Decide {
        spec: WeightsSpec,
        body: Box<Json>,
        reply: oneshot::Sender<Result<Decision, OpenAiError>>,
    },
    Stats(oneshot::Sender<Option<EngineStats>>),
    /// Nothing to do but look at the flags: sent so a thread asleep on an idle
    /// model notices a yield without waiting out its timeout.
    Wake,
    Shutdown(oneshot::Sender<()>),
}

pub(crate) struct Job {
    pub(crate) spec: WeightsSpec,
    /// `None` loads and answers nothing. Boxed: the envelope enum is sent
    /// through a bounded channel and the request is the large field.
    pub(crate) prompt: Option<Box<GenerationRequest>>,
    pub(crate) reply: oneshot::Sender<Result<Option<ServingJob>, OpenAiError>>,
}
