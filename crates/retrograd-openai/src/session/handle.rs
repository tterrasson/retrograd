//! The handle every request goes through: [`Session`]. Cheap to share; the
//! thread ends when the last handle is dropped.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use retrograd_decision::Json;
use retrograd_engine::Decision;
use tokio::sync::oneshot;

use crate::backend::Loader;
use crate::error::OpenAiError;
use crate::render::Sampled;
use crate::request::GenerationRequest;

use super::collect::collect;
use super::envelope::{Envelope, Job};
use super::types::{
    DeviceLease, EmbedItem, EmbeddingOutcome, EngineStats, ServingJob, SessionOptions, Unshared,
    WeightsSpec,
};
use super::worker::Worker;

/// The handle every request goes through. Cheap to share; the thread ends when
/// the last handle is dropped.
pub struct Session {
    jobs: SyncSender<Envelope>,
    yield_requested: Arc<AtomicBool>,
    loaded: Arc<Mutex<Option<WeightsSpec>>>,
}

impl Session {
    pub fn new(
        loader: Arc<dyn Loader>,
        lease: Arc<dyn DeviceLease>,
        options: SessionOptions,
    ) -> Result<Self, OpenAiError> {
        let (jobs, inbox) = mpsc::sync_channel(options.queue.max(1) + 1);
        let yield_requested = Arc::new(AtomicBool::new(false));
        let loaded = Arc::new(Mutex::new(None));
        let worker = Worker {
            loader,
            lease,
            idle: options.idle,
            queue: options.queue,
            admission: options.admission,
            yield_requested: yield_requested.clone(),
            published: loaded.clone(),
            expert_drains: std::cell::RefCell::default(),
        };
        std::thread::Builder::new()
            .name("retrograd-serve".into())
            .spawn(move || worker.run(inbox))
            .map_err(|error| {
                OpenAiError::internal(format!("could not start the serving thread: {error}"))
            })?;
        Ok(Self {
            jobs,
            yield_requested,
            loaded,
        })
    }

    /// A session over [`crate::testing::FakeLoader`], for tests that need the
    /// contract and no model.
    pub fn fake() -> Self {
        Self::new(
            Arc::new(crate::testing::FakeLoader::default()),
            Arc::new(Unshared),
            SessionOptions::default(),
        )
        .expect("the serving thread starts")
    }

    /// Loads `spec` now rather than at the first request, so a model that does
    /// not load fails at startup instead of on a client's first call.
    pub async fn preload(&self, spec: WeightsSpec) -> Result<(), OpenAiError> {
        self.submit(spec, None).await.map(|_| ())
    }

    /// Answers one request with the weights `spec` names: the request is
    /// submitted, its event stream drained whole, and the answers read back -
    /// one per choice when the request asked for `n > 1`.
    pub async fn complete(
        &self,
        spec: WeightsSpec,
        request: GenerationRequest,
    ) -> Result<Vec<Sampled>, OpenAiError> {
        let job = self.open(spec, request).await?;
        let prompt_tokens = job.prompt_tokens;
        let reader = job.reader;
        let collecting_reader = reader.clone();
        let collected = tokio::task::spawn_blocking(move || collect(job.stream, collecting_reader))
            .await
            .map_err(|_| OpenAiError::internal("the answer collection was cancelled"))??;
        Ok(collected
            .into_iter()
            .map(|choice| Sampled {
                text: choice.text,
                prompt_tokens,
                completion_tokens: choice.tokens,
                stopped_at_eog: choice.stopped,
                reader: reader.clone(),
                logprobs: choice.wants_logprobs.then_some(choice.logprobs),
                reasoning_tokens: choice.reasoning_tokens,
                cached_tokens: choice.cached_tokens,
            })
            .collect())
    }

    /// Submits one request with the weights `spec` names and hands back its
    /// live event stream, for a caller that streams the answer while the
    /// session thread decodes it. Dropping [`ServingJob::stream`] cancels the
    /// request: the scheduler removes it at its next step and returns its slot.
    pub async fn open(
        &self,
        spec: WeightsSpec,
        request: GenerationRequest,
    ) -> Result<ServingJob, OpenAiError> {
        self.submit(spec, Some(request))
            .await?
            .ok_or_else(|| OpenAiError::internal("the serving thread answered without a request"))
    }

    /// The weights currently loaded, if any.
    pub fn loaded(&self) -> Option<WeightsSpec> {
        self.loaded.lock().map(|spec| spec.clone()).unwrap_or(None)
    }

    /// Embeds each input with the weights `spec` names, on the session's
    /// thread: prefill-only, one vector per input, in order. The inputs are
    /// processed one at a time - no generation slot is taken, and the KV (and
    /// with it the prefix cache) is cleared around the extraction, so live
    /// requests are drained first.
    pub async fn embed(
        &self,
        spec: WeightsSpec,
        inputs: Vec<EmbedItem>,
    ) -> Result<EmbeddingOutcome, OpenAiError> {
        let (reply, answer) = oneshot::channel();
        self.jobs
            .try_send(Envelope::Embed {
                spec,
                inputs,
                reply,
            })
            .map_err(|error| match error {
                TrySendError::Full(_) => OpenAiError::busy(
                    "queue_full",
                    "this server is already holding as many requests as it queues; retry \
                     shortly",
                    1,
                ),
                TrySendError::Disconnected(_) => {
                    OpenAiError::internal("the serving thread is no longer running")
                }
            })?;
        answer.await.map_err(|_| {
            OpenAiError::internal("the serving thread stopped before answering the request")
        })?
    }

    /// Answers the questions of a `/v1/systemone` body with the decision model
    /// `spec` names, on the session's thread: the body is validated against
    /// the model's readout there, and the answers come back in the order of
    /// its questions. A model that is not a decision model is refused with a
    /// 501.
    pub async fn decide(&self, spec: WeightsSpec, body: Json) -> Result<Decision, OpenAiError> {
        let (reply, answer) = oneshot::channel();
        self.jobs
            .try_send(Envelope::Decide {
                spec,
                body: Box::new(body),
                reply,
            })
            .map_err(|error| match error {
                TrySendError::Full(_) => OpenAiError::busy(
                    "queue_full",
                    "this server is already holding as many requests as it queues; retry \
                     shortly",
                    1,
                ),
                TrySendError::Disconnected(_) => {
                    OpenAiError::internal("the serving thread is no longer running")
                }
            })?;
        answer.await.map_err(|_| {
            OpenAiError::internal("the serving thread stopped before answering the request")
        })?
    }

    /// A point-in-time report of the serving thread, or `None` when no model is
    /// loaded - or when the thread does not answer within a few seconds (busy
    /// loading, or a full inbox).
    pub async fn stats(&self) -> Option<EngineStats> {
        let (reply, answer) = oneshot::channel();
        self.jobs.try_send(Envelope::Stats(reply)).ok()?;
        tokio::time::timeout(Duration::from_secs(5), answer)
            .await
            .ok()?
            .ok()
            .flatten()
    }

    /// Asks the thread to give the device back as soon as possible: in-flight
    /// requests are finished properly, queued ones are refused, then the
    /// scheduler - engine, contexts, weights - is freed on the session thread
    /// and the lease released. What a training run that is waiting for the
    /// device calls; the requests after it are refused by the lease, and the
    /// run gets the device.
    pub fn yield_device(&self) {
        self.yield_requested.store(true, Ordering::SeqCst);
        // Best effort: a full queue means the thread is busy and will look at
        // the flag after its current step anyway.
        let _ = self.jobs.try_send(Envelope::Wake);
    }

    /// After the listener has stopped, release the weights and wait for the
    /// final routing delta to reach the history worker.
    pub async fn shutdown(&self) {
        let jobs = self.jobs.clone();
        let (reply, answer) = oneshot::channel();
        // Map the error away: `SendError<Envelope>` carries the shutdown reply
        // and is far larger than the `()` a failed send reports.
        let _ = tokio::task::spawn_blocking(move || {
            jobs.send(Envelope::Shutdown(reply)).map_err(|_| ())
        })
        .await;
        let _ = answer.await;
    }

    async fn submit(
        &self,
        spec: WeightsSpec,
        prompt: Option<GenerationRequest>,
    ) -> Result<Option<ServingJob>, OpenAiError> {
        let (reply, answer) = oneshot::channel();
        self.jobs
            .try_send(Envelope::Job(Job {
                spec,
                prompt: prompt.map(Box::new),
                reply,
            }))
            .map_err(|error| match error {
                TrySendError::Full(_) => OpenAiError::busy(
                    "queue_full",
                    "this server is already holding as many chat requests as it queues; retry \
                     shortly",
                    1,
                ),
                TrySendError::Disconnected(_) => {
                    OpenAiError::internal("the serving thread is no longer running")
                }
            })?;
        answer.await.map_err(|_| {
            OpenAiError::internal("the serving thread stopped before answering the request")
        })?
    }
}
