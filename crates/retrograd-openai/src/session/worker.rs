//! The session thread: the inbox loop that loads and unloads the model, serves
//! the queued requests, and gives the device back on idle, on a yield, or on
//! shutdown.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use retrograd_decision::Json;
use retrograd_decision::request::SystemOneRequest;
use retrograd_engine::Decision;
use retrograd_infer::{AdmissionMode, Request, Scheduler};

use crate::backend::Loader;
use crate::error::OpenAiError;
use crate::render::{self, ParserCache};
use crate::request::GenerationRequest;

use super::core::Core;
use super::envelope::{Envelope, Job};
use super::types::{
    DeviceLease, EmbedItem, EmbeddingOutcome, EngineStats, ServingJob, WeightsSpec,
};

pub(crate) struct Worker {
    pub(crate) loader: Arc<dyn Loader>,
    pub(crate) lease: Arc<dyn DeviceLease>,
    pub(crate) idle: Option<Duration>,
    pub(crate) queue: usize,
    pub(crate) admission: AdmissionMode,
    pub(crate) yield_requested: Arc<AtomicBool>,
    pub(crate) published: Arc<Mutex<Option<WeightsSpec>>>,
    pub(crate) expert_drains: std::cell::RefCell<Vec<std::thread::JoinHandle<()>>>,
}

impl Worker {
    pub(crate) fn run(self, inbox: mpsc::Receiver<Envelope>) {
        let mut core: Option<Core> = None;
        loop {
            // While requests are live, do not block on the inbox: pump one step
            // and look again, so new requests join the running batch.
            let live = core.as_ref().is_some_and(|core| !core.scheduler.is_idle());
            let envelope = match (live, &core, self.idle) {
                (true, _, _) => match inbox.try_recv() {
                    Ok(envelope) => Some(envelope),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => return,
                },
                (false, Some(_), Some(idle)) => match inbox.recv_timeout(idle) {
                    Ok(envelope) => Some(envelope),
                    Err(RecvTimeoutError::Timeout) => {
                        tracing::info!(
                            "no chat request within the idle bound; releasing the device"
                        );
                        self.unload(&mut core, false);
                        None
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                (false, _, _) => match inbox.recv() {
                    Ok(envelope) => Some(envelope),
                    Err(_) => return,
                },
            };
            if let Some(envelope) = envelope {
                match envelope {
                    Envelope::Job(job) => {
                        // The request was abandoned - a client disconnect, or its
                        // timeout - while it waited: nobody reads the answer, so
                        // neither a load nor a sample is spent on it.
                        let Job {
                            spec,
                            prompt,
                            reply,
                        } = job;
                        if !reply.is_closed() {
                            let outcome = self.serve(&mut core, &spec, prompt.map(|boxed| *boxed));
                            let _ = reply.send(outcome);
                        }
                    }
                    Envelope::Embed {
                        spec,
                        inputs,
                        reply,
                    } => {
                        // The request was abandoned while it waited: no embed is
                        // spent on it.
                        if !reply.is_closed() {
                            let outcome = self.embed(&mut core, &spec, inputs);
                            let _ = reply.send(outcome);
                        }
                    }
                    Envelope::Decide { spec, body, reply } => {
                        // The request was abandoned while it waited: no pass is
                        // spent on it.
                        if !reply.is_closed() {
                            let outcome = self.decide(&mut core, &spec, &body);
                            let _ = reply.send(outcome);
                        }
                    }
                    Envelope::Stats(reply) => {
                        let _ = reply.send(self.stats(&core));
                    }
                    Envelope::Wake => {}
                    Envelope::Shutdown(reply) => {
                        self.unload(&mut core, true);
                        for worker in self.expert_drains.take() {
                            if worker.join().is_err() {
                                tracing::warn!("expert history worker panicked");
                            }
                        }
                        let _ = reply.send(());
                        return;
                    }
                }
            }
            if self.yield_requested.swap(false, Ordering::SeqCst) && core.is_some() {
                tracing::info!("a training run is waiting for the device; releasing it");
                self.unload(&mut core, true);
                continue;
            }
            if let Some(core) = &mut core {
                if core.scheduler.is_idle() {
                    // Work outside the steps (embeddings) may have routed.
                    core.experts
                        .after_step(&mut **core.scheduler.backend_mut(), 0, true);
                } else {
                    core.pump();
                }
            }
        }
    }

    /// Drops the loaded model. `graceful` finishes the in-flight requests and
    /// refuses the queued ones first; either way the scheduler - and with it
    /// the backend's contexts and weights - is freed on this thread before the
    /// lease is released, so the device memory is actually back.
    fn unload(&self, core: &mut Option<Core>, graceful: bool) {
        let Some(mut core) = core.take() else {
            return;
        };
        if graceful {
            core.scheduler.fail_queued();
            let _ = core.drain_live();
        }
        let experts = std::mem::take(&mut core.experts);
        let drain = experts.close(&mut **core.scheduler.backend_mut());
        drop(core);
        if let Some(drain) = drain {
            let mut drains = self.expert_drains.borrow_mut();
            drains.retain(|worker| !worker.is_finished());
            drains.push(drain);
        }
        self.publish(None);
    }

    fn stats(&self, core: &Option<Core>) -> Option<EngineStats> {
        let core = core.as_ref()?;
        let stats = core.scheduler.stats();
        Some(EngineStats {
            spec: core.spec.clone(),
            adapters: core.adapters.iter().cloned().collect(),
            kv: stats.kv,
            memory: stats.memory,
            queued: stats.queued,
            live: stats.live,
            adapter: stats.adapter,
            row_adapters: stats.row_adapters,
            adapter_rows: stats.adapter_rows,
        })
    }

    fn serve(
        &self,
        core: &mut Option<Core>,
        spec: &WeightsSpec,
        request: Option<GenerationRequest>,
    ) -> Result<Option<ServingJob>, OpenAiError> {
        let core = self.ensure(core, spec)?;
        let adapter = match &spec.adapter {
            Some(path) => Some(core.register(path)?),
            None => None,
        };
        let Some(request) = request else {
            return Ok(None);
        };
        core.refuse_decision_model()?;
        let rendered =
            render::render_prompt(core.scheduler.backend(), &request, &mut core.parsers)?;
        let prompt_tokens = rendered.tokens.len();
        // The engine owns one budget plan. Drain the previous budget group
        // before replacing it, and restore the default for requests omitting it.
        let budget = request.reasoning_budget.unwrap_or(-1);
        if budget != core.reasoning_budget {
            core.drain_live()?;
            if let Err(error) = core.scheduler.backend_mut().set_reasoning_budget(budget) {
                // A refused budget may already have replaced the engine plan.
                core.scheduler
                    .backend_mut()
                    .set_reasoning_budget(core.reasoning_budget)?;
                return Err(error.into());
            }
            core.reasoning_budget = budget;
        }
        // `n` completions of one prompt is the `generate_batch` shape: one
        // prefill, then one copy of the prompt per further choice. The
        // per-choice entries (derived seeds, the grammar the rendering
        // attached) come from the rendering.
        let request = Request {
            prompt: rendered.tokens,
            sampling: rendered.sampling,
            stop: request.stop,
            n_top_logprobs: request.logprobs.unwrap_or(0),
            logprobs: request.logprobs.is_some(),
            adapter,
            unparse_special: rendered.unparse_special,
            retention: request.retention,
        };
        let stream = core.scheduler.submit(request)?;
        Ok(Some(ServingJob {
            stream,
            prompt_tokens,
            reader: rendered.reader,
        }))
    }

    /// Prefill-only embedding extraction on the loaded backend. Live requests
    /// are drained first (the embedding graph differs from the decode graph,
    /// so the KV it leaves is not a generation's), the requested adapter is
    /// applied for the extraction and released after, and the inputs are
    /// embedded one at a time so no batch of decodes is queued behind them.
    fn embed(
        &self,
        core: &mut Option<Core>,
        spec: &WeightsSpec,
        inputs: Vec<EmbedItem>,
    ) -> Result<EmbeddingOutcome, OpenAiError> {
        if inputs.is_empty() {
            return Err(OpenAiError::invalid_param("input", "`input` is required"));
        }
        let core = self.ensure(core, spec)?;
        core.refuse_decision_model()?;
        let adapter = match &spec.adapter {
            Some(path) => Some(core.register_named(path)?),
            None => None,
        };
        core.drain_live()?;
        let previous_adapter = core.scheduler.backend().active_adapter()?;
        core.scheduler
            .backend_mut()
            .activate_adapter(adapter.as_deref())?;
        let result = (|| {
            if !core.scheduler.backend().supports_embeddings()? {
                return Err(OpenAiError::unsupported(
                    "embeddings",
                    "the model declares no pooling (a causal chat model): embeddings are not \
                     served for it",
                ));
            }
            let mut embeddings = Vec::with_capacity(inputs.len());
            let mut prompt_tokens = Vec::with_capacity(inputs.len());
            for item in inputs {
                let tokens = match item {
                    EmbedItem::Text(text) => core.scheduler.backend().tokenize(&text)?,
                    EmbedItem::Tokens(tokens) => tokens,
                };
                if tokens.is_empty() {
                    return Err(OpenAiError::invalid_param(
                        "input",
                        "an embedding input must tokenize to at least one token",
                    ));
                }
                let context = crate::render::PromptModel::context_size(core.scheduler.backend())?;
                if tokens.len() > context {
                    return Err(OpenAiError::context_length_exceeded(
                        tokens.len(),
                        0,
                        context,
                    ));
                }
                core.experts.touched();
                let embedding = core.scheduler.backend_mut().embed(&tokens)?;
                prompt_tokens.push(tokens.len());
                embeddings.push(embedding);
            }
            Ok(EmbeddingOutcome {
                embeddings,
                prompt_tokens,
            })
        })();
        // Restore the scheduler's adapter even after a failed extraction.
        let restored = core
            .scheduler
            .backend_mut()
            .activate_adapter(previous_adapter.as_deref());
        match result {
            Err(error) => Err(error),
            Ok(outcome) => {
                restored?;
                Ok(outcome)
            }
        }
    }

    /// One decision on the loaded decision model. The body is validated
    /// against its readout, the requested adapter is applied for the passes
    /// and the previous one restored after, failure or not.
    fn decide(
        &self,
        core: &mut Option<Core>,
        spec: &WeightsSpec,
        body: &Json,
    ) -> Result<Decision, OpenAiError> {
        let core = self.ensure(core, spec)?;
        let Some(info) = core.decision.clone() else {
            return Err(retrograd_decision::DecisionError::NotDecisionModel.into());
        };
        let request = SystemOneRequest::parse(body, &info.readout)?;
        let (adapter, info) = match &spec.adapter {
            Some(path) => {
                let (name, info) = core.register_decision(path, &info)?;
                (Some(name), info)
            }
            None => (None, info),
        };
        let backend = core.scheduler.backend_mut();
        let previous = backend.active_adapter()?;
        if previous != adapter {
            backend.activate_adapter(adapter.as_deref())?;
        }
        let result = backend.decide(&info, &request);
        let restored = match previous != adapter {
            true => backend.activate_adapter(previous.as_deref()),
            false => Ok(()),
        };
        let decision = result?;
        restored?;
        Ok(decision)
    }

    fn ensure<'a>(
        &self,
        core: &'a mut Option<Core>,
        spec: &WeightsSpec,
    ) -> Result<&'a mut Core, OpenAiError> {
        if let Some(current) = core.as_mut().filter(|current| current.spec.same_base(spec)) {
            if current.spec != *spec {
                // An adapter switch on the same base: what is published follows.
                current.spec = spec.clone();
                self.publish(Some(spec));
            }
            return Ok(core.as_mut().expect("checked just above"));
        }
        // The previous model goes first, with its lease: two sets of weights on
        // one device is exactly what the lease exists to prevent.
        self.unload(core, false);
        let lease = self.lease.acquire()?;
        let started = Instant::now();
        let serving = self.loader.load(spec, self.queue, self.admission)?;
        let mut scheduler = Scheduler::new(serving.backend, serving.scheduler);
        // A decision model has no sequence memory for the scheduler to clear,
        // and nothing it would ever schedule.
        if serving.decision.is_none() {
            scheduler.initialize()?;
        }
        tracing::info!(
            model = %spec.model.display(),
            adapter = ?spec.adapter,
            elapsed_ms = started.elapsed().as_millis(),
            "loaded weights for serving"
        );
        self.publish(Some(spec));
        Ok(core.insert(Core {
            spec: spec.clone(),
            scheduler,
            parsers: ParserCache::default(),
            reasoning_budget: -1,
            adapters: HashSet::new(),
            named_adapters: HashSet::new(),
            decision: serving.decision,
            decision_adapters: HashMap::new(),
            _lease: lease,
            experts: serving.experts,
        }))
    }

    fn publish(&self, spec: Option<&WeightsSpec>) {
        if let Ok(mut published) = self.published.lock() {
            *published = spec.cloned();
        }
    }
}
