//! The loaded backend with everything beside it: the scheduler, the adapter
//! registry, the decision head, and the lease whose drop - after the scheduler
//! - is what gives the device back.

use std::collections::{HashMap, HashSet};

use retrograd_engine::DecisionInfo;
use retrograd_infer::Scheduler;

use crate::backend::{ServeBackend, adapter_name};
use crate::error::OpenAiError;
use crate::render::ParserCache;

use super::types::{Lease, WeightsSpec};

/// The loaded backend with everything beside it.
pub(crate) struct Core {
    pub(crate) spec: WeightsSpec,
    pub(crate) scheduler: Scheduler<Box<dyn ServeBackend>>,
    pub(crate) parsers: ParserCache,
    pub(crate) reasoning_budget: i32,
    /// Adapter names registered on the backend.
    pub(crate) adapters: HashSet<String>,
    /// Adapter names also registered as the backend's named adapters, which
    /// the embedding path activates (a per-row adapter only applies to step
    /// rows).
    pub(crate) named_adapters: HashSet<String>,
    /// The decision head of a decision model, with the spec's options
    /// applied; `None` for a model that generates.
    pub(crate) decision: Option<DecisionInfo>,
    /// The decision head as each registered adapter serves it: the base's,
    /// with the temperatures the adapter carries in place of the model's.
    pub(crate) decision_adapters: HashMap<String, DecisionInfo>,
    /// Held, never read: dropping it is what gives the device back - after the
    /// scheduler above, so the weights are freed first.
    pub(crate) _lease: Lease,
    pub(crate) experts: crate::experts::ExpertRoutes,
}

impl Drop for Core {
    fn drop(&mut self) {
        self.experts.flush(&mut **self.scheduler.backend_mut());
    }
}

impl Core {
    pub(crate) fn drain_live(&mut self) -> Result<(), retrograd_infer::InferError> {
        if !self.scheduler.is_idle() {
            self.experts.touched();
        }
        self.scheduler.run_until_idle()
    }

    /// One scheduler step, then the routing work due between steps.
    pub(crate) fn pump(&mut self) {
        // Every live request decodes at most one row per step, its prefill
        // aside: the count that paces the repins.
        let rows = u64::try_from(self.scheduler.live_len()).unwrap_or(u64::MAX);
        // A failed step has already failed every live request.
        let _ = self.scheduler.pump();
        self.experts.touched();
        let idle = self.scheduler.is_idle();
        self.experts
            .after_step(&mut **self.scheduler.backend_mut(), rows, idle);
    }

    /// Registers the adapter at `path` once per file - another request for the
    /// same checkpoint loads nothing - and returns its name.
    pub(crate) fn register(&mut self, path: &std::path::Path) -> Result<String, OpenAiError> {
        let name = adapter_name(path);
        if !self.adapters.contains(&name) {
            self.scheduler.load_adapter(&name, path)?;
            self.adapters.insert(name.clone());
            if !self.scheduler.stats().row_adapters.contains(&name) {
                self.named_adapters.insert(name.clone());
            }
        }
        Ok(name)
    }

    /// Registers the adapter at `path` as a named adapter the backend can
    /// activate for a whole call (the embedding path), once per file.
    pub(crate) fn register_named(&mut self, path: &std::path::Path) -> Result<String, OpenAiError> {
        let name = self.register(path)?;
        if !self.named_adapters.contains(&name) {
            self.scheduler.backend_mut().load_adapter(&name, path)?;
            self.named_adapters.insert(name.clone());
        }
        Ok(name)
    }

    /// Registers the adapter at `path` on a decision model: as a named adapter
    /// only, applied around each decision. A decision model has no step rows,
    /// so the scheduler's per-row path is never tried.
    ///
    /// Returns the name and the head the adapter is served with: its own
    /// temperatures, fitted on the adapted weights, when it carries them.
    pub(crate) fn register_decision(
        &mut self,
        path: &std::path::Path,
        base: &DecisionInfo,
    ) -> Result<(String, DecisionInfo), OpenAiError> {
        let name = adapter_name(path);
        if !self.named_adapters.contains(&name) {
            self.scheduler.backend_mut().load_adapter(&name, path)?;
            self.adapters.insert(name.clone());
            self.named_adapters.insert(name.clone());
        }
        if !self.decision_adapters.contains_key(&name) {
            let metadata = self.scheduler.backend().adapter_decision_metadata(path)?;
            let info = base.clone().with_adapter_temperatures(&metadata)?;
            self.decision_adapters.insert(name.clone(), info);
        }
        Ok((name.clone(), self.decision_adapters[&name].clone()))
    }

    /// Refuses a generation or an embedding on a decision model, with the
    /// sentence llama-server answers.
    pub(crate) fn refuse_decision_model(&self) -> Result<(), OpenAiError> {
        match self.decision {
            Some(_) => Err(OpenAiError::not_supported(
                "this model is a decision model without text generation; use /v1/systemone",
            )),
            None => Ok(()),
        }
    }
}
