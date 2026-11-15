//! Routing counts between decode steps: taken from the backend, merged into
//! the persistent history and fed to the pins of the expert device cache.
//! Everything here runs on the session thread, between two steps.

use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use retrograd_infer::experts::pins::ExpertPinner;
use retrograd_infer::experts::{Bank, ExpertHistory};

use crate::backend::ServeBackend;

/// A busy session still writes its history this often.
const FLUSH_EVERY: Duration = Duration::from_secs(15);

/// The routing state of one loaded model. Inert (the default) when the
/// serving spec enables no routing telemetry.
#[derive(Default)]
pub struct ExpertRoutes {
    banks: Vec<Bank>,
    history: Option<ExpertHistory>,
    pins: Option<ExpertPinner>,
    /// Counts taken from the backend and not yet handed to the history.
    pending: Option<Vec<Vec<u32>>>,
    /// The backend may hold counts not taken yet.
    dirty: bool,
    last_flush: Option<Instant>,
}

impl ExpertRoutes {
    /// `banks` in the order of the backend's route counts.
    pub fn new(
        banks: Vec<Bank>,
        history: Option<ExpertHistory>,
        pins: Option<ExpertPinner>,
    ) -> Self {
        Self {
            banks,
            history,
            pins,
            ..Self::default()
        }
    }

    fn is_live(&self) -> bool {
        self.history.is_some() || self.pins.is_some()
    }

    /// The backend ran work whose routing it may have counted.
    pub fn touched(&mut self) {
        self.dirty |= self.is_live();
    }

    /// Takes the backend's counts into the history delta and the pin window.
    fn collect(&mut self, backend: &mut dyn ServeBackend) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let counts = match backend.take_expert_routes() {
            Ok(counts) if counts.len() == self.banks.len() => counts,
            Ok(_) => return,
            Err(error) => {
                tracing::warn!(%error, "could not read expert routing counts; stopping expert history and pins");
                self.history = None;
                self.pins = None;
                return;
            }
        };
        if let Some(pins) = &mut self.pins {
            pins.observe(&self.banks, &counts);
        }
        if self.history.is_some() {
            match &mut self.pending {
                Some(pending) => {
                    for (row, added) in pending.iter_mut().zip(&counts) {
                        for (count, add) in row.iter_mut().zip(added) {
                            *count = count.saturating_add(*add);
                        }
                    }
                }
                None => self.pending = Some(counts),
            }
        }
    }

    /// After a step that decoded `rows` rows: seed the pins once the history
    /// is readable, repin when due, and flush when idle or periodically.
    pub fn after_step(&mut self, backend: &mut dyn ServeBackend, rows: u64, idle: bool) {
        if let Some(pins) = &mut self.pins {
            if let Some(seed) = self.history.as_ref().and_then(ExpertHistory::take_seed) {
                let changes = pins.seed(&self.banks, &seed);
                apply(pins, backend, &changes);
            }
            if pins.advance(rows) {
                self.collect(backend);
                // `collect` may have stopped the pins on a read failure.
                if let Some(pins) = &mut self.pins {
                    let changes = pins.repin();
                    apply(pins, backend, &changes);
                }
            }
        }
        let due = self
            .last_flush
            .is_none_or(|last| last.elapsed() >= FLUSH_EVERY);
        if self.history.is_some() && (self.dirty || self.pending.is_some()) && (idle || due) {
            self.flush(backend);
        }
    }

    /// Hands every count taken so far to the history worker.
    pub fn flush(&mut self, backend: &mut dyn ServeBackend) {
        self.collect(backend);
        self.last_flush = Some(Instant::now());
        let (Some(history), Some(delta)) = (&self.history, self.pending.take()) else {
            return;
        };
        if let Err(error) = history.submit(delta) {
            tracing::warn!(%error, "could not submit expert history; keeping in-memory telemetry");
            self.history = None;
        }
    }

    /// Flushes, then closes the history; the handle joins its last write.
    pub fn close(mut self, backend: &mut dyn ServeBackend) -> Option<JoinHandle<()>> {
        self.flush(backend);
        self.history.take().map(ExpertHistory::close)
    }
}

/// Applies pin changes, telling the policy which pins the cache refused. A
/// failure leaves the cache's own recency policy in charge: pins only change
/// speed, so serving goes on.
fn apply(
    pins: &mut ExpertPinner,
    backend: &mut dyn ServeBackend,
    changes: &[retrograd_infer::experts::pins::PinChange],
) {
    if changes.is_empty() {
        return;
    }
    match backend.apply_expert_pins(changes) {
        Ok(rejected) => {
            for (layer, experts) in rejected {
                pins.rejected(layer, &experts);
            }
        }
        Err(error) => tracing::warn!(%error, "could not update expert pins"),
    }
}
