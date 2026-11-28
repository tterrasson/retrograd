//! The scheduler: one step at a time - admit, compose, execute, emit, remove.
//!
//! The plan of every step comes from here (the policy); its execution belongs
//! to the [`DecodeBackend`] - a single decode per step. Composition respects
//! the `n_batch` token budget: every live decoding sequence contributes one
//! token, and the remaining budget is filled with prefill chunks, so a long
//! prompt never freezes the other sequences' decode steps.
//!
//! Two admission modes ([`AdmissionMode`]): `Lockstep` admits a wave only
//! when nothing is running, in the canonical order (prompt length, prompt
//! tokens, then sampling parameters) and with identical prompts merged into
//! one prefill + `seq_cp` group - composing its steps the way the batched
//! continuous generator does. `Continuous` refills a freed slot at the next
//! step. In both modes a request whose reservation can never fit the pool is
//! refused with an error instead of waiting forever; admissible requests are
//! never starved: admission preserves FIFO order before ordering a wave.
//!
//! One responsibility per file: `lifecycle` owns startup, adapters, pins,
//! retentions and stats; `queue` the admission queue, the pump loop and the
//! actor's inbox; `reservation` the KV pool accounting, prefix-cache hits and
//! admission; `sampling` step composition, token emission and failure
//! handling. The shared types (`Scheduler`, the queue/group/member records,
//! the control `Envelope`) live here.

mod lifecycle;
mod queue;
mod reservation;
mod sampling;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::time::{Duration, Instant};

use retrograd_core::{RolloutAdmission, SamplingParamsV2};
use retrograd_engine::{
    AdapterId, AdapterRowsInfo, EngineMemory, RowAdapter, StepOutRow, StepOutput, StepRow,
};

use crate::backend::DecodeBackend;
use crate::detok::Detokenizer;
use crate::error::InferError;
use crate::kv::{KvCacheKey, KvStats, Namespace, PinId, PrefixTree};
use crate::request::{
    Event, EventStream, FinishReason, Request, Retention, TokenEvent, TopLogprob,
};

/// Consecutive pumps without progress after which a synchronous driver gives
/// up: every admissible request is admitted, refused or retired within a few
/// iterations, so a long run of empty ones is a stuck queue, not a slow one.
pub(crate) const MAX_STALLED_PUMPS: usize = 1024;

/// Counts consecutive pumps that made no progress (see [`Scheduler::pump`]).
#[derive(Default)]
pub(crate) struct StallGuard(usize);

impl StallGuard {
    pub(crate) fn observe(&mut self, progressed: bool) -> Result<(), InferError> {
        if progressed {
            self.0 = 0;
            return Ok(());
        }
        self.0 += 1;
        if self.0 > MAX_STALLED_PUMPS {
            return Err(InferError::Failed(
                "the scheduler made no progress with requests still queued".into(),
            ));
        }
        Ok(())
    }
}

/// How queued requests are admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionMode {
    /// A wave is admitted only when no sequence is live, in canonical order,
    /// identical prompts merged into one prefill + `seq_cp` group. Composing
    /// steps in this mode reproduces the batched continuous generator.
    Lockstep,
    /// A slot freed at step N is refilled at step N+1 from the queue (FIFO).
    Continuous,
}

impl From<RolloutAdmission> for AdmissionMode {
    fn from(admission: RolloutAdmission) -> Self {
        match admission {
            RolloutAdmission::Lockstep => Self::Lockstep,
            RolloutAdmission::Continuous => Self::Continuous,
        }
    }
}

/// The scheduler's knobs.
#[derive(Clone, Debug)]
pub struct SchedulerOptions {
    pub mode: AdmissionMode,
    /// The token budget of one step (the backend's `n_batch`).
    pub n_batch: usize,
    /// How many requests may wait for admission; further `submit`s are
    /// refused with [`InferError::QueueFull`].
    pub queue_capacity: usize,
    /// The bounded event buffer of one request's stream.
    pub event_capacity: usize,
    /// How long a send to a full event stream may block before the request
    /// is cancelled (bounded backpressure, then cancellation).
    pub slow_client_timeout: Duration,
    /// Keep a radix tree of finished sequences' KV (dormant slots) and reuse
    /// the longest shared prefix at admission via `seq_cp`. Outputs stay bit
    /// identical; only the compute path changes.
    pub prefix_cache: bool,
    /// Sequences shorter than this are not inserted into the prefix tree.
    pub min_prefix_len: usize,
    /// Host byte budget for swapped-out prefix snapshots (seq_save to host).
    pub max_snapshot_bytes: u64,
    /// Nodes at least this long are swapped (snapshot kept) rather than
    /// dropped when evicted under pressure; shorter ones are recomputed on
    /// the next hit.
    pub swap_min_tokens: usize,
    /// How many finished sequences requests may retain at once
    /// ([`Request::retention`]). Never more than a quarter of the slots: a
    /// retained node keeps its slot dormant, and admission must keep room.
    pub max_retained: usize,
    /// How long a retention lasts before it is released.
    pub retain_ttl: Duration,
}

impl Default for SchedulerOptions {
    fn default() -> Self {
        Self {
            mode: AdmissionMode::Lockstep,
            n_batch: 512,
            queue_capacity: 64,
            event_capacity: 64,
            slow_client_timeout: Duration::from_secs(5),
            prefix_cache: true,
            min_prefix_len: 8,
            max_snapshot_bytes: 256 << 20,
            swap_min_tokens: 256,
            max_retained: 8,
            retain_ttl: Duration::from_secs(300),
        }
    }
}

/// A request waiting for admission.
pub(crate) struct Queued {
    pub request: Request,
    pub events: SyncSender<Event>,
    pub cancelled: Arc<AtomicBool>,
    pub permit: Option<QueuePermit>,
}

/// One shared queue slot, held while an envelope waits in either queue.
/// Dropping a rejected, cancelled or admitted envelope returns the slot.
pub(crate) struct QueuePermit(pub Arc<AtomicUsize>);

impl Drop for QueuePermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, AtomicOrdering::SeqCst);
    }
}

pub(crate) enum GroupPhase {
    /// The leader is prefilling `[0, prefix_end)` in chunks.
    Prefill { pos: usize },
    /// The prefix is copied; each member still needs its terminal prompt
    /// token sampled (one row per member).
    Terminal { next: usize },
    /// Every member decodes one token per step.
    Decode,
}

pub(crate) struct LiveMember {
    slot: i32,
    request_id: i32,
    /// The completion index within the member's own request (0..n), used in
    /// events - not the member's position in a merged group.
    index: usize,
    sampling: SamplingParamsV2,
    /// Whether token events also carry the sampled token's own logprob.
    want_logprob: bool,
    /// `min(max_new_tokens, n_ctx_seq - prompt.len())`: the stop budget.
    limit: usize,
    /// This member's share of the group's cell reservation (prompt minus the
    /// cache-shared prefix, plus the budget).
    reserved_share: u64,
    generated: usize,
    next_token: i32,
    /// The tokens this member generated, in order - the tail of the prefix
    /// path inserted into the tree when the member finishes.
    history: Vec<i32>,
    live: bool,
    n_top_logprobs: u32,
    /// Render special tokens as text (from the request).
    unparse_special: bool,
    detok: Detokenizer,
    events: Option<SyncSender<Event>>,
    cancelled: Arc<AtomicBool>,
    /// The request's retention, carried by its first completion only.
    retention: Option<Retention>,
}

/// A retained sequence: its pin and when it was taken.
pub(crate) struct Retained {
    pin: PinId,
    since: Instant,
}

pub(crate) struct LiveGroup {
    prompt: Vec<i32>,
    /// The adapter every member decodes under, resolved at admission.
    adapter: RowAdapter,
    /// `prompt.len() - 1` for a shared group (the terminal token is decoded
    /// per member after the copies), `prompt.len()` for a single member.
    prefix_end: usize,
    /// The member holding the shared prefix while it is being prefilled.
    leader: usize,
    /// Cells reserved for the whole group (prompt + budgets, minus the
    /// cache-shared prefix).
    reserved: u64,
    /// Prompt tokens copied from the prefix tree instead of prefilled.
    cache_hit: usize,
    members: Vec<LiveMember>,
    phase: GroupPhase,
}

/// Which live row a composed step row belongs to.
pub(crate) enum RowKind {
    Decode {
        group: usize,
        member: usize,
    },
    Prefill {
        group: usize,
        end: usize,
        sampled_member: Option<usize>,
    },
    Terminal {
        group: usize,
        member: usize,
    },
}

/// Sends one event to a request's bounded stream: `try_send` in a loop
/// until the deadline, so a full stream costs at most `timeout` of bounded
/// backpressure before the caller cancels the request. (`SyncSender::
/// send_timeout` is still unstable in std, hence the poll.)
fn send_bounded(
    events: &SyncSender<Event>,
    mut event: Event,
    timeout: Duration,
) -> Result<(), Event> {
    let started = Instant::now();
    loop {
        match events.try_send(event) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Disconnected(event)) => return Err(event),
            Err(TrySendError::Full(returned)) => {
                if started.elapsed() >= timeout {
                    return Err(returned);
                }
                event = returned;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// The step-wise scheduler over a decode backend. Owns the queue, the live
/// groups and the reused step buffers; the actor drives it from its thread.
pub struct Scheduler<B: DecodeBackend> {
    backend: B,
    options: SchedulerOptions,
    queue: VecDeque<Queued>,
    live: Vec<LiveGroup>,
    n_slots: usize,
    next_request_id: i32,
    out: StepOutput,
    /// Staging for the one-token rows (decode and terminal), so composing a
    /// step allocates nothing in steady state.
    scratch: Vec<i32>,
    decode_cursor: usize,
    prefill_turn: bool,
    /// The prefix tree (dormant slots + snapshots), valid under `kv_key`.
    kv: PrefixTree,
    kv_key: Option<KvCacheKey>,
    kv_stats: KvStats,
    /// Requests' retentions by key, valid under `kv_key` like the tree.
    retained: HashMap<String, Retained>,
    /// The adapter currently active on the backend. A composed step never
    /// mixes it with another serialized adapter: admission only lets requests
    /// for this adapter (or per-row ones, when it is `None`) join the live
    /// set, and switches it when nothing is live.
    active_adapter: Option<String>,
    /// Adapters the backend serves per row, by name.
    row_adapters: HashMap<String, AdapterId>,
    /// Per-row adapters unloaded or replaced while live requests still
    /// decode under them: freed, with their prefixes, once none does.
    retiring: Vec<AdapterId>,
    /// Unloaded names must not fall back to an older named backend adapter.
    unloaded_adapters: HashSet<String>,
}

/// The prefix-tree namespace of an adapter: per-row adapters never share a
/// prefix with anything else.
fn namespace(adapter: RowAdapter) -> Namespace {
    match adapter {
        // Positive by construction.
        RowAdapter::Loaded(id) => id.get() as Namespace,
        RowAdapter::Context => 0,
        // The base rows of a context with an active adapter; the scheduler
        // routes base requests through `Context` with no adapter active.
        RowAdapter::Base => Namespace::MAX,
    }
}

/// A point-in-time report of the scheduler and its backend, for a stats
/// endpoint: prefix-cache counters, pool occupancy, queue/live lengths and
/// the active adapter.
#[derive(Clone, Debug)]
pub struct SchedulerStats {
    pub kv: KvStats,
    pub memory: EngineMemory,
    pub queued: usize,
    pub live: usize,
    pub adapter: Option<String>,
    /// The adapters served per row, by name, sorted.
    pub row_adapters: Vec<String>,
    /// What the per-row adapters cost on the backend.
    pub adapter_rows: AdapterRowsInfo,
}

/// What crosses the actor's inbox.
pub(crate) enum Envelope {
    Submit(Queued),
    /// Wakes a thread blocked on an empty queue (shutdown).
    Wake,
    /// Scheduler + backend stats query.
    Stats(mpsc::Sender<SchedulerStats>),
    /// Pin the node at exactly `prefix`.
    Pin {
        prefix: Vec<i32>,
        reply: mpsc::Sender<Result<PinId, InferError>>,
    },
    /// Release one pin.
    Unpin {
        id: PinId,
        reply: mpsc::Sender<bool>,
    },
    /// Register an adapter on the backend (without applying it).
    LoadAdapter {
        name: String,
        path: PathBuf,
        reply: mpsc::Sender<Result<(), InferError>>,
    },
    /// Unload a per-row adapter once its live requests end.
    UnloadAdapter {
        name: String,
        reply: mpsc::Sender<Result<(), InferError>>,
    },
}
