//! The serving session: one thread, one model, many requests at once.
//!
//! The session drives a [`Scheduler`](retrograd_infer::Scheduler) over a
//! [`ServeBackend`](crate::backend::ServeBackend) - the inference `Engine` in
//! production - on a thread of its own, so the weights never leave it. Several
//! chat requests are batched in one decode (`Continuous` admission by default;
//! `Lockstep` on request), and each request's answer is read back from its
//! bounded event stream.
//!
//! Several LoRA checkpoints of the one base model can be resident: a request
//! names its adapter, and the adapter is registered once (loading it again for
//! another request of the same file is free). A backend that selects adapters
//! per row serves every checkpoint and the base model in the same decode,
//! with a prefix cache partitioned per adapter; a checkpoint the per-row path
//! refuses (or a backend without it) is activated per request instead -
//! serialized, so a decode batch never mixes it with anything, and every
//! switch invalidates the KV. Changing the base model is the only full
//! reload.
//!
//! The device is borrowed, not owned. The session holds a [`DeviceLease`] for
//! as long as a model is loaded, gives it back after [`SessionOptions::idle`]
//! without a request, and gives it back at once when a training run asks for
//! it ([`Session::yield_device`]): in-flight requests are finished properly,
//! the scheduler (and with it the engine's contexts and weights) is dropped on
//! the session thread, and only then is the lease released - clearing the KV
//! alone would not return the device memory to a run.
//!
//! A decision model (one whose GGUF declares `<arch>.decision.type`) is loaded
//! by the same session and answers `/v1/systemone` on the same thread. It is
//! an encoder that generates nothing: its scheduler is never initialized nor
//! pumped, and the generation and embedding paths refuse it with a 501.
//!
//! One responsibility per file: `types` holds the public contracts (the
//! weights a request names, the device lease, the submitted job and the stats
//! report), `envelope` the messages of the session thread's inbox, `core` the
//! loaded backend with its adapter registry, `handle` the [`Session`] every
//! request goes through, `collect` the draining of one request's event stream,
//! `worker` the session thread itself, and `tests` the unit tests on the fake
//! loader.

mod collect;
mod core;
mod envelope;
mod handle;
#[cfg(test)]
mod tests;
mod types;
mod worker;

pub use handle::Session;
pub use types::{
    DecisionOptions, DeviceLease, EmbedItem, EmbeddingOutcome, EngineStats, Lease, ServingJob,
    SessionOptions, Unshared, WeightsSpec,
};
