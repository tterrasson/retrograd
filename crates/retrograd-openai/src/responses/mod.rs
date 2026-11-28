//! The Responses API surface: `POST /v1/responses` with its store
//! (`store: true` is the API default, on the endpoint's [`ResponseStore`]),
//! `previous_response_id` continuations, and the read routes
//! `GET/DELETE /v1/responses/{id}` and `GET /v1/responses/{id}/input_items`.
//!
//! The wire documents are [`wire`], the translation to the common
//! [`GenerationRequest`](crate::request::GenerationRequest) is [`convert`],
//! and the streamed answer is the typed event sequence of [`events`]. The
//! surface branches on the same backend as chat: the [`Session`](crate::session::Session)
//! for weights on disk (streamed live), a live run's own thread for a run
//! that is training (buffered).
//!
//! One responsibility per file: `routes` owns the HTTP handlers, `template`
//! the `response` object built from the answer, `persist` what a stored
//! answer records and the continuation checks, and `stream`, `buffered`,
//! `builder` the SSE event sequences (live, buffered, and the live stream's
//! state).

pub mod convert;
pub mod events;
pub mod store;
pub mod wire;

mod buffered;
mod builder;
mod persist;
mod routes;
mod stream;
mod template;
#[cfg(test)]
mod tests;

pub use convert::{Prepared, prepare};
pub use events::{ResponseEvent, Sequencer};
pub use routes::router;
pub use store::{
    FileStore, MemoryStore, ResponseId, ResponseStore, StoreOptions, StoreOwner, StoredResponse,
};
pub use wire::{Input, ReasoningParam, Response, ResponsesRequest, Status, Usage};
