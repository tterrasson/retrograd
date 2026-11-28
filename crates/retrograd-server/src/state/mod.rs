//! Server configuration, budgets, the operator-declared catalogue, and the
//! shared state every handler sees.
//!
//! One responsibility per file: `config` holds the operator's configuration
//! file and its defaults, `baseline` the machine measurement taken at startup,
//! `probe` the trait that answers questions about a model (and its real
//! engine-backed implementation), `app` the shared [`AppState`] itself,
//! `paths` the `path_roots` policy applied to client-supplied paths, `backends`
//! the compiled-backend listing, and `tests` the embedded test module.

mod app;
mod backends;
mod baseline;
mod config;
mod paths;
mod probe;
#[cfg(test)]
mod tests;

pub use app::AppState;
pub use baseline::measure_baseline;
pub use config::{ServerConfig, ServingConfig};
pub use paths::Managed;
pub use probe::{EngineProbe, ModelProbe};

pub(crate) use backends::compiled_backends;

/// Budgets, margins and the memory baseline now live in `retrograd-plan`, so the
/// cost model and the CLI can resolve a budget without an HTTP server. Re-exported
/// here because the server's configuration file is written in these types.
pub use retrograd_plan::budget::{BudgetRequest, MarginPolicy, MemoryBaseline};
