//! The shared contract types, one file per domain: `device` (execution device
//! and KV dtypes), `engine` (engine geometry, model info, memory report),
//! `experts` (MoE placement, banks, cache), `train` (train configuration, LoRA,
//! metrics, reward), `checkpoint` (activation-checkpoint precision, progress,
//! checkpoint metadata and resume), `sampling` (sampling parameters and
//! generations), `dataset`, and `rir` (probe ops, kernel dispatch, counters).

mod checkpoint;
mod dataset;
mod device;
mod engine;
mod experts;
mod rir;
mod sampling;
#[cfg(test)]
mod tests;
mod train;

pub use checkpoint::*;
pub use dataset::*;
pub use device::*;
pub use engine::*;
pub use experts::*;
pub use rir::*;
pub use sampling::*;
pub use train::*;
