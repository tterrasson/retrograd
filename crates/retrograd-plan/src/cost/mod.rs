//! The memory cost model.
//!
//! A pure function of the model geometry, the training configuration and the
//! workload. No device, no model file, no allocation - which is what lets the
//! bulk of the resolver's coverage live in the fast lane, and what lets the CLI
//! and the profiler ask the same question without a server.
//!
//! **It is deliberately conservative.** At equal uncertainty it overestimates: a
//! run that starts smaller than necessary is a disappointment, an OOM at update
//! 300 costs hours. Where a constant below is a judgement call rather
//! than a formula, that is said in place, and the calibration pass (step 6)
//! replaces it with what this machine actually did.
//!
//! **Every byte figure in this module is computed with `product` and `total`**,
//! and that is what makes the paragraph above true at the edges as well as in the
//! middle. See their documentation for why plain `*` was the one arithmetic in
//! this module that could round the wrong way.
//!
//! One responsibility per file, by cost post: `kv` owns the cache posts
//! (optimizer and generation KV, recurrent state), `compute` the transient
//! optimizer graph (activations, attention scores, logits, dequantization
//! scratch), `generation` the dedicated generation context and the host rollout
//! buffer, `trainable` the trainable set (LoRA sizing, the resolved base set,
//! the master-copy rule), `resident` the models held beside the run for its
//! whole lifetime (teacher, anchor, snapshot judge), `geometry` the model-width
//! derivations, `inference` the serving-side estimate, `workload` and `posts`
//! the estimate's inputs and its shape, and `estimate` the pass that fills one
//! in. The saturating helpers live here.

mod compute;
mod estimate;
mod generation;
mod geometry;
mod inference;
mod kv;
mod posts;
mod resident;
mod trainable;
#[cfg(test)]
mod tests;
mod workload;

pub use estimate::*;
pub use generation::*;
pub use geometry::*;
pub use inference::*;
pub use kv::*;
pub use posts::*;
pub use resident::*;
pub use trainable::*;
pub use workload::*;

/// The product of a byte formula's factors, saturating at `u64::MAX`.
///
/// Every term here is a count of bytes built from three to five geometry
/// numbers, each of which reaches this file as a `u32` from a config file or a
/// model header. Nothing bounds their product: `n_ctx`, `n_ubatch` and `n_head`
/// near their own maxima overflow a `u64` between them, and a release build
/// wraps silently.
///
/// The direction is what makes that a defect rather than a large number. A
/// wrapped product is *small*, so the budget accepts a run it should have
/// refused - precisely the OOM at update 300 the module header says this file
/// exists to prevent, arrived at by the model that was supposed to prevent it.
/// Saturating keeps an impossible configuration impossible, which the caller
/// already knows how to refuse.
///
/// Written as a function over an array rather than a chain of `saturating_mul`
/// so that a five-factor formula still reads as a formula.
pub(crate) fn product<const N: usize>(factors: [u64; N]) -> u64 {
    factors.iter().fold(1u64, |acc, f| acc.saturating_mul(*f))
}

/// The sum of byte figures, saturating at `u64::MAX` - the companion of
/// [`product`], and saturating for the same reason: a total that wrapped would
/// be smaller than one of its own terms.
pub(crate) fn total<const N: usize>(terms: [u64; N]) -> u64 {
    terms.iter().fold(0u64, |acc, t| acc.saturating_add(*t))
}
