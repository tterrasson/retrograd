//! The resolved **trainable set**: what one run actually trains, resolved once
//! from a tensor inventory and read afterwards by selection, optimizer
//! allocation, checkpointing, reporting and the planner.
//!
//! Changing which parameters carry a gradient is a filter change; agreeing on
//! *which tensors those are* is a contract. Resolution happens here, in the
//! bottom crate, on an inventory read from GGUF metadata alone - no weights
//! allocated, no context created - so a frontend can answer "what would this
//! configuration train, and what would it cost" before anything is loaded.
//!
//! What this module does **not** do: mark anything. A resolved set is a
//! proposal about tensor identity; the runtime still has to confirm that every
//! entry it names came back carrying a gradient.
//!
//! One file per domain: `names` (the canonical tensor names and the
//! block-index helper), `inventory` (what a GGUF declares: dtypes, tensor
//! descriptors, the inventory itself), `policy` (what a document asks for:
//! policy, layer range, selector, run configuration), `set` (the resolved
//! answer and its readers) and `resolve` (the pass that turns an inventory
//! and a policy into a set).

mod inventory;
mod names;
mod policy;
mod resolve;
mod set;
#[cfg(test)]
mod tests;

pub use inventory::*;
pub use names::*;
pub use policy::*;
pub use resolve::*;
pub use set::*;
