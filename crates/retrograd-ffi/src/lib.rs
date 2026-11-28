//! Raw bindings to the C++ runtime (`runtime/include/retro_lora_train.h`).
//!
//! Every `#[repr(C)]` struct here mirrors the published header, which
//! `c_struct_layouts_match_the_published_header` checks field by field.
//! `build.rs` compiles the vendored llama.cpp fork and the runtime for the
//! backends selected by Cargo features (`metal`, `vulkan`, `cuda`, `platform-gpu`).
//! The safe API over these calls is `retrograd-engine`.

mod backend;
mod chat;
mod engine;
mod error;
mod gguf;
mod grammar;
mod optimizer;
mod probe;
mod quant;
mod read;
mod rir;
mod runtime;
mod trainer;
mod types;

pub use backend::*;
pub use chat::*;
pub use engine::*;
pub use error::*;
pub use gguf::*;
pub use grammar::*;
pub use optimizer::*;
pub use probe::*;
pub use quant::*;
pub use read::*;
pub use rir::*;
pub use runtime::*;
pub use trainer::*;
pub use types::*;

#[cfg(test)]
mod contract_tests;

// Exercise build-time platform rules in the normal fast lane.
#[cfg(test)]
#[expect(dead_code)]
#[path = "../build/backend_selection.rs"]
mod backend_selection;
