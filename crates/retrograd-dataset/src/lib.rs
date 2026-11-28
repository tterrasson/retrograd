//! Dataset parsing and SFT example preparation.
//!
//! The runtime consumes fixed-size rows. Keeping parsing and masking here
//! makes the dataset contract independent from the llama.cpp ABI and leaves a
//! clear seam for future RL algorithms.

mod backend;
mod example;
mod format;
mod jsonl;
mod prepare;
#[cfg(test)]
mod tests;

pub mod chat_template;
pub mod preference;
mod tool_conversation;
pub mod topk;
pub mod turn_check;

pub use backend::DatasetBackend;
pub use example::{ChatExample, ChatExampleError, ChatMessage, ChatRecord, ChatToolCall};
pub use format::DataFormat;
pub use jsonl::{
    MAX_COLLECTED_RECORD_ERRORS, RecordError, RecordErrorKind, Validation, read_chat_jsonl,
    validate_chat_jsonl,
};
pub use preference::{
    PreferenceExample, PreferenceExampleError, PreferencePreparer, PreferenceRecord, PreparedPair,
    PreparedSequence, Side, preference_measured_lengths, prepare_pair, prepare_preference_jsonl,
    read_preference_jsonl, validate_preference_jsonl,
};
pub use prepare::{IGNORE_LABEL, PreparedDataset, measured_lengths, prepare};
pub use tool_conversation::{ToolConversationRenderer, ToolRenderError, ToolStream};

// Helpers the sibling modules of this crate share: `preference` reuses the
// JSONL line machinery and the label spans.
pub(crate) use jsonl::{dataset_error, implausible_alternation, read_text, validate_lines};
pub(crate) use prepare::assistant_label_spans;
// Driven directly by the tests of this crate and of `tool_conversation`.
#[cfg(test)]
pub(crate) use prepare::{prepare_chat_jsonl, prepare_conversation, prepare_text};
