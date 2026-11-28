//! Tool records: the rules a conversation with calls has to follow, and the
//! token stream it is trained as.
//!
//! A tool record is not rendered by prefix differences like a plain one. It is
//! rendered the way an agentic rollout renders its conversation - the template
//! writes only the framing around the assistant turns, each assistant turn is
//! tokenized on its own, and the turn's end-of-generation token is where the
//! policy stops - so the stream a warm-start trains on is the stream a rollout
//! samples and parses.
//!
//! One limit is inherent and not a defect: sampling may choose a non-canonical
//! split of the same text (`"]]" + "])"` where the tokenizer writes `"]" +
//! "]])"`), which no text can reproduce. The framing and the mask match a
//! rollout exactly; an assistant span matches it up to that canonicalization.
//!
//! One responsibility per file: `validate` checks the call/answer structure of
//! a record without a model and resolves every observation to its call,
//! `stream` is the token stream a record is trained as, `render` turns a
//! validated record into that stream the way an agentic rollout would.

mod render;
mod stream;
#[cfg(test)]
pub(crate) mod tests;
mod validate;

pub use render::ToolConversationRenderer;
pub use stream::{ToolRenderError, ToolStream};
pub(crate) use validate::validate_tools;
