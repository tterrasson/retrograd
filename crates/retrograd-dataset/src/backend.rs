//! The backend contract: what a model must provide to turn a file into rows.

use retrograd_core::{Error, Result};

/// What this crate needs from a model to turn text into training rows: its
/// tokenizer, its end-of-sequence token, and its chat template. Implemented by
/// the runtime; kept as a trait so dataset preparation can be tested without a
/// loaded model.
///
/// The methods past `format_chat` serve tool records only, which are rendered
/// the way an agentic rollout renders them. Their defaults refuse, so a backend
/// that cannot render tools says so instead of rendering them wrong.
pub trait DatasetBackend {
    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>>;
    fn eos_token(&self) -> Result<i32>;
    /// Renders `messages` through the model's chat template. `add_assistant`
    /// appends the assistant turn's opening tag with no content, for tokenizing
    /// a prompt that is about to be completed rather than a finished exchange.
    fn format_chat(&self, messages: &[(&str, &str)], add_assistant: bool) -> Result<String>;

    /// Tokenizes text that continues a stream: no BOS, and an empty fragment is
    /// no tokens.
    fn tokenize_fragment(&self, text: &str) -> Result<Vec<i32>> {
        let _ = text;
        Err(no_tools())
    }

    /// Whether generation stops on `token`.
    fn is_eog_token(&self, token: i32) -> Result<bool> {
        let _ = token;
        Err(no_tools())
    }

    /// Renders messages given as a JSON array, with the catalog handed to the
    /// template when `tools_json` is set.
    fn format_chat_messages(
        &self,
        messages_json: &str,
        tools_json: Option<&str>,
        add_assistant: bool,
    ) -> Result<String> {
        let _ = (messages_json, tools_json, add_assistant);
        Err(no_tools())
    }

    /// Whether the chat template renders a tool catalog itself.
    fn chat_template_supports_tools(&self) -> Result<bool> {
        Ok(false)
    }

    /// The serialized parser the chat template yields for this catalog; `None`
    /// means the calls are read back in the prompt-described convention.
    fn tool_call_parser(&self, tools_json: &str) -> Result<Option<String>> {
        let _ = tools_json;
        Ok(None)
    }

    /// Runs a parser from [`DatasetBackend::tool_call_parser`] over one
    /// assistant turn, returning the JSON document
    /// [`crate::chat_template::decode_parsed_assistant`] reads.
    fn parse_assistant(&self, parser: &str, text: &str) -> Result<String> {
        let _ = (parser, text);
        Err(no_tools())
    }
}

/// The caller handed a backend that cannot render a tool record to a path that
/// needs one.
fn no_tools() -> Error {
    Error::invalid("this backend cannot render tool conversations")
}
