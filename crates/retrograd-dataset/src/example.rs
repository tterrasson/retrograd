//! The chat-record schema: one parsed conversation, the tool-call wire shape,
//! and the rules a record must follow to be a conversation.

use serde::{Deserialize, Serialize};

use retrograd_core::Error;

use crate::chat_template::{self, TemplateTool};
use crate::tool_conversation;

/// One conversation of a chat-JSONL file.
///
/// A record with no tools is the plain `(role, content)` schema it has always
/// been, prepared by prefix differences through the chat template. A record
/// with tools - a catalog, `tool_calls` on an assistant turn, or `tool`
/// observations - is a *tool* record (see [`ChatExample::is_tool_record`]) and
/// is rendered through the same framing path as an agentic rollout, so a
/// warm-start teaches exactly the stream the rollout samples and parses.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatExample {
    /// The catalog offered to the model, in the OpenAI function shape.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<TemplateTool>,
    pub messages: Vec<ChatMessage>,
    /// Criteria this record is to be judged on, read only by the rollout prompt
    /// reader when `[grpo.judge]` is set - the one place a judge can learn what
    /// an expert would have answered without that answer becoming a training
    /// target. Silently unused by SFT, which has no judge to hand it to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rubric: Option<String>,
    /// Free-form provenance - where a record came from, its reward, its
    /// scenario. Kept for auditing and deduplication; never read by training.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: String,
    /// Empty only on an assistant turn that carries calls, or on a tool
    /// observation whose output was empty.
    #[serde(default)]
    pub content: String,
    /// Assistant only: the calls this turn makes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCall>,
    /// Tool only: the call this observation answers. Absent, it answers the
    /// next call still waiting, in order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool only, for OpenAI compatibility: the name of the tool that answered,
    /// which must be the one the call named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Tool only: the call failed. Rendered with the same `ERROR: ` marker a
    /// rollout writes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
    /// Assistant only: `content` is the turn exactly as generated, call markup
    /// included, and is tokenized as is instead of being written by the
    /// template from `content` and `tool_calls`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub raw: bool,
    /// Assistant only, and not on a `raw` turn, whose content already holds
    /// it: the turn's reasoning, without tags. Handed to the template as
    /// `reasoning_content`, which writes it in its own reasoning block - or
    /// drops it, if that is what the template does with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            is_error: false,
            raw: false,
            reasoning_content: None,
        }
    }
}

/// One call on an assistant turn: `{id?, type?: "function", function: {name,
/// arguments}}`, the OpenAI shape.
///
/// `arguments` is read as an object or as a string holding one - the OpenAI
/// API sends the second - and kept as the object either way.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "ToolCallWire", into = "ToolCallWire")]
pub struct ChatToolCall {
    /// `None` is the positional `call_{index}` every tool-call reader falls
    /// back to.
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

impl ChatToolCall {
    /// The id this call is answered under: its own, or its position in the turn.
    pub fn resolved_id(&self, index: usize) -> String {
        self.id
            .clone()
            .unwrap_or_else(|| chat_template::positional_id(index))
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ToolCallWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type", default = "function_kind")]
    kind: String,
    function: FunctionCallWire,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FunctionCallWire {
    name: String,
    #[serde(default = "no_arguments")]
    arguments: serde_json::Value,
}

fn function_kind() -> String {
    "function".into()
}

fn no_arguments() -> serde_json::Value {
    serde_json::Value::Object(Default::default())
}

impl TryFrom<ToolCallWire> for ChatToolCall {
    type Error = String;

    fn try_from(wire: ToolCallWire) -> std::result::Result<Self, String> {
        if wire.kind != "function" {
            return Err(format!(
                "unsupported tool call type '{}', expected 'function'",
                wire.kind
            ));
        }
        // A string that does not hold JSON is kept as the string, so the
        // validation reports it as arguments that are not an object - a value
        // problem on its line, not a line that failed to parse.
        let arguments = match wire.function.arguments {
            serde_json::Value::String(text) => {
                serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text))
            }
            arguments => arguments,
        };
        Ok(Self {
            id: wire.id,
            name: wire.function.name,
            arguments,
        })
    }
}

impl From<ChatToolCall> for ToolCallWire {
    fn from(call: ChatToolCall) -> Self {
        Self {
            id: call.id,
            kind: function_kind(),
            function: FunctionCallWire {
                name: call.name,
                arguments: call.arguments,
            },
        }
    }
}

/// One parsed line of a chat-JSONL file, with its 1-based source line kept
/// alongside for error reporting.
#[derive(Clone, Debug)]
pub struct ChatRecord {
    pub line: usize,
    pub example: ChatExample,
}

/// Why a record that parsed is still not a conversation.
///
/// The three cases were a formatted `String`, which every caller then had to
/// re-read as text: `semantic_error` to build a `RecordError`, the SFT
/// preparation to build a facade error. Naming them keeps the sentence in one
/// place and gives a caller something to match on.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ChatExampleError {
    #[error("messages must not be empty")]
    NoMessages,
    /// The vocabulary is closed: `system`, `user`, `assistant`, and `tool` for
    /// the observation that answers an assistant's call.
    #[error("unknown role '{role}'")]
    UnknownRole { role: String },
    #[error("message content must not be empty")]
    EmptyContent,
    #[error(
        "a 'tool' message must follow an assistant turn with tool_calls, or another tool message"
    )]
    ToolWithoutCall,
    #[error("tool call '{id}' is never answered by a 'tool' message")]
    UnansweredCall { id: String },
    #[error("tool message answers '{id}', which is not a call still waiting for its result")]
    UnknownCallId { id: String },
    #[error("tool message for call '{id}' is named '{name}', but the call is to '{call}'")]
    ToolNameMismatch {
        id: String,
        name: String,
        call: String,
    },
    #[error("tool call names '{name}', which the record's tools do not declare")]
    UndeclaredTool { name: String },
    #[error("an assistant turn has tool_calls but the record declares no tools")]
    CallsWithoutTools,
    #[error("a tool name must not be empty")]
    EmptyToolName,
    #[error("tool '{name}' is declared twice")]
    DuplicateToolName { name: String },
    #[error("the arguments of tool call '{name}' must be a JSON object, or a string holding one")]
    ArgumentsNotAnObject { name: String },
    #[error("'{field}' is not allowed on a '{role}' message")]
    ToolFieldOnWrongRole { field: &'static str, role: String },
    /// A raw turn is tokenized as written: its reasoning is in its content
    /// already, and a second copy would be rendered nowhere.
    #[error("a raw assistant turn carries its reasoning in its content; drop 'reasoning_content'")]
    ReasoningOnRawTurn,
}

/// Said as the facade says it, at the one place a record is validated without a
/// file to name: a caller that hands a `ChatExample` in directly passed it, so
/// it is an argument. Reading a *file* goes through [`crate::RecordError`], which has
/// the line and answers as [`Error::Dataset`].
impl From<ChatExampleError> for Error {
    fn from(error: ChatExampleError) -> Self {
        Error::invalid(error.to_string())
    }
}

impl ChatExample {
    pub fn validate(&self) -> std::result::Result<(), ChatExampleError> {
        if self.messages.is_empty() {
            return Err(ChatExampleError::NoMessages);
        }
        for message in &self.messages {
            if !matches!(
                message.role.as_str(),
                "system" | "user" | "assistant" | "tool"
            ) {
                return Err(ChatExampleError::UnknownRole {
                    role: message.role.clone(),
                });
            }
            misplaced_tool_field(message)?;
            if message.raw && message.reasoning_content.is_some() {
                return Err(ChatExampleError::ReasoningOnRawTurn);
            }
            let may_be_empty = match message.role.as_str() {
                "assistant" => !message.tool_calls.is_empty(),
                "tool" => true,
                _ => false,
            };
            if message.content.is_empty() && !may_be_empty {
                return Err(ChatExampleError::EmptyContent);
            }
        }
        tool_conversation::validate_tools(self)
    }

    /// Whether this record goes through the tool path: it declares tools, makes
    /// or answers a call, or carries a turn to be tokenized verbatim or a
    /// reasoning block - which only the framing path can honour, since the
    /// plain path hands every turn to the template as role and content alone.
    pub fn is_tool_record(&self) -> bool {
        !self.tools.is_empty()
            || self.messages.iter().any(|message| {
                message.role == "tool"
                    || !message.tool_calls.is_empty()
                    || message.raw
                    || message.reasoning_content.is_some()
            })
    }

    pub fn as_pairs(&self) -> Vec<(&str, &str)> {
        self.messages
            .iter()
            .map(|message| (message.role.as_str(), message.content.as_str()))
            .collect()
    }
}

/// A tool-only field on a message of another role. Checked field by field so the
/// sentence names the one that is out of place.
fn misplaced_tool_field(message: &ChatMessage) -> std::result::Result<(), ChatExampleError> {
    let assistant = message.role == "assistant";
    let tool = message.role == "tool";
    let misplaced = [
        ("tool_calls", !message.tool_calls.is_empty() && !assistant),
        ("raw", message.raw && !assistant),
        (
            "reasoning_content",
            message.reasoning_content.is_some() && !assistant,
        ),
        ("tool_call_id", message.tool_call_id.is_some() && !tool),
        ("name", message.name.is_some() && !tool),
        ("is_error", message.is_error && !tool),
    ];
    match misplaced.into_iter().find(|(_, misplaced)| *misplaced) {
        Some((field, _)) => Err(ChatExampleError::ToolFieldOnWrongRole {
            field,
            role: message.role.clone(),
        }),
        None => Ok(()),
    }
}
