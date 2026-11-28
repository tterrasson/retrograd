//! The `response` object's fixed part and its `output` items: the
//! [`Template`] carries the id, the timestamps and the echoes of the
//! effective options, and builds the full [`Response`] once the answer is
//! known.

use crate::render::Completion;
use crate::responses::convert;
use crate::responses::wire::{
    IncompleteDetails, InputTokensDetails, OutputContent, OutputItem, OutputTokensDetails,
    ReasoningTextPart, Response, ResponseError, Status, SummaryPart, TextEcho, Usage,
};

/// The fields of the `response` object that do not depend on the answer: the
/// id, the timestamps, the echoes of the effective options.
pub(crate) struct Template {
    pub(crate) id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) fingerprint: String,
    pub(crate) prepared: convert::Prepared,
}

impl Template {
    pub(crate) fn response(
        &self,
        status: Status,
        output: Vec<OutputItem>,
        usage: Usage,
    ) -> Response {
        let text = output.iter().find_map(|item| match item {
            OutputItem::Message { content, .. } => content.first().map(|part| match part {
                OutputContent::OutputText { text, .. } => text.clone(),
            }),
            _ => None,
        });
        Response {
            id: self.id.clone(),
            object: "response",
            created_at: self.created,
            completed_at: (status == Status::Completed
                || status == Status::Incomplete
                || status == Status::Failed)
                .then_some(self.created),
            status,
            model: self.model.clone(),
            output,
            output_text: text,
            usage,
            error: match status {
                Status::Failed => Some(ResponseError {
                    code: "server_error".into(),
                    message: "the generation failed".into(),
                    r#type: Some("server_error".into()),
                    param: None,
                }),
                _ => None,
            },
            incomplete_details: (status == Status::Incomplete).then_some(IncompleteDetails {
                reason: "max_output_tokens",
            }),
            instructions: self.prepared.instructions.clone(),
            tools: self.prepared.tools.clone(),
            tool_choice: self.prepared.tool_choice.clone(),
            parallel_tool_calls: self.prepared.parallel_tool_calls,
            metadata: self.prepared.metadata.clone(),
            temperature: self.prepared.temperature,
            top_p: self.prepared.top_p,
            top_logprobs: self.prepared.top_logprobs,
            max_output_tokens: self.prepared.max_output_tokens,
            text: TextEcho {
                format: self.prepared.text_format.clone(),
            },
            reasoning: self.prepared.reasoning.clone(),
            store: self.prepared.store,
            background: false,
            previous_response_id: self.prepared.previous_response_id.clone(),
            truncation: "disabled",
            service_tier: "default",
            access_programs: Vec::new(),
        }
    }

    pub(crate) fn usage(
        &self,
        prompt_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        cached_tokens: usize,
    ) -> Usage {
        let input_tokens = prompt_tokens as u64;
        let output_tokens = completion_tokens as u64;
        Usage {
            input_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: cached_tokens as u64,
                cache_write_tokens: 0,
            },
            output_tokens,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: reasoning_tokens as u64,
            },
            total_tokens: input_tokens + output_tokens,
        }
    }
}

/// Builds the `output` items of one answer: a `reasoning` item when the
/// parser split a reasoning block out (its raw text is exposed as
/// `reasoning_text` content - a local capability, never an OpenAI summary,
/// which stays empty), the `message` item, and one `function_call` item per
/// call.
pub(crate) fn output_items(completion: &Completion) -> Vec<OutputItem> {
    let mut output = Vec::new();
    if !completion.reasoning.is_empty() {
        output.push(OutputItem::Reasoning {
            id: format!("rs_{}", uuid::Uuid::new_v4().simple()),
            summary: Vec::<SummaryPart>::new(),
            content: vec![ReasoningTextPart {
                kind: "reasoning_text",
                text: completion.reasoning.clone(),
            }],
            status: Some("completed"),
        });
    }
    let show_message = completion.content.is_some() || completion.tool_calls.is_empty();
    if show_message {
        output.push(OutputItem::Message {
            id: format!("msg_{}", uuid::Uuid::new_v4().simple()),
            role: "assistant",
            status: "completed",
            content: vec![OutputContent::OutputText {
                text: completion.content.clone().unwrap_or_default(),
                annotations: Vec::new(),
                logprobs: completion
                    .logprobs
                    .as_ref()
                    .map(|logprobs| logprobs.content.clone()),
            }],
        });
    }
    for call in &completion.tool_calls {
        output.push(OutputItem::FunctionCall {
            id: format!("fc_{}", uuid::Uuid::new_v4().simple()),
            call_id: call.id.clone(),
            name: call.function.name.clone(),
            arguments: call.function.arguments.clone(),
            status: "completed",
        });
    }
    output
}

pub(crate) fn status_of(completion: &Completion) -> Status {
    match completion.finish_reason {
        crate::chat::wire::FinishReason::Length => Status::Incomplete,
        _ => Status::Completed,
    }
}

pub(crate) fn reasoning_item(id: &str, text: String) -> OutputItem {
    OutputItem::Reasoning {
        id: id.to_owned(),
        summary: Vec::new(),
        content: vec![ReasoningTextPart {
            kind: "reasoning_text",
            text,
        }],
        status: Some("completed"),
    }
}

pub(crate) fn message_item(
    id: &str,
    text: String,
    logprobs: Vec<crate::chat::wire::TokenLogprobs>,
) -> OutputItem {
    OutputItem::Message {
        id: id.to_owned(),
        role: "assistant",
        status: "completed",
        content: vec![OutputContent::OutputText {
            text,
            annotations: Vec::new(),
            logprobs: (!logprobs.is_empty()).then_some(logprobs),
        }],
    }
}

pub(crate) fn call_item(id: &str, name: String, call_id: String, arguments: String) -> OutputItem {
    OutputItem::FunctionCall {
        id: id.to_owned(),
        call_id,
        name,
        arguments,
        status: "completed",
    }
}
