//! Draining one request's event stream into per-choice completions: the
//! client side of the session, run on a blocking thread.

use std::sync::Arc;

use retrograd_agent_core::parser::ToolCallParser;
use retrograd_infer::{Event, EventStream, FinishReason};

use crate::error::OpenAiError;
use crate::render;

/// What reading one request's event stream produced, per choice: the stream
/// carries one completion per `index`, and every one of them must end.
pub(crate) struct Collected {
    pub(crate) text: String,
    /// Token events seen, EOG included when one ended the completion.
    pub(crate) tokens: usize,
    /// Whether the completion stopped on EOG or a stop string.
    pub(crate) stopped: bool,
    /// The per-token logprobs, when the request asked for them. Special
    /// tokens (EOG) carry no piece and are not listed.
    pub(crate) logprobs: Vec<render::SampledLogprob>,
    /// Whether any logprobs were requested at all.
    pub(crate) wants_logprobs: bool,
    /// Tokens attributed to the reasoning block: a token counts when the
    /// partial parse of the text so far grew the reasoning block.
    pub(crate) reasoning_tokens: usize,
    /// The reasoning length the partial parse last reported.
    pub(crate) reasoning_seen: usize,
    /// Prompt tokens copied from the prefix cache, from the end event.
    pub(crate) cached_tokens: usize,
}

/// Drains one request's stream on a blocking thread, gathering every
/// completion (`index`) the request asked for, in index order.
pub(crate) fn collect(
    stream: EventStream,
    reader: Option<Arc<dyn ToolCallParser>>,
) -> Result<Vec<Collected>, OpenAiError> {
    let mut choices: Vec<Option<Collected>> = Vec::new();
    let mut ended: Vec<Option<FinishReason>> = Vec::new();
    for event in stream {
        match event {
            Event::Token(token) => {
                while choices.len() <= token.index {
                    choices.push(Some(Collected {
                        text: String::new(),
                        tokens: 0,
                        stopped: false,
                        logprobs: Vec::new(),
                        wants_logprobs: token.sampled_logprob.is_some(),
                        reasoning_tokens: 0,
                        reasoning_seen: 0,
                        cached_tokens: 0,
                    }));
                    ended.push(None);
                }
                let choice = choices[token.index].as_mut().expect("resized just above");
                choice.tokens += 1;
                choice.text.push_str(&token.text);
                // Attribute this token to the reasoning block when the partial
                // parse of the text so far grew it.
                if let Some(reader) = &reader {
                    let reasoning_len = reader.parse_partial(&choice.text).reasoning.len();
                    if reasoning_len > choice.reasoning_seen {
                        choice.reasoning_tokens += 1;
                        choice.reasoning_seen = reasoning_len;
                    }
                }
                if token.sampled_logprob.is_some() {
                    choice.wants_logprobs = true;
                    // EOG and other special tokens have no piece: they carry
                    // no text, so they are not listed in the logprobs.
                    if !token.piece.is_empty() {
                        choice.logprobs.push(render::SampledLogprob {
                            piece: token.piece.clone(),
                            logprob: token.sampled_logprob.unwrap_or(0.0),
                            top: token
                                .top_logprobs
                                .iter()
                                .map(|top| (top.token, top.logprob, top.piece.clone()))
                                .collect(),
                        });
                    }
                }
            }
            Event::End {
                index,
                reason,
                text,
                cached_tokens,
            } => {
                while ended.len() <= index {
                    ended.push(None);
                    choices.push(None);
                }
                if let Some(choice) = choices[index].as_mut() {
                    choice.text.push_str(&text);
                    choice.cached_tokens = cached_tokens;
                }
                ended[index] = Some(reason);
            }
            Event::Error(error) => return Err(error.into()),
        }
    }
    let mut out = Vec::with_capacity(choices.len());
    for (index, choice) in choices.into_iter().enumerate() {
        let Some(mut choice) = choice else {
            return Err(OpenAiError::internal(
                "the serving thread stopped before the request ended",
            ));
        };
        let reason = ended.get(index).copied().flatten();
        choice.stopped = matches!(reason, Some(FinishReason::Eog | FinishReason::Stop));
        match reason {
            Some(FinishReason::Cancelled) => {
                return Err(OpenAiError::internal(
                    "the request was cancelled while it waited for the device",
                ));
            }
            Some(_) => out.push(choice),
            None => {
                return Err(OpenAiError::internal(
                    "the serving thread stopped before the request ended",
                ));
            }
        }
    }
    if out.is_empty() {
        return Err(OpenAiError::internal(
            "the serving thread stopped before the request ended",
        ));
    }
    Ok(out)
}
