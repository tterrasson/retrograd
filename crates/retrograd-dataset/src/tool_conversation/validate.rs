use std::collections::HashSet;

use crate::chat_template::TemplateCall;
use crate::{ChatExample, ChatExampleError};

/// written.
///
/// A call is answered by the `tool` messages that directly follow its turn,
/// each at most once, by id or - without one - in call order. Every call is
/// answered before the next message that is not a `tool` one, because that is
/// the only order a rollout produces: the environment answers every call of a
/// turn before the policy speaks again.
pub(crate) fn validate_tools(example: &ChatExample) -> std::result::Result<(), ChatExampleError> {
    let mut declared = HashSet::with_capacity(example.tools.len());
    for tool in &example.tools {
        if tool.name.is_empty() {
            return Err(ChatExampleError::EmptyToolName);
        }
        if !declared.insert(tool.name.as_str()) {
            return Err(ChatExampleError::DuplicateToolName {
                name: tool.name.clone(),
            });
        }
    }

    // `(id, name)` of the calls of the last assistant turn still waiting for
    // their result, in call order.
    let mut pending: Vec<(String, &str)> = Vec::new();
    // Whether a `tool` message may come next: right after an assistant turn
    // with calls, or after another observation of that same turn.
    let mut answering = false;
    for message in &example.messages {
        match message.role.as_str() {
            "tool" => {
                if !answering {
                    return Err(ChatExampleError::ToolWithoutCall);
                }
                let position = match &message.tool_call_id {
                    Some(id) => pending
                        .iter()
                        .position(|(pending, _)| pending == id)
                        .ok_or_else(|| ChatExampleError::UnknownCallId { id: id.clone() })?,
                    None if pending.is_empty() => return Err(ChatExampleError::ToolWithoutCall),
                    None => 0,
                };
                let (id, call) = pending.remove(position);
                if let Some(name) = &message.name
                    && name != call
                {
                    return Err(ChatExampleError::ToolNameMismatch {
                        id,
                        name: name.clone(),
                        call: call.to_owned(),
                    });
                }
            }
            role => {
                if let Some((id, _)) = pending.first() {
                    return Err(ChatExampleError::UnansweredCall { id: id.clone() });
                }
                answering = role == "assistant" && !message.tool_calls.is_empty();
                for (index, call) in message.tool_calls.iter().enumerate() {
                    if call.name.is_empty() {
                        return Err(ChatExampleError::EmptyToolName);
                    }
                    if !call.arguments.is_object() {
                        return Err(ChatExampleError::ArgumentsNotAnObject {
                            name: call.name.clone(),
                        });
                    }
                    if example.tools.is_empty() {
                        return Err(ChatExampleError::CallsWithoutTools);
                    }
                    if !declared.contains(call.name.as_str()) {
                        return Err(ChatExampleError::UndeclaredTool {
                            name: call.name.clone(),
                        });
                    }
                    pending.push((call.resolved_id(index), call.name.as_str()));
                }
            }
        }
    }
    match pending.first() {
        Some((id, _)) => Err(ChatExampleError::UnansweredCall { id: id.clone() }),
        None => Ok(()),
    }
}

/// Every assistant turn's calls under the ids they are answered by, and every
/// observation's call id - its own, or the next call still waiting, the same
/// resolution [`validate_tools`] checks.
pub(crate) fn resolve_calls(
    example: &ChatExample,
) -> (Vec<Vec<TemplateCall>>, Vec<Option<String>>) {
    let mut calls = Vec::with_capacity(example.messages.len());
    let mut answers = Vec::with_capacity(example.messages.len());
    let mut pending: Vec<String> = Vec::new();
    for message in &example.messages {
        let turn = message
            .tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| TemplateCall {
                id: call.resolved_id(index),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
            })
            .collect::<Vec<_>>();
        let answer = match message.role.as_str() {
            "tool" => {
                let position = message
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| pending.iter().position(|pending| pending == id))
                    .unwrap_or(0);
                (position < pending.len()).then(|| pending.remove(position))
            }
            _ => {
                pending = turn.iter().map(|call| call.id.clone()).collect();
                None
            }
        };
        calls.push(turn);
        answers.push(answer);
    }
    (calls, answers)
}
