//! The buffered event sequence of one finished answer, in the protocol's
//! order, ending with the single terminal event.

use crate::render::Completion;
use crate::responses::events::ResponseEvent as Ev;
use crate::responses::template::Template;
use crate::responses::wire::{
    EventLogprob, OutputContent, OutputItem, ReasoningTextPart, Status, Usage,
};

/// The buffered event sequence of one completed answer, in the protocol's
/// order, ending with the single terminal event.
pub(crate) fn buffered_events(
    template: &Template,
    completion: &Completion,
    status: Status,
    output: Vec<OutputItem>,
    usage: Usage,
) -> Vec<Ev> {
    let mut events = Vec::new();
    let mut push = |event: Ev| events.push(event);
    push(Ev::Created {
        sequence_number: 0,
        response: template.response(Status::InProgress, Vec::new(), usage.clone()),
    });
    push(Ev::InProgress {
        sequence_number: 0,
        response: template.response(Status::InProgress, Vec::new(), usage.clone()),
    });
    // Items in order: reasoning, message, calls - one added/done pair each,
    // with the deltas between for the text-bearing ones.
    let mut output_index = 0_u32;
    let reasoning_text = completion.reasoning.clone();
    if !reasoning_text.is_empty() {
        let id = output
            .iter()
            .find_map(|item| match item {
                OutputItem::Reasoning { id, .. } => Some(id.clone()),
                _ => None,
            })
            .expect("output contains the reasoning item");
        push(Ev::OutputItemAdded {
            sequence_number: 0,
            output_index,
            item: OutputItem::Reasoning {
                id: id.clone(),
                summary: Vec::new(),
                content: vec![ReasoningTextPart {
                    kind: "reasoning_text",
                    text: String::new(),
                }],
                status: Some("completed"),
            },
        });
        if !reasoning_text.is_empty() {
            push(Ev::ReasoningTextDelta {
                sequence_number: 0,
                item_id: id.clone(),
                output_index,
                content_index: 0,
                delta: reasoning_text.clone(),
            });
            push(Ev::ReasoningTextDone {
                sequence_number: 0,
                item_id: id.clone(),
                output_index,
                content_index: 0,
                text: reasoning_text.clone(),
            });
        }
        push(Ev::OutputItemDone {
            sequence_number: 0,
            output_index,
            item: OutputItem::Reasoning {
                id,
                summary: Vec::new(),
                content: vec![ReasoningTextPart {
                    kind: "reasoning_text",
                    text: reasoning_text,
                }],
                status: Some("completed"),
            },
        });
        output_index += 1;
    }
    if let Some(message) = output
        .iter()
        .find(|item| matches!(item, OutputItem::Message { .. }))
    {
        let OutputItem::Message { id, content, .. } = message else {
            unreachable!()
        };
        let (text, logprobs) = match content.first() {
            Some(OutputContent::OutputText { text, logprobs, .. }) => {
                (text.clone(), logprobs.clone().unwrap_or_default())
            }
            None => (String::new(), Vec::new()),
        };
        push(Ev::OutputItemAdded {
            sequence_number: 0,
            output_index,
            item: message.clone(),
        });
        push(Ev::ContentPartAdded {
            sequence_number: 0,
            item_id: id.clone(),
            output_index,
            content_index: 0,
            part: OutputContent::OutputText {
                text: String::new(),
                annotations: Vec::new(),
                logprobs: None,
            },
        });
        if !text.is_empty() {
            push(Ev::OutputTextDelta {
                sequence_number: 0,
                item_id: id.clone(),
                output_index,
                content_index: 0,
                delta: text.clone(),
                logprobs: logprobs
                    .iter()
                    .map(|entry| EventLogprob {
                        token: entry.token.clone(),
                        logprob: entry.logprob,
                        top_logprobs: entry
                            .top_logprobs
                            .iter()
                            .map(|top| crate::responses::wire::EventTopLogprob {
                                token: top.token.clone(),
                                logprob: top.logprob,
                            })
                            .collect(),
                    })
                    .collect(),
            });
            push(Ev::OutputTextDone {
                sequence_number: 0,
                item_id: id.clone(),
                output_index,
                content_index: 0,
                text: text.clone(),
                logprobs: Vec::new(),
            });
        }
        push(Ev::ContentPartDone {
            sequence_number: 0,
            item_id: id.clone(),
            output_index,
            content_index: 0,
            part: OutputContent::OutputText {
                text,
                annotations: Vec::new(),
                logprobs: None,
            },
        });
        push(Ev::OutputItemDone {
            sequence_number: 0,
            output_index,
            item: message.clone(),
        });
        output_index += 1;
    }
    for item in output
        .iter()
        .filter(|item| matches!(item, OutputItem::FunctionCall { .. }))
    {
        let OutputItem::FunctionCall { id, arguments, .. } = item else {
            unreachable!()
        };
        push(Ev::OutputItemAdded {
            sequence_number: 0,
            output_index,
            item: item.clone(),
        });
        if !arguments.is_empty() {
            push(Ev::FunctionCallArgumentsDelta {
                sequence_number: 0,
                item_id: id.clone(),
                output_index,
                delta: arguments.clone(),
            });
            push(Ev::FunctionCallArgumentsDone {
                sequence_number: 0,
                item_id: id.clone(),
                output_index,
                arguments: arguments.clone(),
            });
        }
        push(Ev::OutputItemDone {
            sequence_number: 0,
            output_index,
            item: item.clone(),
        });
        output_index += 1;
    }
    let terminal = match status {
        Status::Completed => Ev::Completed {
            sequence_number: 0,
            response: template.response(status, output, usage),
        },
        Status::Incomplete => Ev::Incomplete {
            sequence_number: 0,
            response: template.response(status, output, usage),
        },
        _ => Ev::Failed {
            sequence_number: 0,
            response: template.response(Status::Failed, Vec::new(), usage),
        },
    };
    push(terminal);
    events
}
