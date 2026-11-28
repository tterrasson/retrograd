//! The live stream's state: the items opened so far (in arrival order), the
//! sequence numbers, and enough of the answer to build the terminal
//! `response`.

use retrograd_infer::FinishReason;

use crate::error::OpenAiError;
use crate::responses::events::{ResponseEvent as Ev, Sequencer};
use crate::responses::persist::StoreCtx;
use crate::responses::template::{Template, call_item, message_item, reasoning_item};
use crate::responses::wire::{EventLogprob, OutputContent, OutputItem, Status, Usage};
use crate::stream::StreamDelta;

/// The live stream's state: the items opened so far (in arrival order), the
/// sequence numbers, and enough of the answer to build the terminal
/// `response`.
pub(crate) struct StreamBuilder {
    pub(crate) template: Template,
    sequencer: Sequencer,
    /// Per output item: its id, its accumulated text (reasoning/message) or
    /// arguments (call), and whether the `added` event went out.
    items: Vec<ItemTrack>,
    /// The message item's accumulated logprobs, when asked for.
    logprobs: Vec<crate::chat::wire::TokenLogprobs>,
    /// Where the finished answer goes when the request asked to store it.
    store_ctx: Option<StoreCtx>,
    done: bool,
}

struct ItemTrack {
    id: String,
    kind: ItemKind,
    added: bool,
}

enum ItemKind {
    Reasoning(String),
    Message(String),
    Call {
        name: String,
        call_id: String,
        arguments: String,
    },
}

impl ItemTrack {
    fn new(kind: ItemKind) -> Self {
        let prefix = match &kind {
            ItemKind::Reasoning(_) => "rs",
            ItemKind::Message(_) => "msg",
            ItemKind::Call { .. } => "fc",
        };
        Self {
            id: format!("{prefix}_{}", uuid::Uuid::new_v4().simple()),
            kind,
            added: false,
        }
    }

    fn output_item(&self, text: String) -> OutputItem {
        match &self.kind {
            ItemKind::Reasoning(_) => reasoning_item(&self.id, text),
            ItemKind::Message(_) => message_item(&self.id, text, Vec::new()),
            ItemKind::Call {
                name,
                call_id,
                arguments,
            } => call_item(&self.id, name.clone(), call_id.clone(), arguments.clone()),
        }
    }
}

impl StreamBuilder {
    pub(crate) fn new(template: Template, store_ctx: Option<StoreCtx>) -> Self {
        Self {
            template,
            sequencer: Sequencer::new(),
            items: Vec::new(),
            logprobs: Vec::new(),
            store_ctx,
            done: false,
        }
    }

    /// `response.created` then `response.in_progress`, with an empty output.
    pub(crate) fn open(&mut self) -> Vec<Ev> {
        let usage = self.template.usage(0, 0, 0, 0);
        vec![
            self.sequencer
                .push(Ev::Created {
                    sequence_number: 0,
                    response: self
                        .template
                        .response(Status::InProgress, Vec::new(), usage.clone()),
                })
                .expect("the sequence is open"),
            self.sequencer
                .push(Ev::InProgress {
                    sequence_number: 0,
                    response: self
                        .template
                        .response(Status::InProgress, Vec::new(), usage),
                })
                .expect("the sequence is open"),
        ]
    }

    /// Feeds one stable delta, emitting the events it produces. Items are
    /// opened on their first delta, in arrival order. `logprobs` is the
    /// sampled token's full logprob entry (with its bytes) when the client
    /// asked for logprobs; the delta event carries the slim form.
    pub(crate) fn push(
        &mut self,
        delta: StreamDelta,
        logprobs: Option<crate::chat::wire::TokenLogprobs>,
    ) -> Vec<Ev> {
        if self.done {
            return Vec::new();
        }
        let mut events = Vec::new();
        match delta {
            StreamDelta::Reasoning(text) => {
                let index = self.track_index(|kind| matches!(kind, ItemKind::Reasoning(_)));
                let index = match index {
                    Some(index) => index,
                    None => {
                        self.items
                            .push(ItemTrack::new(ItemKind::Reasoning(String::new())));
                        self.items.len() - 1
                    }
                };
                let output_index = index as u32;
                let track = &mut self.items[index];
                if !track.added {
                    events.push(
                        self.sequencer
                            .push(Ev::OutputItemAdded {
                                sequence_number: 0,
                                output_index,
                                item: track.output_item(String::new()),
                            })
                            .expect("open"),
                    );
                    track.added = true;
                }
                let ItemKind::Reasoning(existing) = &mut self.items[index].kind else {
                    unreachable!()
                };
                existing.push_str(&text);
                let item_id = self.items[index].id.clone();
                events.push(
                    self.sequencer
                        .push(Ev::ReasoningTextDelta {
                            sequence_number: 0,
                            item_id,
                            output_index,
                            content_index: 0,
                            delta: text,
                        })
                        .expect("open"),
                );
            }
            StreamDelta::Content(text) => {
                let index = match self.track_index(|kind| matches!(kind, ItemKind::Message(_))) {
                    Some(index) => index,
                    None => {
                        self.items
                            .push(ItemTrack::new(ItemKind::Message(String::new())));
                        self.items.len() - 1
                    }
                };
                let output_index = index as u32;
                let track = &mut self.items[index];
                if !track.added {
                    events.push(
                        self.sequencer
                            .push(Ev::OutputItemAdded {
                                sequence_number: 0,
                                output_index,
                                item: track.output_item(String::new()),
                            })
                            .expect("open"),
                    );
                    events.push(
                        self.sequencer
                            .push(Ev::ContentPartAdded {
                                sequence_number: 0,
                                item_id: track.id.clone(),
                                output_index,
                                content_index: 0,
                                part: OutputContent::OutputText {
                                    text: String::new(),
                                    annotations: Vec::new(),
                                    logprobs: None,
                                },
                            })
                            .expect("open"),
                    );
                    track.added = true;
                }
                let ItemKind::Message(existing) = &mut self.items[index].kind else {
                    unreachable!()
                };
                existing.push_str(&text);
                let delta_logprobs = logprobs.as_ref().map(|entry| EventLogprob {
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
                });
                if let Some(logprob) = logprobs {
                    self.logprobs.push(logprob);
                }
                let item_id = self.items[index].id.clone();
                events.push(
                    self.sequencer
                        .push(Ev::OutputTextDelta {
                            sequence_number: 0,
                            item_id,
                            output_index,
                            content_index: 0,
                            delta: text,
                            logprobs: delta_logprobs.into_iter().collect(),
                        })
                        .expect("open"),
                );
            }
            StreamDelta::Call { id, name, .. } => {
                self.items.push(ItemTrack::new(ItemKind::Call {
                    name,
                    call_id: id,
                    arguments: String::new(),
                }));
                let index = self.items.len() - 1;
                let output_index = index as u32;
                let track = &mut self.items[index];
                events.push(
                    self.sequencer
                        .push(Ev::OutputItemAdded {
                            sequence_number: 0,
                            output_index,
                            item: track.output_item(String::new()),
                        })
                        .expect("open"),
                );
                track.added = true;
            }
            StreamDelta::CallArguments { index, delta } => {
                // `index` is the call's position among this turn's calls.
                let Some(position) = self
                    .items
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| matches!(item.kind, ItemKind::Call { .. }))
                    .map(|(position, _)| position)
                    .nth(index)
                else {
                    return events;
                };
                let output_index = position as u32;
                let track = &mut self.items[position];
                let ItemKind::Call { arguments, .. } = &mut track.kind else {
                    unreachable!()
                };
                arguments.push_str(&delta);
                let item_id = track.id.clone();
                events.push(
                    self.sequencer
                        .push(Ev::FunctionCallArgumentsDelta {
                            sequence_number: 0,
                            item_id,
                            output_index,
                            delta,
                        })
                        .expect("open"),
                );
            }
        }
        events
    }

    /// The completion ended: close every open item, then the single terminal
    /// event carrying the full `response`.
    pub(crate) fn end(&mut self, reason: FinishReason, usage: Usage) -> Vec<Ev> {
        if reason == FinishReason::Cancelled {
            return self.interrupted();
        }
        let mut events = Vec::new();
        for (index, track) in self.items.iter_mut().enumerate() {
            if !track.added {
                continue;
            }
            let output_index = index as u32;
            let item_id = track.id.clone();
            match &mut track.kind {
                ItemKind::Reasoning(text) => {
                    let text = text.clone();
                    events.push(
                        self.sequencer
                            .push(Ev::ReasoningTextDone {
                                sequence_number: 0,
                                item_id,
                                output_index,
                                content_index: 0,
                                text: text.clone(),
                            })
                            .expect("open"),
                    );
                    events.push(
                        self.sequencer
                            .push(Ev::OutputItemDone {
                                sequence_number: 0,
                                output_index,
                                item: reasoning_item(&track.id, text),
                            })
                            .expect("open"),
                    );
                }
                ItemKind::Message(text) => {
                    let text = text.clone();
                    events.push(
                        self.sequencer
                            .push(Ev::OutputTextDone {
                                sequence_number: 0,
                                item_id: item_id.clone(),
                                output_index,
                                content_index: 0,
                                text: text.clone(),
                                logprobs: Vec::new(),
                            })
                            .expect("open"),
                    );
                    events.push(
                        self.sequencer
                            .push(Ev::ContentPartDone {
                                sequence_number: 0,
                                item_id,
                                output_index,
                                content_index: 0,
                                part: OutputContent::OutputText {
                                    text: text.clone(),
                                    annotations: Vec::new(),
                                    logprobs: None,
                                },
                            })
                            .expect("open"),
                    );
                    events.push(
                        self.sequencer
                            .push(Ev::OutputItemDone {
                                sequence_number: 0,
                                output_index,
                                item: message_item(&track.id, text, self.logprobs.clone()),
                            })
                            .expect("open"),
                    );
                }
                ItemKind::Call { arguments, .. } => {
                    let arguments = arguments.clone();
                    events.push(
                        self.sequencer
                            .push(Ev::FunctionCallArgumentsDone {
                                sequence_number: 0,
                                item_id,
                                output_index,
                                arguments: arguments.clone(),
                            })
                            .expect("open"),
                    );
                    let item = track.output_item(String::new());
                    let OutputItem::FunctionCall {
                        arguments: final_arguments,
                        ..
                    } = &item
                    else {
                        unreachable!()
                    };
                    let _ = final_arguments;
                    events.push(
                        self.sequencer
                            .push(Ev::OutputItemDone {
                                sequence_number: 0,
                                output_index,
                                item: {
                                    let mut item = item;
                                    if let OutputItem::FunctionCall {
                                        arguments: slot, ..
                                    } = &mut item
                                    {
                                        *slot = arguments;
                                    }
                                    item
                                },
                            })
                            .expect("open"),
                    );
                }
            }
        }
        let output = self.final_output();
        let status = match reason {
            FinishReason::Eog | FinishReason::Stop => Status::Completed,
            _ => Status::Incomplete,
        };
        let response = self.template.response(status, output, usage);
        let terminal = match status {
            Status::Completed => Ev::Completed {
                sequence_number: 0,
                response: response.clone(),
            },
            _ => Ev::Incomplete {
                sequence_number: 0,
                response: response.clone(),
            },
        };
        if let Some(event) = self.sequencer.push(terminal) {
            events.push(event);
        }
        // The terminal event went out carrying the full response: that is
        // the moment a stored answer exists.
        if let Some(store_ctx) = &self.store_ctx {
            store_ctx.record(&response);
        }
        self.done = true;
        events
    }

    pub(crate) fn timeout(&mut self) -> Vec<Ev> {
        self.fail(
            "server_error",
            "no answer within the endpoint's timeout".to_owned(),
        )
    }

    pub(crate) fn interrupted(&mut self) -> Vec<Ev> {
        self.fail(
            "server_error",
            "the serving thread stopped before the request ended".to_owned(),
        )
    }

    pub(crate) fn error(&mut self, error: OpenAiError) -> Vec<Ev> {
        self.fail("server_error", error.to_string())
    }

    fn fail(&mut self, code: &str, message: String) -> Vec<Ev> {
        if self.done {
            return Vec::new();
        }
        self.done = true;
        self.sequencer
            .push(Ev::Error {
                sequence_number: 0,
                code: code.to_owned(),
                message,
                param: None,
            })
            .into_iter()
            .collect()
    }

    fn final_output(&self) -> Vec<OutputItem> {
        self.items
            .iter()
            .map(|track| match &track.kind {
                ItemKind::Reasoning(text) => reasoning_item(&track.id, text.clone()),
                ItemKind::Message(text) => {
                    message_item(&track.id, text.clone(), self.logprobs.clone())
                }
                ItemKind::Call {
                    name,
                    call_id,
                    arguments,
                } => call_item(&track.id, name.clone(), call_id.clone(), arguments.clone()),
            })
            .collect()
    }

    fn track_index(&self, matches: impl Fn(&ItemKind) -> bool) -> Option<usize> {
        self.items.iter().position(|item| matches(&item.kind))
    }
}
