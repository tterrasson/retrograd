//! The streamed answer as SSE: a cold target streams live - the session's
//! event stream is cut into protocol events as it is produced - while a live
//! run answers buffered, the whole sequence cut from the finished answer.

use std::convert::Infallible;

use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response as AxumResponse};
use retrograd_infer::Event;

use crate::error::OpenAiError;
use crate::render::finish;
use crate::responses::buffered::buffered_events;
use crate::responses::builder::StreamBuilder;
use crate::responses::events::{ResponseEvent as Ev, Sequencer};
use crate::responses::persist::StoreCtx;
use crate::responses::template::{Template, output_items, status_of};
use crate::session::{ServingJob, WeightsSpec};
use crate::stream::{StreamDelta, StreamParser};
use crate::{Endpoint, Target};

fn response_event(event: &Ev) -> axum::response::sse::Event {
    crate::json_event(event).event(event.kind())
}

/// How often a stream that is still waiting for its answer says so.
const KEEP_ALIVE: std::time::Duration = std::time::Duration::from_secs(15);

/// How many decoded events the forwarder between the session's blocking
/// stream and this async one may buffer.
const EVENT_FORWARD: usize = 64;

/// The streamed sequence. A cold target streams live; a live run answers
/// buffered (its answer exists only once its thread is free), and the same
/// event sequence is cut from it whole.
pub(crate) fn responses_stream(
    endpoint: Endpoint,
    target: Target,
    template: Template,
    store_ctx: StoreCtx,
) -> AxumResponse {
    match target {
        Target::Cold { spec, fingerprint } => {
            let mut template = template;
            template.fingerprint = fingerprint.clone();
            let mut store_ctx = store_ctx;
            store_ctx.fingerprint = fingerprint;
            stream_events(endpoint, spec, template, store_ctx).into_response()
        }
        Target::Live { .. } => {
            stream_buffered(endpoint, target, template, store_ctx).into_response()
        }
    }
}

/// The buffered sequence: the whole answer exists, and the event sequence is
/// cut from it in the protocol's order.
fn stream_buffered(
    endpoint: Endpoint,
    target: Target,
    template: Template,
    mut store_ctx: StoreCtx,
) -> AxumResponse {
    let events = async_stream::stream! {
        match endpoint.sample(target, template.prepared.request.clone()).await {
            Ok((answers, fingerprint)) => {
                let mut template = template;
                template.fingerprint = fingerprint.clone();
                store_ctx.fingerprint = fingerprint;
                let answer = answers.into_iter().next().expect("a live run answers one choice");
                let completion = finish(answer, &[]);
                let status = status_of(&completion);
                let usage = template.usage(
                    completion.usage.prompt_tokens as usize,
                    completion.usage.completion_tokens as usize,
                    completion.reasoning_tokens,
                    completion.usage.prompt_tokens_details.cached_tokens as usize,
                );
                let output = output_items(&completion);
                let mut sequencer = Sequencer::new();
                // Store before yielding the terminal event: the client may
                // fetch the response immediately or disconnect at that event.
                store_ctx.record(&template.response(status, output.clone(), usage.clone()));
                for event in buffered_events(&template, &completion, status, output, usage) {
                    if let Some(event) = sequencer.push(event) {
                        yield Ok::<_, Infallible>(response_event(&event));
                    }
                }
            }
            Err(error) => {
                let mut sequencer = Sequencer::new();
                if let Some(event) = sequencer.push(Ev::Error {
                    sequence_number: 0,
                    code: "server_error".into(),
                    message: error.to_string(),
                    param: None,
                }) {
                    yield Ok(response_event(&event));
                }
            }
        }
    };
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(KEEP_ALIVE).text("keep-alive"))
        .into_response()
}

/// The live sequence: the session's event stream is consumed as it is
/// produced and each stable delta becomes the protocol's events.
fn stream_events(
    endpoint: Endpoint,
    spec: WeightsSpec,
    template: Template,
    store_ctx: StoreCtx,
) -> AxumResponse {
    let events = async_stream::stream! {
        let mut builder = StreamBuilder::new(template, Some(store_ctx));
        for event in builder.open() {
            yield Ok::<_, Infallible>(response_event(&event));
        }
        let deadline = tokio::time::Instant::now() + endpoint.timeout;
        let opened = tokio::time::timeout_at(
            deadline,
            endpoint.session.open(spec, builder.template.prepared.request.clone()),
        )
        .await;
        match opened {
            Err(_) => {
                for event in builder.timeout() {
                    yield Ok::<_, Infallible>(response_event(&event));
                }
            }
            Ok(Err(error)) => {
                for event in builder.error(error) {
                    yield Ok::<_, Infallible>(response_event(&event));
                }
            }
            Ok(Ok(job)) => {
                let ServingJob { stream, prompt_tokens, reader } = job;
                let (tx, mut rx) = tokio::sync::mpsc::channel::<Event>(EVENT_FORWARD);
                tokio::task::spawn_blocking(move || {
                    for event in stream {
                        if tx.blocking_send(event).is_err() {
                            break;
                        }
                    }
                });
                let mut parser = reader.map(StreamParser::new);
                let mut tokens = 0_u64;
                let mut reasoning_tokens = 0_u64;
                loop {
                    let next = tokio::time::timeout_at(deadline, rx.recv()).await;
                    match next {
                        Err(_) => {
                            for event in builder.timeout() {
                                yield Ok::<_, Infallible>(response_event(&event));
                            }
                            break;
                        }
                        Ok(None) => {
                            for event in builder.interrupted() {
                                yield Ok::<_, Infallible>(response_event(&event));
                            }
                            break;
                        }
                        Ok(Some(event)) => match event {
                            Event::Token(token) => {
                                tokens += 1;
                                let logprobs = token.sampled_logprob.map(|logprob| {
                                    crate::chat::wire::TokenLogprobs {
                                        token: String::from_utf8_lossy(&token.piece).into_owned(),
                                        logprob,
                                        bytes: token.piece.clone(),
                                        top_logprobs: token.top_logprobs.iter().map(|top| {
                                            crate::chat::wire::TopLogprob {
                                                token: String::from_utf8_lossy(&top.piece).into_owned(),
                                                logprob: top.logprob,
                                                bytes: top.piece.clone(),
                                            }
                                        }).collect(),
                                    }
                                });
                                let deltas = match parser.as_mut() {
                                    Some(parser) => {
                                        let before = parser.parsed_reasoning_len();
                                        let deltas = parser.push(&token.text);
                                        // Attribute this token to the reasoning
                                        // block when the parse grew it.
                                        if parser.parsed_reasoning_len() > before {
                                            reasoning_tokens += 1;
                                        }
                                        deltas
                                    }
                                    None => match token.text.is_empty() {
                                        true => Vec::new(),
                                        false => vec![StreamDelta::Content(token.text.clone())],
                                    },
                                };
                                let mut logprobs = logprobs;
                                for delta in deltas {
                                    let entry = if matches!(delta, StreamDelta::Content(_)) { logprobs.take() } else { None };
                                    for event in builder.push(delta, entry) {
                                        yield Ok::<_, Infallible>(response_event(&event));
                                    }
                                }
                            }
                            Event::End { reason, text, cached_tokens, .. } => {
                                let deltas = match parser.as_mut() {
                                    Some(parser) => {
                                        let mut deltas = parser.push(&text);
                                        deltas.extend(parser.finish());
                                        deltas
                                    }
                                    None => match text.is_empty() {
                                        true => Vec::new(),
                                        false => vec![StreamDelta::Content(text.clone())],
                                    },
                                };
                                for delta in deltas {
                                    for event in builder.push(delta, None) {
                                        yield Ok::<_, Infallible>(response_event(&event));
                                    }
                                }
                                let usage = builder.template.usage(
                                    prompt_tokens,
                                    tokens as usize,
                                    reasoning_tokens as usize,
                                    cached_tokens,
                                );
                                for event in builder.end(reason, usage) {
                                    yield Ok::<_, Infallible>(response_event(&event));
                                }
                                break;
                            }
                            Event::Error(error) => {
                                for event in builder.error(OpenAiError::from(error)) {
                                    yield Ok::<_, Infallible>(response_event(&event));
                                }
                                break;
                            }
                        },
                    }
                }
                drop(rx);
            }
        }
    };
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(KEEP_ALIVE).text("keep-alive"))
        .into_response()
}
