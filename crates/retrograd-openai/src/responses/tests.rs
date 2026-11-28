//! Regression tests for the buffered event sequence and the live stream
//! builder.

use serde_json::json;

use super::buffered::buffered_events;
use super::builder::StreamBuilder;
use super::convert::prepare;
use super::events::ResponseEvent as Ev;
use super::template::{Template, output_items};
use super::wire::Status;
use crate::render::Completion;
use crate::stream::StreamDelta;

fn template() -> Template {
    Template {
        id: "resp_test".into(),
        created: 1,
        model: "m".into(),
        fingerprint: String::new(),
        prepared: prepare(
            serde_json::from_value(json!({"model":"m","input":"hi","store":false})).unwrap(),
        )
        .unwrap(),
    }
}

#[test]
fn buffered_reasoning_keeps_its_id_in_the_terminal_response() {
    let completion = Completion {
        content: Some("answer".into()),
        reasoning: "plan".into(),
        tool_calls: Vec::new(),
        finish_reason: crate::chat::wire::FinishReason::Stop,
        usage: Default::default(),
        parse_errors: 0,
        logprobs: None,
        reasoning_tokens: 1,
    };
    let output = output_items(&completion);
    let expected = serde_json::to_value(&output[0]).unwrap()["id"].clone();
    let template = template();
    for event in buffered_events(
        &template,
        &completion,
        Status::Completed,
        output,
        template.usage(1, 2, 1, 0),
    ) {
        let event = serde_json::to_value(event).unwrap();
        if event["item"]["type"] == "reasoning" {
            assert_eq!(event["item"]["id"], expected);
        }
        if event["type"] == "response.completed" {
            assert_eq!(event["response"]["output"][0]["id"], expected);
        }
    }
}

#[test]
fn flushing_a_text_tail_does_not_repeat_the_previous_logprob() {
    let mut builder = StreamBuilder::new(template(), None);
    builder.open();
    builder.push(
        StreamDelta::Content("a".into()),
        Some(crate::chat::wire::TokenLogprobs {
            token: "a".into(),
            bytes: vec![b'a'],
            logprob: -0.5,
            top_logprobs: Vec::new(),
        }),
    );
    let events = builder.push(StreamDelta::Content(" tail".into()), None);
    assert!(events.iter().all(
        |event| !matches!(event, Ev::OutputTextDelta { logprobs, .. } if !logprobs.is_empty())
    ));
}
