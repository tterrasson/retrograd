use serde_json::{Value, json};

use retrograd_core::{Error, Result};

use super::{ToolConversationRenderer, ToolStream};
use crate::chat_template::{TemplateTool, template_tools};
use crate::{
    ChatExample, ChatExampleError, ChatMessage, ChatToolCall, DatasetBackend, IGNORE_LABEL,
};

fn tool(name: &str) -> TemplateTool {
    TemplateTool {
        name: name.into(),
        description: String::new(),
        parameters: json!({"type": "object"}),
    }
}

fn call(id: Option<&str>, name: &str) -> ChatToolCall {
    ChatToolCall {
        id: id.map(str::to_owned),
        name: name.into(),
        arguments: json!({"cmd": "ls"}),
    }
}

fn calling(calls: Vec<ChatToolCall>) -> ChatMessage {
    ChatMessage {
        tool_calls: calls,
        ..ChatMessage::text("assistant", "")
    }
}

fn answer(id: Option<&str>, content: &str) -> ChatMessage {
    ChatMessage {
        tool_call_id: id.map(str::to_owned),
        ..ChatMessage::text("tool", content)
    }
}

fn record(tools: &[&str], messages: Vec<ChatMessage>) -> ChatExample {
    ChatExample {
        tools: tools.iter().map(|name| tool(name)).collect(),
        messages,
        rubric: None,
        metadata: Default::default(),
    }
}

fn user(content: &str) -> ChatMessage {
    ChatMessage::text("user", content)
}

fn assistant(content: &str) -> ChatMessage {
    ChatMessage::text("assistant", content)
}

#[test]
fn a_call_answered_then_a_final_answer_is_a_valid_record() {
    let example = record(
        &["run"],
        vec![
            user("go"),
            calling(vec![call(Some("a"), "run"), call(None, "run")]),
            // Answered out of order by id, then positionally.
            answer(Some("a"), "one"),
            answer(None, ""),
            assistant("done"),
        ],
    );
    example.validate().unwrap();
    assert!(example.is_tool_record());
}

#[test]
fn an_observation_needs_a_call_to_answer() {
    let error = record(
        &["run"],
        vec![user("go"), answer(None, "x"), assistant("a")],
    )
    .validate()
    .unwrap_err();
    assert_eq!(error, ChatExampleError::ToolWithoutCall);

    // Every call already has its answer.
    let error = record(
        &["run"],
        vec![
            user("go"),
            calling(vec![call(None, "run")]),
            answer(None, "x"),
            answer(None, "y"),
            assistant("a"),
        ],
    )
    .validate()
    .unwrap_err();
    assert_eq!(error, ChatExampleError::ToolWithoutCall);
}

#[test]
fn a_call_is_answered_before_anyone_else_speaks() {
    let error = record(
        &["run"],
        vec![
            user("go"),
            calling(vec![call(None, "run"), call(None, "run")]),
            answer(None, "x"),
            assistant("a"),
        ],
    )
    .validate()
    .unwrap_err();
    assert_eq!(
        error,
        ChatExampleError::UnansweredCall {
            id: "call_1".into()
        }
    );
    assert_eq!(
        error.to_string(),
        "tool call 'call_1' is never answered by a 'tool' message"
    );

    let error = record(&["run"], vec![user("go"), calling(vec![call(None, "run")])])
        .validate()
        .unwrap_err();
    assert!(matches!(error, ChatExampleError::UnansweredCall { .. }));
}

#[test]
fn an_observation_answers_a_call_of_its_own_turn_once() {
    let error = record(
        &["run"],
        vec![
            user("go"),
            calling(vec![call(Some("a"), "run")]),
            answer(Some("b"), "x"),
            assistant("a"),
        ],
    )
    .validate()
    .unwrap_err();
    assert_eq!(error, ChatExampleError::UnknownCallId { id: "b".into() });
}

#[test]
fn an_observation_named_after_another_tool_is_refused() {
    let mut observation = answer(None, "x");
    observation.name = Some("other".into());
    let error = record(
        &["run", "other"],
        vec![
            user("go"),
            calling(vec![call(None, "run")]),
            observation,
            assistant("a"),
        ],
    )
    .validate()
    .unwrap_err();
    assert!(
        matches!(error, ChatExampleError::ToolNameMismatch { .. }),
        "{error}"
    );
}

#[test]
fn a_call_names_a_declared_tool() {
    let messages = || {
        vec![
            user("go"),
            calling(vec![call(None, "run")]),
            answer(None, "x"),
            assistant("a"),
        ]
    };
    assert_eq!(
        record(&["other"], messages()).validate().unwrap_err(),
        ChatExampleError::UndeclaredTool { name: "run".into() }
    );
    assert_eq!(
        record(&[], messages()).validate().unwrap_err(),
        ChatExampleError::CallsWithoutTools
    );
}

#[test]
fn the_catalog_names_each_tool_once() {
    assert_eq!(
        record(&["run", "run"], vec![user("go"), assistant("a")])
            .validate()
            .unwrap_err(),
        ChatExampleError::DuplicateToolName { name: "run".into() }
    );
    assert_eq!(
        record(&[""], vec![user("go"), assistant("a")])
            .validate()
            .unwrap_err(),
        ChatExampleError::EmptyToolName
    );
    let mut nameless = call(None, "");
    nameless.name.clear();
    assert_eq!(
        record(&["run"], vec![user("go"), calling(vec![nameless])])
            .validate()
            .unwrap_err(),
        ChatExampleError::EmptyToolName
    );
}

#[test]
fn arguments_are_an_object_or_a_string_holding_one() {
    let parsed: ChatToolCall = serde_json::from_value(json!({
        "id": "a", "type": "function",
        "function": {"name": "run", "arguments": "{\"cmd\": \"ls\"}"},
    }))
    .unwrap();
    assert_eq!(parsed.arguments, json!({"cmd": "ls"}));
    // Written back as the object.
    assert_eq!(
        serde_json::to_value(&parsed).unwrap()["function"]["arguments"],
        json!({"cmd": "ls"})
    );

    for arguments in [json!("not json"), json!("[1]"), json!([1])] {
        let parsed: ChatToolCall = serde_json::from_value(json!({
            "function": {"name": "run", "arguments": arguments},
        }))
        .unwrap();
        let error = record(
            &["run"],
            vec![
                user("go"),
                calling(vec![parsed]),
                answer(None, ""),
                assistant("a"),
            ],
        )
        .validate()
        .unwrap_err();
        assert_eq!(
            error,
            ChatExampleError::ArgumentsNotAnObject { name: "run".into() },
            "{arguments}"
        );
    }
}

#[test]
fn a_tool_field_stays_on_its_own_role() {
    let mut stray = user("go");
    stray.tool_call_id = Some("a".into());
    assert_eq!(
        record(&["run"], vec![stray, assistant("a")])
            .validate()
            .unwrap_err(),
        ChatExampleError::ToolFieldOnWrongRole {
            field: "tool_call_id",
            role: "user".into()
        }
    );
    let mut stray = answer(None, "x");
    stray.raw = true;
    let error = record(
        &["run"],
        vec![user("go"), calling(vec![call(None, "run")]), stray],
    )
    .validate()
    .unwrap_err();
    assert_eq!(
        error,
        ChatExampleError::ToolFieldOnWrongRole {
            field: "raw",
            role: "tool".into()
        }
    );
}

#[test]
fn only_a_calling_turn_or_an_observation_may_be_empty() {
    record(
        &["run"],
        vec![
            user("go"),
            calling(vec![call(None, "run")]),
            answer(None, ""),
            assistant("a"),
        ],
    )
    .validate()
    .unwrap();
    assert_eq!(
        record(&["run"], vec![user("go"), assistant("")])
            .validate()
            .unwrap_err(),
        ChatExampleError::EmptyContent
    );
}

/// A chat template small enough to predict by hand: `<role>content</role>`,
/// a `<tools>` header, calls written `<call>{json}</call>`, and an assistant
/// closer that is the one special token of a byte-level vocabulary.
pub(crate) struct TemplateBackend {
    native: bool,
    /// Whether the assistant closer is an end-of-generation token.
    eog_closer: bool,
    /// Whether rendering a turn with its calls leaves the rest of the text
    /// alone.
    local: bool,
    /// Written before the last message when it is an assistant turn, the
    /// way Qwen3 writes an empty `<think>` block there.
    last_turn_prefix: &'static str,
    /// Opens an assistant turn already in the conversation, where the
    /// generation prompt writes `<assistant>`.
    historic_opener: &'static str,
}

const BOS: i32 = 999;
const EOG: i32 = 1000;
const EOS: i32 = 998;
const CLOSER: &str = "</assistant>";

impl Default for TemplateBackend {
    fn default() -> Self {
        Self {
            native: true,
            eog_closer: true,
            local: true,
            last_turn_prefix: "",
            historic_opener: "<assistant>",
        }
    }
}

impl TemplateBackend {
    fn closer(&self) -> &'static str {
        match self.eog_closer {
            true => CLOSER,
            false => "<end/>",
        }
    }
}

fn bytes(text: &str) -> Vec<i32> {
    let mut tokens = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(CLOSER) {
        tokens.extend(rest[..at].bytes().map(i32::from));
        tokens.push(EOG);
        rest = &rest[at + CLOSER.len()..];
    }
    tokens.extend(rest.bytes().map(i32::from));
    tokens
}

impl DatasetBackend for TemplateBackend {
    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        let mut tokens = vec![BOS];
        tokens.extend(bytes(text));
        Ok(tokens)
    }

    fn eos_token(&self) -> Result<i32> {
        Ok(EOS)
    }

    fn format_chat(&self, messages: &[(&str, &str)], add_assistant: bool) -> Result<String> {
        let mut rendered = String::new();
        for (role, content) in messages {
            rendered.push_str(&format!("<{role}>{content}</{role}>"));
        }
        if add_assistant {
            rendered.push_str("<assistant>");
        }
        Ok(rendered)
    }

    fn tokenize_fragment(&self, text: &str) -> Result<Vec<i32>> {
        Ok(bytes(text))
    }

    fn is_eog_token(&self, token: i32) -> Result<bool> {
        Ok(token == EOG || token == EOS)
    }

    fn format_chat_messages(
        &self,
        messages_json: &str,
        tools_json: Option<&str>,
        add_assistant: bool,
    ) -> Result<String> {
        let messages: Vec<Value> = serde_json::from_str(messages_json).unwrap();
        let mut rendered = String::new();
        if let Some(tools) = tools_json {
            rendered.push_str(&format!("<tools>{tools}</tools>"));
        }
        for (index, message) in messages.iter().enumerate() {
            let role = message["role"].as_str().unwrap();
            let calls = message["tool_calls"].as_array();
            if !self.local && calls.is_some() {
                rendered.insert_str(0, "<calls/>");
            }
            let opener = match role {
                "assistant" if index + 1 == messages.len() => {
                    format!("{}{}", self.historic_opener, self.last_turn_prefix)
                }
                "assistant" => self.historic_opener.to_owned(),
                role => format!("<{role}>"),
            };
            rendered.push_str(&format!("{opener}{}", message["content"].as_str().unwrap()));
            for call in calls.into_iter().flatten() {
                let function = &call["function"];
                rendered.push_str(&format!(
                    "<call>{}</call>",
                    json!({"name": function["name"], "arguments": function["arguments"]})
                ));
            }
            match role {
                "assistant" => rendered.push_str(self.closer()),
                role => rendered.push_str(&format!("</{role}>")),
            }
        }
        if add_assistant {
            rendered.push_str("<assistant>");
        }
        Ok(rendered)
    }

    fn chat_template_supports_tools(&self) -> Result<bool> {
        Ok(self.native)
    }

    fn tool_call_parser(&self, _tools_json: &str) -> Result<Option<String>> {
        Ok(self.native.then(|| "calls".to_owned()))
    }

    fn parse_assistant(&self, parser: &str, text: &str) -> Result<String> {
        assert_eq!(parser, "calls");
        let mut content = String::new();
        let mut calls = Vec::new();
        let mut rest = text;
        while let Some(open) = rest.find("<call>") {
            content.push_str(&rest[..open]);
            let (body, after) = rest[open + "<call>".len()..]
                .split_once("</call>")
                .ok_or_else(|| Error::runtime("unterminated call"))?;
            let body: Value =
                serde_json::from_str(body).map_err(|error| Error::runtime(error.to_string()))?;
            calls.push(json!({
                "id": "",
                "name": body["name"],
                "arguments": body["arguments"].to_string(),
            }));
            rest = after;
        }
        content.push_str(rest);
        Ok(json!({"content": content, "tool_calls": calls}).to_string())
    }
}

fn run_record(messages: Vec<ChatMessage>) -> ChatExample {
    let mut example = record(&["run"], messages);
    example.tools[0].description = "d".into();
    example
}

/// user → a call → its result → the answer.
fn one_call(content: &str) -> ChatExample {
    let mut calling = calling(vec![call(None, "run")]);
    calling.content = content.into();
    run_record(vec![
        user("go"),
        calling,
        answer(None, "a.txt"),
        assistant("done"),
    ])
}

fn stream(backend: &TemplateBackend, example: &ChatExample) -> Result<ToolStream> {
    ToolConversationRenderer::new(backend).stream(example)
}

fn trained(stream: &ToolStream) -> Vec<i32> {
    stream
        .tokens
        .iter()
        .zip(&stream.train_mask)
        .filter(|(_, trained)| **trained)
        .map(|(token, _)| *token)
        .collect()
}

#[test]
fn only_the_assistant_turns_and_their_closers_are_trained() {
    let backend = TemplateBackend::default();
    let stream = stream(&backend, &one_call("")).unwrap();
    let tools = template_tools(&run_record(Vec::new()).tools).unwrap();
    let call_text = r#"<call>{"arguments":{"cmd":"ls"},"name":"run"}</call>"#;

    let mut tokens = vec![BOS];
    let mut mask = vec![false];
    let mut push = |text: &str, train: bool| {
        let piece = bytes(text);
        mask.resize(mask.len() + piece.len(), train);
        tokens.extend(piece);
    };
    push(
        &format!("<tools>{tools}</tools><user>go</user><assistant>"),
        false,
    );
    // What the template writes for the turn, then the closer the policy
    // stops on.
    push(call_text, true);
    push(CLOSER, true);
    push("<tool>a.txt</tool><assistant>", false);
    push("done", true);
    push(CLOSER, true);
    assert_eq!(stream.tokens, tokens);
    assert_eq!(stream.train_mask, mask);
    // Nothing the template writes after the last closer is in the stream.
    assert_eq!(stream.tokens.last(), Some(&EOG));

    let labels = stream.labels();
    assert_eq!(labels.len(), stream.tokens.len() - 1);
    for (t, label) in labels.iter().enumerate() {
        match stream.train_mask[t + 1] {
            true => assert_eq!(*label, stream.tokens[t + 1]),
            false => assert_eq!(*label, IGNORE_LABEL),
        }
    }
}

#[test]
fn prose_before_a_call_is_part_of_the_turn() {
    let backend = TemplateBackend::default();
    let stream = stream(&backend, &one_call("Let me look.")).unwrap();
    let trained = trained(&stream);
    assert!(
        trained.starts_with(&bytes("Let me look.<call>")),
        "{:?}",
        String::from_utf8_lossy(&trained.iter().map(|&t| t as u8).collect::<Vec<_>>())
    );
}

#[test]
fn a_blind_template_gets_the_prompt_catalog_and_the_hermes_calls() {
    let backend = TemplateBackend {
        native: false,
        ..Default::default()
    };
    let stream = stream(&backend, &one_call("Let me look.")).unwrap();
    let text = String::from_utf8_lossy(
        &stream
            .tokens
            .iter()
            .filter(|&&token| token < 256)
            .map(|&token| token as u8)
            .collect::<Vec<_>>(),
    )
    .into_owned();
    assert!(
        text.starts_with("<system>Available tools (JSON): "),
        "a system turn of its own carries the catalog: {text}"
    );
    assert!(
        !text.contains("<tools>"),
        "the template is handed no catalog"
    );
    assert!(text.contains("<tool>call_0: a.txt</tool>"), "{text}");
    let trained = trained(&stream);
    let expected = bytes(
        "Let me look.\n<tool_call>{\"name\":\"run\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>",
    );
    assert!(trained.starts_with(&expected), "{text}");
}

#[test]
fn an_existing_system_turn_gets_the_catalog_after_a_blank_line() {
    let backend = TemplateBackend {
        native: false,
        ..Default::default()
    };
    let mut example = one_call("");
    example
        .messages
        .insert(0, ChatMessage::text("system", "You fix bugs."));
    let stream = stream(&backend, &example).unwrap();
    assert!(stream.tokens[1..].starts_with(&bytes("<system>You fix bugs.\n\nAvailable tools")),);
}

#[test]
fn a_failed_call_is_marked_the_way_a_rollout_marks_it() {
    let mut example = one_call("");
    example.messages[2].is_error = true;
    let native = stream(&TemplateBackend::default(), &example).unwrap();
    assert!(
        native
            .tokens
            .windows(bytes("<tool>ERROR: a.txt</tool>").len())
            .any(|window| window == bytes("<tool>ERROR: a.txt</tool>"))
    );
}

#[test]
fn a_raw_turn_is_tokenized_verbatim_and_must_read_back_as_its_calls() {
    let backend = TemplateBackend::default();
    let written = r#"<call>{"arguments":{"cmd":"ls"},"name":"run"}</call>"#;
    let mut example = one_call(written);
    example.messages[1].raw = true;
    let stream = stream(&backend, &example).unwrap();
    assert!(trained(&stream).starts_with(&bytes(written)));

    // The text calls something else than the record declares.
    let mut example = one_call(r#"<call>{"arguments":{"cmd":"rm"},"name":"run"}</call>"#);
    example.messages[1].raw = true;
    let error = self::stream(&backend, &example).unwrap_err();
    assert!(error.to_string().contains("does not read back"), "{error}");

    // A teacher of another family: nothing this template's parser reads.
    let mut example = one_call("<tool_call>{\"name\":\"run\"}</tool_call>");
    example.messages[1].raw = true;
    let error = self::stream(&backend, &example).unwrap_err();
    assert!(error.to_string().contains("does not read back"), "{error}");
}

#[test]
fn a_turn_with_no_declared_call_must_not_read_as_one() {
    let mut example = one_call("");
    example.messages[3].content = r#"<call>{"arguments":{},"name":"run"}</call>"#.into();
    let error = stream(&TemplateBackend::default(), &example).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("assistant turn 1 does not read back"),
        "{error}"
    );
}

#[test]
fn calls_written_in_the_prose_and_declared_are_refused() {
    let error = stream(
        &TemplateBackend::default(),
        &one_call(r#"<call>{"arguments":{"cmd":"ls"},"name":"run"}</call>"#),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("gives its tool calls twice"),
        "{error}"
    );

    let blind = TemplateBackend {
        native: false,
        ..Default::default()
    };
    let error = stream(
        &blind,
        &one_call("<tool_call>{\"name\":\"run\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>"),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("gives its tool calls twice"),
        "{error}"
    );
}

#[test]
fn a_template_that_rewrites_other_text_for_a_turn_is_refused() {
    let backend = TemplateBackend {
        local: false,
        ..Default::default()
    };
    let error = stream(&backend, &one_call("")).unwrap_err();
    assert!(error.to_string().contains("non-locally"), "{error}");
}

#[test]
fn a_closer_that_does_not_stop_generation_is_framing_and_eos_is_trained() {
    let backend = TemplateBackend {
        eog_closer: false,
        ..Default::default()
    };
    let stream = stream(&backend, &one_call("")).unwrap();
    let trained = trained(&stream);
    let call_text = bytes(r#"<call>{"arguments":{"cmd":"ls"},"name":"run"}</call>"#);
    let mut expected = call_text;
    expected.push(EOS);
    expected.extend(bytes("done"));
    expected.push(EOS);
    assert_eq!(trained, expected);
    // The template's closer is still in the stream, as context.
    assert!(
        stream
            .tokens
            .windows(bytes("<end/><tool>").len())
            .any(|window| window == bytes("<end/><tool>"))
    );
}

#[test]
fn a_record_ending_on_the_observation_of_its_last_call_stops_at_that_call() {
    // The shape an environment that ends the episode on `submit` produces.
    let example = run_record(vec![
        user("go"),
        calling(vec![call(None, "run")]),
        answer(None, "a.txt"),
    ]);
    let stream = stream(&TemplateBackend::default(), &example).unwrap();
    assert_eq!(
        stream.tokens.last(),
        Some(&EOG),
        "the calling turn's closer"
    );
    assert!(stream.train_mask.last().copied().unwrap());
    let observation = bytes("a.txt");
    assert!(
        !stream
            .tokens
            .windows(observation.len())
            .any(|window| window == observation),
        "nothing follows the observation, so it is not in the stream"
    );

    // A user turn after the last answer is something else: nothing
    // answers it.
    let mut example = one_call("");
    example.messages.push(user("and then?"));
    let error = self::stream(&TemplateBackend::default(), &example).unwrap_err();
    assert!(
        error.to_string().contains("must end on an assistant turn"),
        "{error}"
    );
}

#[test]
fn a_backend_that_cannot_render_tools_says_so() {
    struct Plain;
    impl DatasetBackend for Plain {
        fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
            Ok(bytes(text))
        }
        fn eos_token(&self) -> Result<i32> {
            Ok(0)
        }
        fn format_chat(&self, _: &[(&str, &str)], _: bool) -> Result<String> {
            Ok(String::new())
        }
    }
    let error = ToolConversationRenderer::new(&Plain)
        .stream(&one_call(""))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot render tool conversations"),
        "{error}"
    );
}

#[test]
fn two_calls_of_one_turn_are_answered_in_order() {
    let calling = calling(vec![call(Some("a"), "run"), call(Some("b"), "run")]);
    let example = run_record(vec![
        user("go"),
        calling,
        answer(Some("b"), "second"),
        answer(Some("a"), "first"),
        assistant("done"),
    ]);
    let blind = TemplateBackend {
        native: false,
        ..Default::default()
    };
    let stream = stream(&blind, &example).unwrap();
    let context = bytes("<tool>b: second</tool><tool>a: first</tool>");
    assert!(
        stream
            .tokens
            .windows(context.len())
            .any(|window| window == context)
    );
}

#[test]
fn plain_and_tool_records_share_a_file_and_each_keeps_its_own_path() {
    let backend = TemplateBackend::default();
    let tool_line = serde_json::to_string(&one_call("")).unwrap();
    let plain_line =
        r#"{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}"#;
    let tmp = tempfile::tempdir().expect("create temp dir");
    let path = tmp.path().join("retrograd-dataset-mixed.jsonl");
    std::fs::write(&path, format!("{plain_line}\n{tool_line}\n")).unwrap();

    let n_ctx = 512;
    let prepared = crate::prepare(&backend, &path, crate::DataFormat::ChatJsonl, n_ctx).unwrap();
    assert_eq!(prepared.examples, 2);
    let plain: ChatExample = serde_json::from_str(plain_line).unwrap();
    let (tokens, labels) = crate::prepare_conversation(&backend, &plain, n_ctx).unwrap();
    assert_eq!(&prepared.tokens[..tokens.len()], tokens.as_slice());
    assert_eq!(&prepared.labels[..labels.len()], labels.as_slice());

    let stream = self::stream(&backend, &one_call("")).unwrap();
    let (tokens, labels) = stream.clone().into_row(n_ctx).unwrap();
    assert_eq!(
        &prepared.tokens[n_ctx..n_ctx + tokens.len()],
        tokens.as_slice()
    );
    assert_eq!(
        &prepared.labels[n_ctx..n_ctx + labels.len()],
        labels.as_slice()
    );

    // The planner measures what preparation builds.
    let lengths = crate::measured_lengths(&backend, &path, crate::DataFormat::ChatJsonl).unwrap();
    assert_eq!(lengths[1] as usize, stream.tokens.len());
}

#[test]
fn the_framing_is_the_generation_prompt_not_the_rendered_turn() {
    let backend = TemplateBackend {
        last_turn_prefix: "<think></think>",
        ..Default::default()
    };
    let stream = stream(&backend, &one_call("")).unwrap();
    let prefix = bytes("<think></think>");
    assert!(
        !stream
            .tokens
            .windows(prefix.len())
            .any(|window| window == prefix),
        "a rollout opens the last turn on the generation prompt, which writes no prefix"
    );
    assert_eq!(
        stream,
        self::stream(&TemplateBackend::default(), &one_call("")).unwrap()
    );
}

#[test]
fn a_template_that_rewrites_committed_framing_is_refused_as_a_rollout_refuses_it() {
    let backend = TemplateBackend {
        historic_opener: "<model>",
        ..Default::default()
    };
    let error = stream(&backend, &one_call("")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("rewrites the framing before assistant turn 0"),
        "{error}"
    );
}
