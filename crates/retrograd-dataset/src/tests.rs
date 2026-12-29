//! Tests of the crate-root modules: format inference, record validation, JSONL
//! reading and row preparation.

use std::path::Path;

use retrograd_core::{Error, Result};

use super::*;
use crate::jsonl::read_text;

struct FakeBackend;

impl DatasetBackend for FakeBackend {
    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        Ok(text.bytes().map(i32::from).collect())
    }

    fn eos_token(&self) -> Result<i32> {
        Ok(0)
    }

    fn format_chat(&self, messages: &[(&str, &str)], add_assistant: bool) -> Result<String> {
        let mut formatted = String::new();
        for (role, content) in messages {
            formatted.push('<');
            formatted.push_str(role);
            formatted.push('>');
            formatted.push_str(content);
        }
        if add_assistant {
            formatted.push_str("<assistant>");
        }
        Ok(formatted)
    }
}

fn example(messages: &[(&str, &str)]) -> ChatExample {
    ChatExample {
        messages: messages
            .iter()
            .map(|(role, content)| ChatMessage::text(*role, *content))
            .collect(),
        ..ChatExample::default()
    }
}

fn temp_file(name: &str, source: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    temp_file_ext(name, "jsonl", source)
}

fn temp_file_ext(
    name: &str,
    extension: &str,
    source: &str,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("retrograd-dataset-{name}-"))
        .tempdir()
        .expect("create the scratch directory");
    let path = dir.path().join(format!("{name}.{extension}"));
    std::fs::write(&path, source).unwrap();
    (dir, path)
}

#[test]
fn infers_jsonl_and_text_formats_from_a_known_extension() {
    // A known extension never touches the filesystem, so a nonexistent path
    // is fine here.
    assert_eq!(
        DataFormat::infer(Path::new("data.jsonl")).unwrap(),
        DataFormat::ChatJsonl
    );
    assert_eq!(
        DataFormat::infer(Path::new("data.JSON")).unwrap(),
        DataFormat::ChatJsonl
    );
    assert_eq!(
        DataFormat::infer(Path::new("data.txt")).unwrap(),
        DataFormat::Text
    );
    assert_eq!(
        DataFormat::infer(Path::new("data.md")).unwrap(),
        DataFormat::Text
    );
}

#[test]
fn an_unknown_extension_falls_back_to_sniffing_the_first_line() {
    let (_tmp, jsonish) = temp_file_ext("sniff-jsonish", "dat", "{\"messages\":[]}\n");
    assert_eq!(DataFormat::infer(&jsonish).unwrap(), DataFormat::ChatJsonl);

    // Blank leading lines are skipped before the sniff.
    let (_tmp, blank_then_json) = temp_file_ext("sniff-blank", "dat", "\n\n{\"messages\":[]}\n");
    assert_eq!(
        DataFormat::infer(&blank_then_json).unwrap(),
        DataFormat::ChatJsonl
    );
}

#[test]
fn an_unrecognized_extension_and_content_is_refused_rather_than_guessed_as_text() {
    // An unrecognized `.csv` must not be silently treated as raw text
    let (_tmp, csv) = temp_file_ext("sniff-csv", "csv", "id,label\n1,a\n2,b\n");
    let error = DataFormat::infer(&csv).unwrap_err();
    assert!(error.to_string().contains("could not determine"), "{error}");

    let (_tmp, empty) = temp_file_ext("sniff-empty", "dat", "");
    let error = DataFormat::infer(&empty).unwrap_err();
    assert!(error.to_string().contains("could not determine"), "{error}");
}

#[test]
fn read_text_reports_missing_files_as_io_errors() {
    let tmp = tempfile::tempdir().expect("create temp dir");
    let path = tmp.path().join("retrograd-does-not-exist-xyz.txt");
    assert!(matches!(
        read_text(&path),
        Err(retrograd_core::Error::Io(_))
    ));
}

#[test]
fn text_preparation_builds_overlapping_next_token_rows() {
    let prepared = prepare_text(&FakeBackend, "abcdefgh", 4).unwrap();
    assert_eq!(prepared.n_ctx, 4);
    assert_eq!(prepared.examples, 2);
    assert_eq!(prepared.supervised_tokens, 8);
    assert_eq!(
        prepared.tokens,
        b"abcdcdef"
            .iter()
            .map(|&b| i32::from(b))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        prepared.labels,
        b"bcdedefg"
            .iter()
            .map(|&b| i32::from(b))
            .collect::<Vec<_>>()
    );
    assert_eq!(prepared.rows(), 2);
    assert!(!prepared.is_empty());
}

#[test]
fn text_preparation_rejects_a_dataset_without_one_full_target_row() {
    let error = prepare_text(&FakeBackend, "abcd", 4).unwrap_err();
    assert!(error.to_string().contains("requires more than 4 tokens"));

    let error = prepare_text(&FakeBackend, "", 0).unwrap_err();
    assert!(error.to_string().contains("requires more than 0 tokens"));
}

#[test]
fn conversation_masks_everything_except_assistant_content() {
    let (tokens, labels) = prepare_conversation(
        &FakeBackend,
        &example(&[("system", "S"), ("user", "Q"), ("assistant", "A")]),
        64,
    )
    .unwrap();
    let supervised = labels
        .iter()
        .enumerate()
        .filter(|(_, label)| **label != IGNORE_LABEL)
        .collect::<Vec<_>>();
    assert_eq!(supervised.len(), 1);
    let (position, label) = supervised[0];
    assert_eq!(*label, i32::from(b'A'));
    assert_eq!(
        position,
        tokens.len() - 1,
        "the last input predicts the final A token"
    );
}

/// The plain path is untouched by tool records: the tokens and labels of a
/// plain conversation are pinned to what it produced before they existed.
#[test]
fn a_plain_record_prepares_to_the_same_row_as_before() {
    let (tokens, labels) = prepare_conversation(
        &FakeBackend,
        &example(&[
            ("user", "Q"),
            ("assistant", "A"),
            ("user", "R"),
            ("assistant", "B"),
        ]),
        64,
    )
    .unwrap();
    let text = |text: &str| text.bytes().map(i32::from).collect::<Vec<_>>();
    assert_eq!(tokens, text("<user>Q<assistant>A<user>R<assistant>"));
    let mut expected = vec![IGNORE_LABEL; tokens.len()];
    expected[b"<user>Q<assistant>".len() - 1] = i32::from(b'A');
    expected[tokens.len() - 1] = i32::from(b'B');
    assert_eq!(labels, expected);
}

#[test]
fn record_validation_is_matchable_not_just_printable() {
    assert_eq!(
        example(&[("function", "x")]).validate().unwrap_err(),
        ChatExampleError::UnknownRole {
            role: "function".to_string()
        }
    );
    assert_eq!(
        example(&[]).validate().unwrap_err(),
        ChatExampleError::NoMessages
    );
    // The facade keeps the sentence, and `?` at the SFT boundary propagates
    // it without rebuilding it by hand.
    assert_eq!(
        Error::from(ChatExampleError::EmptyContent).to_string(),
        "invalid argument: message content must not be empty"
    );
}

#[test]
fn conversation_validation_rejects_invalid_records() {
    let cases = [
        (example(&[]), "messages must not be empty"),
        (
            example(&[("function", "x"), ("assistant", "a")]),
            "unknown role",
        ),
        (
            example(&[("user", ""), ("assistant", "a")]),
            "content must not be empty",
        ),
        (example(&[("user", "question")]), "assistant response"),
    ];
    for (example, expected) in cases {
        let error = prepare_conversation(&FakeBackend, &example, 128).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }

    let error = prepare_conversation(
        &FakeBackend,
        &example(&[("user", "question"), ("assistant", "answer")]),
        4,
    )
    .unwrap_err();
    assert!(error.to_string().contains("exceeding ctx=4"), "{error}");
}

#[test]
fn measured_lengths_counts_the_tokens_of_each_full_conversation() {
    let (_tmp, path) = temp_file(
        "measured",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"A\"}]}\n\
         {\"messages\":[{\"role\":\"user\",\"content\":\"longer question\"},{\"role\":\"assistant\",\"content\":\"a longer answer\"}]}\n",
    );
    let lengths = measured_lengths(&FakeBackend, &path, DataFormat::ChatJsonl).unwrap();
    assert_eq!(lengths.len(), 2);
    assert!(lengths[1] > lengths[0], "{lengths:?}");
    // Matches what `prepare_conversation` would tokenize as `full_tokens`.
    let full = FakeBackend
        .format_chat(&[("user", "Q"), ("assistant", "A")], false)
        .unwrap();
    assert_eq!(
        lengths[0] as usize,
        FakeBackend.tokenize_text(&full).unwrap().len()
    );
}

#[test]
fn measured_lengths_of_a_text_corpus_is_the_whole_file() {
    let (_tmp, path) = temp_file_ext("measured-text", "txt", "some plain text corpus");
    let lengths = measured_lengths(&FakeBackend, &path, DataFormat::Text).unwrap();
    assert_eq!(lengths.len(), 1);
    assert_eq!(
        lengths[0] as usize,
        FakeBackend
            .tokenize_text("some plain text corpus")
            .unwrap()
            .len()
    );
}

#[test]
fn jsonl_preparation_pads_rows_and_reports_line_numbers() {
    let (_tmp, path) = temp_file(
        "valid",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"A\"}]}\n",
    );
    let prepared = prepare_chat_jsonl(&FakeBackend, &path, 32).unwrap();
    assert_eq!(prepared.examples, 1);
    assert_eq!(prepared.tokens.len(), 32);
    assert_eq!(prepared.labels.len(), 32);
    assert_eq!(prepared.supervised_tokens, 1);
    assert_eq!(prepared.tokens.last(), Some(&0));
    assert_eq!(prepared.labels.last(), Some(&IGNORE_LABEL));

    let (_tmp, path) = temp_file("invalid", "{}\n");
    let error = prepare_chat_jsonl(&FakeBackend, &path, 32).unwrap_err();
    assert!(error.to_string().contains(":1:"), "{error}");

    let (_tmp, path) = temp_file(
        "blank",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"A\"}]}\n\n",
    );
    let error = prepare_chat_jsonl(&FakeBackend, &path, 32).unwrap_err();
    assert!(
        error.to_string().contains(":2: empty JSONL record"),
        "{error}"
    );
}

#[test]
fn jsonl_reader_rejects_empty_files_and_preserves_record_line_numbers() {
    let (_tmp, empty) = temp_file("empty", "");
    let error = read_chat_jsonl(&empty).unwrap_err();
    assert!(error.to_string().contains("contains no JSONL records"));

    let (_tmp, path) = temp_file(
        "lines",
        "\n{\"messages\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"assistant\",\"content\":\"A\"}]}\n",
    );
    let error = read_chat_jsonl(&path).unwrap_err();
    assert!(error.to_string().contains(":1: empty JSONL record"));
}

#[test]
fn chat_jsonl_supports_multiple_conversations_and_unicode_content() {
    let (_tmp, path) = temp_file(
        "unicode",
        "{\"messages\":[{\"role\":\"system\",\"content\":\"Answer in English\"},{\"role\":\"user\",\"content\":\"🌍\"},{\"role\":\"assistant\",\"content\":\"Hello\"}]}\n{\"messages\":[{\"role\":\"user\",\"content\":\"Q2\"},{\"role\":\"assistant\",\"content\":\"A2\"}]}\n",
    );
    let prepared = prepare_chat_jsonl(&FakeBackend, &path, 128).unwrap();
    assert_eq!(prepared.examples, 2);
    assert_eq!(prepared.tokens.len(), 256);
    assert_eq!(prepared.labels.len(), 256);
    assert_eq!(prepared.supervised_tokens, 7);
    assert!(
        prepared.labels[..128]
            .iter()
            .any(|&label| label != IGNORE_LABEL)
    );
    assert!(
        prepared.labels[128..]
            .iter()
            .any(|&label| label != IGNORE_LABEL)
    );
}

#[test]
fn chat_jsonl_rejects_unknown_fields_and_empty_text() {
    let (_tmp, path) = temp_file("unknown-field", "{\"messages\":[],\"extra\":true}\n");
    let error = read_chat_jsonl(&path).unwrap_err();
    assert!(error.to_string().contains(":1: invalid JSON:"));
    assert!(error.to_string().contains("extra"));

    let (_tmp, path) = temp_file(
        "empty-content",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"\"},{\"role\":\"assistant\",\"content\":\"a\"}]}\n",
    );
    let error = prepare_chat_jsonl(&FakeBackend, &path, 32).unwrap_err();
    assert!(error.to_string().contains("content must not be empty"));
}

#[test]
fn validate_chat_jsonl_collects_every_problem_instead_of_stopping_at_the_first() {
    let mut source = String::new();
    for _ in 0..3 {
        source.push_str("not json\n");
    }
    source.push_str("{\"messages\":[{\"role\":\"function\",\"content\":\"x\"}]}\n");
    source.push_str(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"}]}\n",
    );
    let (_tmp, path) = temp_file("collect", &source);

    let errors = validate_chat_jsonl(&path).unwrap().errors;
    assert_eq!(
        errors.len(),
        4,
        "3 malformed lines + 1 unknown role: {errors:?}"
    );
    assert_eq!(errors[0].line, 1);
    assert_eq!(errors[0].kind, RecordErrorKind::InvalidJson);
    assert_eq!(errors[3].line, 4);
    assert_eq!(errors[3].kind, RecordErrorKind::InvalidValue);
    assert!(errors[3].message.contains("unknown role"));
    // The one valid record on line 5 raises nothing.
    assert!(errors.iter().all(|error| error.line != 5));
}

#[test]
fn validate_chat_jsonl_does_not_require_an_assistant_turn() {
    // `read_chat_jsonl` also serves the rollout prompt reader
    // (`retrograd-training`), whose records are exactly a user turn with no
    // assistant response yet.
    let (_tmp, path) = temp_file(
        "prompt-only",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a prompt with no answer\"}]}\n",
    );
    assert!(validate_chat_jsonl(&path).unwrap().is_valid());
}

#[test]
fn validate_chat_jsonl_flags_implausible_turn_order() {
    let (_tmp, path) = temp_file(
        "alternation",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"},{\"role\":\"assistant\",\"content\":\"c\"}]}\n",
    );
    let errors = validate_chat_jsonl(&path).unwrap().errors;
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].kind, RecordErrorKind::InvalidValue);
    assert!(errors[0].message.contains("alternate"), "{:?}", errors[0]);

    // A system message anywhere does not count against alternation.
    let (_tmp, path) = temp_file(
        "alternation-system",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"assistant\",\"content\":\"c\"}]}\n",
    );
    assert!(validate_chat_jsonl(&path).unwrap().is_valid());
}

#[test]
fn a_tool_record_may_open_on_two_user_turns_and_a_plain_one_may_not() {
    let (_tmp, path) = temp_file(
        "alternation-tools",
        "{\"tools\":[{\"name\":\"run\"}],\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"},{\"role\":\"assistant\",\"content\":\"c\"}]}\n\
         {\"tools\":[{\"name\":\"run\"}],\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"},{\"role\":\"assistant\",\"content\":\"c\"}]}\n\
         {\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"},{\"role\":\"assistant\",\"content\":\"c\"}]}\n",
    );
    let errors = validate_chat_jsonl(&path).unwrap().errors;
    assert_eq!(
        errors.iter().map(|error| error.line).collect::<Vec<_>>(),
        [2, 3],
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .all(|error| error.message.contains("alternate"))
    );
}

#[test]
fn a_tool_record_is_refused_on_its_line_as_an_invalid_value() {
    let (_tmp, path) = temp_file(
        "tool-without-call",
        "{\"tools\":[{\"name\":\"run\"}],\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"tool\",\"content\":\"b\"},{\"role\":\"assistant\",\"content\":\"c\"}]}\n",
    );
    let errors = validate_chat_jsonl(&path).unwrap().errors;
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].kind, RecordErrorKind::InvalidValue);
    assert_eq!(
        errors[0].message,
        ChatExampleError::ToolWithoutCall.to_string()
    );
}

#[test]
fn a_record_reads_and_writes_back_to_the_same_json() {
    for line in [
        r#"{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}],"rubric":"r"}"#,
        r#"{"tools":[{"type":"function","function":{"name":"run","description":"d","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"run","arguments":{"cmd":"ls"}}}]},{"role":"tool","content":"","tool_call_id":"a","is_error":true},{"role":"assistant","content":"<x>","raw":true}],"metadata":{"reward":1.0}}"#,
    ] {
        let example: ChatExample = serde_json::from_str(line).unwrap();
        example.validate().unwrap();
        assert_eq!(
            serde_json::to_value(&example).unwrap(),
            serde_json::from_str::<serde_json::Value>(line).unwrap()
        );
    }
}

#[test]
fn validate_chat_jsonl_refuses_an_empty_file() {
    let (_tmp, path) = temp_file("validate-empty", "");
    let error = validate_chat_jsonl(&path).unwrap_err();
    assert!(error.to_string().contains("contains no JSONL records"));
}

#[test]
fn validate_chat_jsonl_counts_past_the_diagnostic_cap() {
    let mut source = "not json\r\n".repeat(MAX_COLLECTED_RECORD_ERRORS - 1);
    source.push_str("\r\nnot json");
    let (_tmp, path) = temp_file("validation-cap", &source);
    let validation = validate_chat_jsonl(&path).unwrap();

    assert_eq!(validation.total, MAX_COLLECTED_RECORD_ERRORS + 1);
    assert_eq!(validation.errors.len(), MAX_COLLECTED_RECORD_ERRORS);
    let last = validation.errors.last().unwrap();
    assert_eq!(last.line, MAX_COLLECTED_RECORD_ERRORS);
    assert_eq!(last.kind, RecordErrorKind::EmptyRecord);
}

#[test]
fn validate_chat_jsonl_reports_invalid_utf8_as_an_io_error() {
    let (_tmp, path) = temp_file("validation-encoding", "");
    std::fs::write(&path, b"not json\n\xff").unwrap();
    assert!(matches!(
        validate_chat_jsonl(&path),
        Err(retrograd_core::Error::Io(error)) if error.kind() == std::io::ErrorKind::InvalidData
    ));
}
