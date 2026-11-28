use super::super::prompts::*;
use super::temp_prompts;

#[test]
fn prompt_reader_accepts_strict_non_empty_jsonl() {
    let (_tmp, path) = temp_prompts(
        "valid",
        concat!(
            "{\"messages\":[{\"role\":\"system\",\"content\":\"concise\"},{\"role\":\"user\",\"content\":\"first\"}]}\n",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"second\"}]}\n"
        ),
    );
    let prompts = read_prompts(&path).unwrap();
    assert_eq!(
        prompts.iter().map(Prompt::reward_text).collect::<Vec<_>>(),
        ["first", "second"]
    );
}

#[test]
fn eval_prompt_reader_detaches_the_assistant_reference() {
    let (_tmp, path) = temp_prompts(
        "eval-reference",
        "{\"messages\":[{\"role\":\"system\",\"content\":\"concise\"},{\"role\":\"user\",\"content\":\"2+2\"},{\"role\":\"assistant\",\"content\":\"4\"}]}\n",
    );
    let prompts = read_eval_prompts(&path).unwrap();
    assert_eq!(prompts.len(), 1);
    assert_eq!(prompts[0].reward_text(), "2+2");
    assert_eq!(prompts[0].reference(), Some("4"));
    assert_eq!(prompts[0].conversation.messages.len(), 2);
    assert_eq!(
        prompts[0].conversation.messages.last().unwrap().role,
        "user"
    );
}
#[test]
fn prompt_reader_reports_record_level_errors() {
    for (name, source, expected) in [
        ("empty-file", "", "contains no JSONL records"),
        (
            "blank-line",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}]}\n\n",
            ":2: empty JSONL record",
        ),
        (
            "empty-prompt",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"\"}]}\n",
            ":1: message content must not be empty",
        ),
        (
            "unknown-field",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"extra\":1}\n",
            ":1: invalid JSON",
        ),
        (
            "assistant-last",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"ok\"},{\"role\":\"assistant\",\"content\":\"done\"}]}\n",
            ":1: prompt messages must end with a user message",
        ),
        (
            "tool-record",
            "{\"tools\":[{\"name\":\"run\"}],\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}]}\n",
            ":1: tool records are SFT data; agentic prompts are scenarios (agent_grpo)",
        ),
    ] {
        let (_tmp, path) = temp_prompts(name, source);
        let error = read_prompts(&path).unwrap_err();
        assert!(error.to_string().contains(expected), "{name}: {error}");
    }
}
