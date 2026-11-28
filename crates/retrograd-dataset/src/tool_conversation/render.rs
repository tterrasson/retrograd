use std::collections::HashMap;
use std::rc::Rc;

use retrograd_core::{Error, Result};
use serde_json::{Value, json};

use super::stream::{ToolRenderError, ToolStream};
use super::validate::resolve_calls;
use crate::chat_template::{
    Framing, ParsedCalls, TemplateCall, TemplateMessage, TemplateTool, ToolRenderingKind,
    TurnPieces, TurnSentinels, decide_rendering, decode_parsed_assistant, hermes_call_text,
    inject_tool_instructions, observation_text, parse_hermes, prompt_tool_instructions,
    split_turns, template_messages, template_messages_revealing, template_tools,
};
use crate::turn_check::{SampledTurn, TurnCheck, TurnReading, moved_piece, verify_turn};
use crate::{ChatExample, ChatMessage, DatasetBackend};

/// How one catalog is rendered, decided once for every record that offers it:
/// deriving a parser from the template is not free, and a dataset usually has a
/// single catalog.
struct Rendering {
    kind: ToolRenderingKind,
    /// The catalog handed to the template, under native rendering only.
    tools_json: Option<String>,
    parser: Option<String>,
    /// The catalog written into the system turn, under prompt rendering only.
    instructions: Option<String>,
}

/// Renders tool records into [`ToolStream`]s, caching the rendering decision
/// per catalog for as long as it lives - one dataset.
pub struct ToolConversationRenderer<'b, B: DatasetBackend + ?Sized> {
    backend: &'b B,
    renderings: HashMap<String, Rc<Rendering>>,
}

impl<'b, B: DatasetBackend + ?Sized> ToolConversationRenderer<'b, B> {
    pub fn new(backend: &'b B) -> Self {
        Self {
            backend,
            renderings: HashMap::new(),
        }
    }

    /// The same decision the rollout takes for the same catalog: native when the
    /// template renders tools and yields a parser for them, the prompt-described
    /// convention otherwise.
    fn rendering(&mut self, tools: &[TemplateTool]) -> Result<Rc<Rendering>> {
        if tools.is_empty() {
            return Ok(Rc::new(Rendering {
                kind: ToolRenderingKind::None,
                tools_json: None,
                parser: None,
                instructions: None,
            }));
        }
        let tools_json = template_tools(tools).map_err(ToolRenderError::from)?;
        if let Some(rendering) = self.renderings.get(&tools_json) {
            return Ok(rendering.clone());
        }
        let native = self.backend.chat_template_supports_tools()?;
        let parser = match native {
            true => self.backend.tool_call_parser(&tools_json)?,
            false => None,
        };
        let rendering = Rc::new(
            match decide_rendering(tools.len(), native, parser.is_some()) {
                ToolRenderingKind::Native => Rendering {
                    kind: ToolRenderingKind::Native,
                    tools_json: Some(tools_json.clone()),
                    parser,
                    instructions: None,
                },
                kind => Rendering {
                    kind,
                    tools_json: None,
                    parser: None,
                    instructions: Some(
                        prompt_tool_instructions(tools).map_err(ToolRenderError::from)?,
                    ),
                },
            },
        );
        self.renderings.insert(tools_json, rendering.clone());
        Ok(rendering)
    }

    /// The token stream a rollout of this conversation would have produced.
    pub fn stream(&mut self, example: &ChatExample) -> Result<ToolStream> {
        example.validate()?;
        let assistants = example
            .messages
            .iter()
            .enumerate()
            .filter(|(_, message)| message.role == "assistant")
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        if assistants.is_empty() {
            return Err(Error::invalid(
                "messages must contain an assistant response",
            ));
        }
        if example
            .messages
            .iter()
            .rev()
            .find(|message| message.role != "tool")
            .is_some_and(|message| message.role != "assistant")
        {
            return Err(ToolRenderError::EndsWithoutAssistant.into());
        }
        let rendering = self.rendering(&example.tools)?;
        let (calls, answers) = resolve_calls(example);
        // A raw turn's reasoning is whatever its parser reads out of it, which
        // is what a rollout that sampled the same text hands the template.
        let raw_reasoning = example
            .messages
            .iter()
            .map(|message| match message.raw {
                true => self
                    .read_back(&rendering, &message.content)
                    .ok()
                    .map(|parsed| parsed.reasoning.trim().to_owned()),
                false => None,
            })
            .collect::<Vec<_>>();

        let mut messages = example
            .messages
            .iter()
            .zip(&raw_reasoning)
            .enumerate()
            .map(
                |(index, (message, raw_reasoning))| match message.role.as_str() {
                    "tool" => {
                        let id = answers[index]
                            .as_deref()
                            .expect("validated: every observation answers a call");
                        TemplateMessage {
                            role: "tool",
                            content: observation_text(
                                rendering.kind,
                                id,
                                &message.content,
                                message.is_error,
                            )
                            .into(),
                            tool_call_id: Some(id),
                            tool_calls: &[],
                            reasoning: None,
                        }
                    }
                    role => TemplateMessage {
                        tool_calls: &calls[index],
                        reasoning: raw_reasoning
                            .as_deref()
                            .or(message.reasoning_content.as_deref()),
                        ..TemplateMessage::text(role, message.content.as_str())
                    },
                },
            )
            .collect::<Vec<_>>();
        if let Some(instructions) = &rendering.instructions {
            inject_tool_instructions(&mut messages, instructions);
        }

        let tools_json = rendering.tools_json.as_deref();
        // Positions among the messages the template is handed, which the
        // prompt catalog may have opened with a system turn of its own.
        let turn_positions = messages
            .iter()
            .enumerate()
            .filter(|(_, message)| message.role == "assistant")
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        // The whole conversation, every turn a sentinel: what a structured turn
        // is cut out of, the last turn's framing, and where its closer is read.
        let (json, sentinels) = template_messages(&messages).map_err(ToolRenderError::from)?;
        let rendered = self
            .backend
            .format_chat_messages(&json, tools_json, false)?;
        let finished = split_turns(&rendered, &sentinels).map_err(ToolRenderError::from)?;

        // The framing a rollout commits before each turn - its generation
        // prompt - and each turn's text, checked the way the rollout checks it
        // the first time the conversation is rendered past it.
        let mut committed: Vec<String> = Vec::with_capacity(assistants.len());
        let mut checked: Vec<TurnPieces> = Vec::with_capacity(assistants.len());
        let mut turns = Vec::with_capacity(assistants.len());
        let source = TurnSource {
            rendering: &rendering,
            messages: &messages,
            hidden: &rendered,
            sentinels: &sentinels,
        };
        for (turn, &position) in turn_positions.iter().enumerate() {
            let framing = self.framing(&messages[..position], tools_json)?;
            if let Some((at, part, gap)) = moved_piece(&checked, &framing.turns) {
                return Err(ToolRenderError::RewrittenTurn {
                    turn: at,
                    part,
                    gap,
                }
                .into());
            }
            if let Some(previous) = turn.checked_sub(1) {
                let pieces = framing.turns[previous].clone();
                let index = assistants[previous];
                let text = self.turn_text(
                    &source,
                    previous,
                    &example.messages[index],
                    &calls[index],
                    &committed[previous],
                    &pieces,
                )?;
                self.check_turn(&rendering, previous, &committed[previous], &text, &pieces)?;
                checked.push(pieces);
                turns.push(text);
            }
            committed.push(framing.tail);
        }
        // The last turn is never rendered past by a rollout: its framing is
        // the finished conversation's, and nothing checks it.
        let last = assistants.len() - 1;
        turns.push(self.turn_text(
            &source,
            last,
            &example.messages[assistants[last]],
            &calls[assistants[last]],
            &committed[last],
            &finished.turns[last],
        )?);

        let eos = self.backend.eos_token()?;
        let mut tokens = self.backend.tokenize_text(&committed[0])?;
        let mut train_mask = vec![false; tokens.len()];
        for (turn, text) in turns.iter().enumerate() {
            let sampled = self.backend.tokenize_fragment(text)?;
            train_mask.resize(train_mask.len() + sampled.len(), true);
            tokens.extend(sampled);
            // The policy stops on an end-of-generation token. When the template
            // opens the next piece by closing the turn with one, that token is
            // the one the policy sampled and is trained; otherwise the policy
            // still had to stop, on the model's own end of sequence, and the
            // template's closer is framing.
            let next = self
                .backend
                .tokenize_fragment(committed.get(turn + 1).unwrap_or(&finished.tail))?;
            let framing = match next.first() {
                Some(&closer) if self.backend.is_eog_token(closer)? => {
                    tokens.push(closer);
                    &next[1..]
                }
                _ => {
                    tokens.push(eos);
                    &next[..]
                }
            };
            train_mask.push(true);
            // A rollout ends on the last sampled turn; what the template writes
            // after it is never part of the stream.
            if turn + 1 < turns.len() {
                tokens.extend_from_slice(framing);
                train_mask.resize(tokens.len(), false);
            }
        }
        Ok(ToolStream { tokens, train_mask })
    }

    /// The conversation up to an assistant turn, rendered the way a rollout
    /// renders it: with the generation prompt, every earlier turn a sentinel.
    ///
    /// Rendering the finished conversation once would not do. A template is
    /// free to write a turn it is handed differently from the prompt it opens a
    /// generation with - Qwen3 puts an empty `<think>` block before the last
    /// assistant turn of a conversation, and no generation prompt writes one -
    /// and the rollout only ever sees the second.
    fn framing(
        &self,
        messages: &[TemplateMessage<'_>],
        tools_json: Option<&str>,
    ) -> Result<Framing> {
        let (json, sentinels) = template_messages(messages).map_err(ToolRenderError::from)?;
        let rendered = self.backend.format_chat_messages(&json, tools_json, true)?;
        Ok(split_turns(&rendered, &sentinels).map_err(ToolRenderError::from)?)
    }

    /// The text one assistant turn is trained as, checked to read back as the
    /// record declares it.
    ///
    /// `committed` is the generation prompt the turn follows and `pieces` what
    /// the template writes around it in the history. A structured turn that
    /// reasons is written by the template from its reasoning sentinel on, and
    /// opened with what the history writes before its reasoning beyond that
    /// prompt: the tag a model opens its block with, when the prompt leaves
    /// that to it.
    fn turn_text(
        &self,
        source: &TurnSource<'_, '_>,
        turn: usize,
        message: &ChatMessage,
        declared: &[TemplateCall],
        committed: &str,
        pieces: &TurnPieces,
    ) -> Result<String> {
        let rendering = source.rendering;
        // A turn that reasons is what the template writes for it, calls or
        // not: its content alone would drop the reasoning from the stream.
        let reasoning = message
            .reasoning_content
            .as_deref()
            .filter(|reasoning| !reasoning.is_empty());
        let text = match (message.raw, declared.is_empty(), rendering.kind) {
            (true, _, _) => message.content.clone(),
            (false, true, _) if reasoning.is_none() => message.content.clone(),
            (false, false, ToolRenderingKind::Native) | (false, true, _) => {
                let revealed = template_messages_revealing(source.messages, turn)
                    .map_err(ToolRenderError::from)?;
                let whole = self.backend.format_chat_messages(
                    &revealed,
                    rendering.tools_json.as_deref(),
                    false,
                )?;
                let written = local_turn(source.hidden, &whole, &source.sentinels[turn])
                    .ok_or(ToolRenderError::NonLocalTurn { turn })?;
                let opening = match reasoning {
                    Some(_) => pieces.pre.strip_prefix(committed).unwrap_or_default(),
                    None => "",
                };
                format!("{opening}{written}")
            }
            (false, false, _) => {
                let calls = hermes_call_text(declared).map_err(ToolRenderError::from)?;
                match message.content.is_empty() {
                    true => calls,
                    false => format!("{}\n{calls}", message.content),
                }
            }
        };
        // Prose that already holds calls would teach every call twice.
        if !message.raw && !declared.is_empty() && !message.content.is_empty() {
            let prose = self.read_back(rendering, &message.content);
            if prose.is_ok_and(|parsed| !parsed.calls.is_empty() || !parsed.errors.is_empty()) {
                return Err(ToolRenderError::CallsGivenTwice { turn }.into());
            }
        }
        // Only a reasoning the record declares: a structured turn may still
        // carry its reasoning inline, in its content, as a raw one does.
        self.check_read_back(rendering, turn, &text, declared, reasoning)?;
        Ok(text)
    }

    /// The check a rollout runs on a turn the first time the conversation is
    /// rendered past it, on the text it would have sampled.
    fn check_turn(
        &self,
        rendering: &Rendering,
        turn: usize,
        committed: &str,
        text: &str,
        pieces: &TurnPieces,
    ) -> Result<()> {
        let reading = |text: &str| match self.read_back(rendering, text) {
            Ok(parsed) => TurnReading::from(parsed),
            Err(_) => TurnReading {
                content: text.trim().to_owned(),
                calls: true,
                ..Default::default()
            },
        };
        let sampled = reading(text);
        let read: Option<&dyn Fn(&str) -> TurnReading> = match rendering.kind {
            ToolRenderingKind::Native => Some(&reading),
            ToolRenderingKind::Prompt | ToolRenderingKind::None => None,
        };
        let check = verify_turn(
            committed,
            &SampledTurn {
                text,
                reasoning: &sampled.reasoning,
                content: &sampled.content,
            },
            pieces,
            read,
        );
        match check {
            TurnCheck::Exact | TurnCheck::Normalized(_) => Ok(()),
            TurnCheck::Rewritten { part, gap } => {
                Err(ToolRenderError::RewrittenTurn { turn, part, gap }.into())
            }
        }
    }

    /// Reads an assistant turn back with the parser its rendering pairs with,
    /// or says why the reading itself failed.
    fn read_back(
        &self,
        rendering: &Rendering,
        text: &str,
    ) -> std::result::Result<ParsedCalls, String> {
        match (rendering.kind, &rendering.parser) {
            (ToolRenderingKind::Native, Some(parser)) => {
                let document = self
                    .backend
                    .parse_assistant(parser, text)
                    .map_err(|error| error.to_string())?;
                decode_parsed_assistant(&document).map_err(|error| error.to_string())
            }
            (ToolRenderingKind::Prompt, _) => Ok(parse_hermes(text)),
            _ => Ok(ParsedCalls {
                content: text.to_owned(),
                ..Default::default()
            }),
        }
    }

    /// What a turn teaches is what a rollout will read: the same calls, in the
    /// same order, with the same arguments, nothing that fails to parse - and,
    /// for a structured turn, the reasoning it declares, none when it declares
    /// none.
    fn check_read_back(
        &self,
        rendering: &Rendering,
        turn: usize,
        text: &str,
        declared: &[TemplateCall],
        reasoning: Option<&str>,
    ) -> Result<()> {
        let parsed = self.read_back(rendering, text);
        let matches = parsed.as_ref().is_ok_and(|parsed| {
            parsed.errors.is_empty()
                && parsed.calls.len() == declared.len()
                && parsed.calls.iter().zip(declared).all(|(parsed, declared)| {
                    parsed.name == declared.name && parsed.arguments == declared.arguments
                })
        });
        if let (Ok(parsed), Some(reasoning)) = (&parsed, reasoning)
            && parsed.reasoning.trim() != reasoning.trim()
        {
            return Err(ToolRenderError::ReasoningDoesNotRoundTrip {
                turn,
                expected: reasoning.trim().to_owned(),
                parsed: parsed.reasoning.trim().to_owned(),
            }
            .into());
        }
        if matches {
            return Ok(());
        }
        let parsed = match parsed {
            Ok(parsed) => {
                let mut text = calls_text(&parsed.calls);
                for (index, error) in &parsed.errors {
                    text.push_str(&format!("; call {index}: {error}"));
                }
                text
            }
            Err(error) => error,
        };
        Err(ToolRenderError::CallsDoNotRoundTrip {
            turn,
            expected: calls_text(declared),
            parsed,
        }
        .into())
    }
}

/// What a structured turn's text is cut out of: the conversation as the
/// template is handed it, its all-sentinel rendering, and each turn's
/// sentinels in it.
struct TurnSource<'m, 'a> {
    rendering: &'m Rendering,
    messages: &'m [TemplateMessage<'a>],
    hidden: &'m str,
    sentinels: &'m [TurnSentinels],
}

fn calls_text(calls: &[TemplateCall]) -> String {
    Value::Array(
        calls
            .iter()
            .map(|call| json!({"name": call.name, "arguments": call.arguments}))
            .collect(),
    )
    .to_string()
}

/// What `whole` - `hidden` with one turn rendered for real - has in place of
/// that turn's sentinels and what the template wrote between them, when the
/// rest of the text is untouched.
fn local_turn<'w>(hidden: &str, whole: &'w str, sentinels: &TurnSentinels) -> Option<&'w str> {
    let first = sentinels.reasoning.as_deref().unwrap_or(&sentinels.content);
    let start = hidden.find(first)?;
    let end = hidden.find(&sentinels.content)? + sentinels.content.len();
    let (before, after) = (&hidden[..start], &hidden[end..]);
    (whole.len() >= before.len() + after.len()
        && whole.starts_with(before)
        && whole.ends_with(after))
    .then(|| &whole[before.len()..whole.len() - after.len()])
}
