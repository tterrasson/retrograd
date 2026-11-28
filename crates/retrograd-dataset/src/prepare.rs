//! Packing a dataset into the fixed-size training rows the runtime consumes:
//! overlapping windows for text, one assistant-masked row per conversation.

use std::path::Path;

use retrograd_core::{Error, Result};

use crate::backend::DatasetBackend;
use crate::example::ChatExample;
use crate::format::DataFormat;
use crate::jsonl::{dataset_error, read_chat_jsonl, read_text};
use crate::tool_conversation::ToolConversationRenderer;

pub const IGNORE_LABEL: i32 = -1;

/// Fixed-size training rows ready for the runtime: `tokens` and `labels` are
/// both `examples * n_ctx` long, row-major, with `labels[i]` the target for
/// `tokens[i]` and [`IGNORE_LABEL`] marking positions that carry no loss.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedDataset {
    pub n_ctx: usize,
    pub tokens: Vec<i32>,
    pub labels: Vec<i32>,
    pub examples: usize,
    /// Count of label positions that are not [`IGNORE_LABEL`], i.e. the
    /// denominator of the mean training loss.
    pub supervised_tokens: usize,
}

impl PreparedDataset {
    pub fn rows(&self) -> usize {
        self.examples
    }

    pub fn is_empty(&self) -> bool {
        self.examples == 0
    }
}

/// Real per-example token lengths, using the model's own tokenizer and chat
/// template - measuring, not training, so
/// there is no `n_ctx` to pack rows against and no masking to compute.
///
/// A chat-JSONL example's length is its full conversation, formatted exactly
/// as [`prepare`] would format it (`add_assistant: false`): the same text
/// `prepare_conversation` tokenizes as `full_tokens`, without building the
/// label array that goes with it. A tool record's is the stream
/// [`ToolConversationRenderer`] assembles for it. A text corpus has one length, same as
/// `retrograd_plan`'s character estimate treats it: the whole file.
pub fn measured_lengths(
    trainer: &impl DatasetBackend,
    path: impl AsRef<Path>,
    format: DataFormat,
) -> Result<Vec<u32>> {
    match format {
        DataFormat::Text => {
            let tokens = trainer.tokenize_text(&read_text(path)?)?;
            Ok(vec![tokens.len().min(u32::MAX as usize) as u32])
        }
        DataFormat::ChatJsonl => {
            let path = path.as_ref();
            let mut tools = ToolConversationRenderer::new(trainer);
            read_chat_jsonl(path)?
                .iter()
                .map(|record| {
                    let length = match record.example.is_tool_record() {
                        true => tools
                            .stream(&record.example)
                            .map_err(|error| dataset_error(path, record.line, error))?
                            .tokens
                            .len(),
                        false => {
                            let messages = record.example.as_pairs();
                            let full = trainer.format_chat(&messages, false)?;
                            trainer.tokenize_text(&full)?.len()
                        }
                    };
                    Ok(length.min(u32::MAX as usize) as u32)
                })
                .collect()
        }
    }
}

/// Reads and tokenizes `path` into fixed-`n_ctx` training rows, tokenizing and
/// masking as [`DataFormat`] requires: overlapping windows for text, one
/// assistant-masked row per conversation for chat JSONL.
pub fn prepare(
    trainer: &impl DatasetBackend,
    path: impl AsRef<Path>,
    format: DataFormat,
    n_ctx: usize,
) -> Result<PreparedDataset> {
    if n_ctx == 0 {
        return Err(Error::invalid("n_ctx must be greater than zero"));
    }

    match format {
        DataFormat::Text => prepare_text(trainer, &read_text(path)?, n_ctx),
        DataFormat::ChatJsonl => prepare_chat_jsonl(trainer, path.as_ref(), n_ctx),
    }
}

pub(crate) fn prepare_text(
    trainer: &impl DatasetBackend,
    text: &str,
    n_ctx: usize,
) -> Result<PreparedDataset> {
    let tokens = trainer.tokenize_text(text)?;
    if tokens.len() <= n_ctx {
        return Err(Error::invalid(format!(
            "text dataset requires more than {n_ctx} tokens; got {}",
            tokens.len()
        )));
    }

    let stride = (n_ctx / 2).max(1);
    let row_count = 1 + (tokens.len() - n_ctx - 1) / stride;
    let capacity = row_count
        .checked_mul(n_ctx)
        .ok_or_else(|| Error::overflow("prepared text dataset size overflows usize"))?;
    let mut rows = Vec::with_capacity(capacity);
    let mut labels = Vec::with_capacity(capacity);
    let mut offset = 0;
    while offset + n_ctx < tokens.len() {
        rows.extend_from_slice(&tokens[offset..offset + n_ctx]);
        labels.extend_from_slice(&tokens[offset + 1..offset + n_ctx + 1]);
        offset += stride;
    }
    let examples = rows.len() / n_ctx;
    Ok(PreparedDataset {
        n_ctx,
        tokens: rows,
        labels,
        examples,
        supervised_tokens: examples * n_ctx,
    })
}

pub(crate) fn prepare_chat_jsonl(
    trainer: &impl DatasetBackend,
    path: &Path,
    n_ctx: usize,
) -> Result<PreparedDataset> {
    let records = read_chat_jsonl(path)?;
    let eos = trainer.eos_token()?;
    // Every record becomes exactly one `n_ctx` row, and the runtime trains on a
    // zero-copy view of these buffers for the whole run: reserving the exact
    // size keeps doubling growth from leaving up to half of it as dead capacity.
    let capacity = records
        .len()
        .checked_mul(n_ctx)
        .ok_or_else(|| Error::overflow("prepared chat dataset size overflows usize"))?;
    let mut tokens = Vec::with_capacity(capacity);
    let mut labels = Vec::with_capacity(capacity);
    let mut supervised_tokens = 0;
    let mut examples = 0;
    let mut tools = ToolConversationRenderer::new(trainer);

    for record in records {
        let prepared = match record.example.is_tool_record() {
            true => tools
                .stream(&record.example)
                .and_then(|stream| stream.into_row(n_ctx)),
            false => prepare_conversation(trainer, &record.example, n_ctx),
        };
        let (example_tokens, example_labels) =
            prepared.map_err(|error| dataset_error(path, record.line, error.to_string()))?;
        supervised_tokens += example_labels
            .iter()
            .filter(|&&label| label != IGNORE_LABEL)
            .count();
        tokens.extend(
            example_tokens
                .into_iter()
                .chain(std::iter::repeat(eos))
                .take(n_ctx),
        );
        labels.extend(
            example_labels
                .into_iter()
                .chain(std::iter::repeat(IGNORE_LABEL))
                .take(n_ctx),
        );
        examples += 1;
    }

    if supervised_tokens == 0 {
        return Err(Error::invalid(format!(
            "{} contains no assistant tokens to train",
            path.display()
        )));
    }

    Ok(PreparedDataset {
        n_ctx,
        tokens,
        labels,
        examples,
        supervised_tokens,
    })
}

pub(crate) fn prepare_conversation(
    trainer: &impl DatasetBackend,
    example: &ChatExample,
    n_ctx: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    example.validate()?;
    if !example
        .messages
        .iter()
        .any(|message| message.role == "assistant")
    {
        return Err(Error::invalid(
            "messages must contain an assistant response",
        ));
    }

    let messages = example.as_pairs();
    let full = trainer.format_chat(&messages, false)?;
    let full_tokens = trainer.tokenize_text(&full)?;
    if full_tokens.len() < 2 {
        return Err(Error::invalid(
            "formatted conversation has fewer than two tokens",
        ));
    }
    if full_tokens.len() > n_ctx + 1 {
        return Err(Error::invalid(format!(
            "formatted conversation has {} tokens, exceeding ctx={n_ctx}",
            full_tokens.len()
        )));
    }

    let spans =
        assistant_label_spans(trainer, &messages, &full, &full_tokens, 0)?.ok_or_else(|| {
            Error::invalid(
                "model chat template does not preserve token prefixes required for SFT masking",
            )
        })?;
    let mut labels = vec![IGNORE_LABEL; full_tokens.len() - 1];
    for target_index in spans.into_iter().flatten() {
        if target_index > 0 && target_index <= labels.len() {
            labels[target_index - 1] = full_tokens[target_index];
        }
    }
    if labels.iter().all(|&label| label == IGNORE_LABEL) {
        return Err(Error::tokenize(
            "assistant responses produced no trainable tokens",
        ));
    }
    Ok((full_tokens[..full_tokens.len() - 1].to_vec(), labels))
}

/// The token positions of `full_tokens` - the tokenized rendering `full` of
/// `messages` - that each assistant turn at or after `from_index` writes, as
/// one target range per turn.
///
/// A turn's range is the difference between the conversation up to it and the
/// prompt that opens it, both rendered through the template, so the result is
/// only meaningful when every such rendering is a token prefix of the whole.
/// `None` says it is not: the template rewrites earlier text once the
/// conversation continues, and no masking of this rendering is exact.
pub(crate) fn assistant_label_spans(
    trainer: &impl DatasetBackend,
    messages: &[(&str, &str)],
    full: &str,
    full_tokens: &[i32],
    from_index: usize,
) -> Result<Option<Vec<std::ops::Range<usize>>>> {
    // Formatting boundaries may repeat (the full conversation is the common
    // one-assistant case). Cache tokenized renderings while retaining the
    // starts_with validation as the correctness guard.
    let mut tokenized_prefixes = std::collections::HashMap::new();
    tokenized_prefixes.insert(full.to_owned(), full_tokens.to_vec());
    let mut spans = Vec::new();
    for (assistant_index, (role, _)) in messages.iter().enumerate().skip(from_index) {
        if *role != "assistant" {
            continue;
        }
        let prefix_messages = &messages[..assistant_index];
        let upto_messages = &messages[..=assistant_index];
        let prefix_text = trainer.format_chat(prefix_messages, true)?;
        let prefix = if let Some(tokens) = tokenized_prefixes.get(&prefix_text) {
            tokens.clone()
        } else {
            let tokens = trainer.tokenize_text(&prefix_text)?;
            tokenized_prefixes.insert(prefix_text, tokens.clone());
            tokens
        };
        let upto_text = trainer.format_chat(upto_messages, false)?;
        let upto = if let Some(tokens) = tokenized_prefixes.get(&upto_text) {
            tokens.clone()
        } else {
            let tokens = trainer.tokenize_text(&upto_text)?;
            tokenized_prefixes.insert(upto_text, tokens.clone());
            tokens
        };
        if !full_tokens.starts_with(&prefix) || !full_tokens.starts_with(&upto) {
            return Ok(None);
        }
        spans.push(prefix.len()..upto.len());
    }
    Ok(Some(spans))
}
