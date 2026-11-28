use retrograd_core::{Error, Result};

use crate::IGNORE_LABEL;
use crate::chat_template::ChatTemplateError;
use crate::turn_check::{TextGap, TurnPart};

/// Why a valid tool record cannot be trained on as the model's own template
/// renders it.
#[derive(Debug, thiserror::Error)]
pub enum ToolRenderError {
    #[error(transparent)]
    Template(#[from] ChatTemplateError),
    /// Only the observations of the last turn's calls may follow it: an
    /// environment that ends the episode on a call leaves the trajectory there.
    #[error(
        "a tool record must end on an assistant turn, or on the observations that answer it: \
         nothing after the last one is learned"
    )]
    EndsWithoutAssistant,
    /// Rendering the turn for real changed text outside it, so there is no
    /// span that is "what the template writes for this turn".
    #[error("the chat template renders assistant turn {turn} non-locally; use raw assistant turns")]
    NonLocalTurn { turn: usize },
    #[error(
        "assistant turn {turn} does not read back as the calls it declares: expected \
         {expected}, parsed {parsed}"
    )]
    CallsDoNotRoundTrip {
        turn: usize,
        expected: String,
        parsed: String,
    },
    /// A template that writes the reasoning where its own parser does not
    /// read it back - typically after a generation prompt that already closed
    /// the block, where no rollout can sample one.
    #[error(
        "assistant turn {turn} does not read back with the reasoning it declares: expected \
         {expected:?}, parsed {parsed:?}; a generation prompt that closes the reasoning block \
         (thinking turned off through template_variables) leaves the model no room for one"
    )]
    ReasoningDoesNotRoundTrip {
        turn: usize,
        expected: String,
        parsed: String,
    },
    #[error("assistant turn {turn} gives its tool calls twice, in content and in tool_calls")]
    CallsGivenTwice { turn: usize },
    /// The rollout refuses the same template, on the same check.
    #[error(
        "the chat template rewrites {part} assistant turn {turn} once the conversation \
         continues past it, so it cannot be used for multi-turn rollouts: {gap}"
    )]
    RewrittenTurn {
        turn: usize,
        part: TurnPart,
        gap: TextGap,
    },
}

impl From<ToolRenderError> for Error {
    fn from(error: ToolRenderError) -> Self {
        Error::invalid(error.to_string())
    }
}

/// A tool record as a token stream: every token, and which of them are the
/// model's own - the assistant turns and the end-of-generation token that
/// closes each, never an observation or the template's framing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolStream {
    pub tokens: Vec<i32>,
    pub train_mask: Vec<bool>,
}

impl ToolStream {
    /// One label per transition: `labels[t - 1]` is `tokens[t]` where that
    /// token is trained, [`IGNORE_LABEL`] elsewhere.
    pub fn labels(&self) -> Vec<i32> {
        (1..self.tokens.len())
            .map(|t| match self.train_mask[t] {
                true => self.tokens[t],
                false => IGNORE_LABEL,
            })
            .collect()
    }

    /// The training row and its labels, with the checks a plain record gets.
    pub(crate) fn into_row(self, n_ctx: usize) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.tokens.len() < 2 {
            return Err(Error::invalid(
                "formatted conversation has fewer than two tokens",
            ));
        }
        if self.tokens.len() > n_ctx + 1 {
            return Err(Error::invalid(format!(
                "formatted conversation has {} tokens, exceeding ctx={n_ctx}",
                self.tokens.len()
            )));
        }
        let labels = self.labels();
        if labels.iter().all(|&label| label == IGNORE_LABEL) {
            return Err(Error::tokenize(
                "assistant responses produced no trainable tokens",
            ));
        }
        let mut tokens = self.tokens;
        tokens.pop();
        Ok((tokens, labels))
    }
}
