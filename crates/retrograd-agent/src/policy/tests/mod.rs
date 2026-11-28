//! Unit tests for the policy module, split by subject: `tool_call_parse_end`
//! the parse-end helper, `wave` the slicing of a merged generation wave. The
//! [`RenderedFraming::from_token_pieces`] fake lives here because the test
//! modules of the whole crate (`collect`, `rollout`) share it.

mod tool_call_parse_end;
mod wave;

use super::*;

impl RenderedFraming {
    /// A framing whose pieces are token lists standing for text: each piece's
    /// text is its tokens spelled out, so a fake policy that never moves a
    /// piece renders one every check accepts as is.
    pub(crate) fn from_token_pieces(mut pieces: Vec<Vec<i32>>) -> Self {
        let tail = pieces.pop().expect("a framing has a tail");
        Self {
            framing: Framing {
                turns: pieces
                    .iter()
                    .map(|piece| retrograd_dataset::chat_template::TurnPieces {
                        pre: format!("{piece:?}"),
                        mid: None,
                    })
                    .collect(),
                tail: format!("{tail:?}"),
            },
            tail,
        }
    }
}
