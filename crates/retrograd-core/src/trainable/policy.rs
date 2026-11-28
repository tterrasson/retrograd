//! What a document asks for: the trainable policy, the layer range, the
//! module/norm/bias selector and the run configuration that carries them.

use std::fmt;

use crate::error::{Error, Result};

/// Which family of parameters a run trains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrainablePolicy {
    /// LoRA A/B pairs, no base parameter. The existing trajectory, unchanged.
    #[default]
    Lora,
    /// Every supported eligible base tensor, with explicit exclusions.
    Full,
    /// Base modules/norms/biases intersected with a layer range.
    Partial,
    /// The A/B pairs plus explicitly selected base norms/biases.
    Hybrid,
}

impl TrainablePolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::Full => "full",
            Self::Partial => "partial",
            Self::Hybrid => "hybrid",
        }
    }

    /// Whether this policy marks base tensors trainable. The predicate the
    /// fixed-reference guard branches on: any base mutation invalidates
    /// "disable the adapter and you have the original policy", including a
    /// norms-only hybrid.
    pub fn trains_base_weights(self) -> bool {
        !matches!(self, Self::Lora)
    }

    /// The integer the C `retro_train_config.trainable` carries. The runtime
    /// branches on it before a single tensor is named: it decides whether the
    /// weights are mapped read-only or loaded into owned writable buffers, and
    /// that decision is taken at model load, long before a resolved set exists.
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::Lora => 0,
            Self::Full => 1,
            Self::Partial => 2,
            Self::Hybrid => 3,
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "lora" => Ok(Self::Lora),
            "full" => Ok(Self::Full),
            "partial" => Ok(Self::Partial),
            "hybrid" => Ok(Self::Hybrid),
            other => Err(Error::config(format!(
                "training.trainable must be lora, full, partial or hybrid; got '{other}'"
            ))),
        }
    }
}

impl fmt::Display for TrainablePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parses a block index exactly as `u32::from_str` reads one, telling apart a
/// non-numeric string from a value that overflows the block-index type.
fn parse_block_index(text: &str) -> std::result::Result<u32, &'static str> {
    text.parse::<u32>().map_err(|_| {
        let digits = text.strip_prefix('+').unwrap_or(text);
        if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) {
            "larger than a block index can be"
        } else {
            "not a number"
        }
    })
}

/// Which transformer blocks a partial selection covers.
///
/// `blk.{12,13}.*` is explanatory notation and not a supported wildcard: a range
/// resolves to individual layer indices here, and those indices are what the
/// expansion below matches against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerRange {
    #[default]
    All,
    /// The last `n` blocks. Bounds-checked against the model's own count.
    Last(u32),
    /// Inclusive on both ends, as `12..15` reads in the document.
    Inclusive { first: u32, last: u32 },
}

impl LayerRange {
    /// Parses `"all"`, `"last:4"` or `"12..15"`.
    pub fn parse(value: &str) -> Result<Self> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("all") {
            return Ok(Self::All);
        }
        if let Some(count) = value.strip_prefix("last:") {
            let count = parse_block_index(count.trim()).map_err(|why| {
                Error::config(format!("trainable.layers: '{value}': the count is {why}"))
            })?;
            if count == 0 {
                return Err(Error::config(
                    "trainable.layers = 'last:0' selects no layer; omit the section or widen it",
                ));
            }
            return Ok(Self::Last(count));
        }
        if let Some((first, last)) = value.split_once("..") {
            let parse = |part: &str, which: &str| -> Result<u32> {
                parse_block_index(part.trim()).map_err(|why| {
                    Error::config(format!(
                        "trainable.layers: '{value}': the {which} bound is {why}"
                    ))
                })
            };
            let first = parse(first, "lower")?;
            let last = parse(last, "upper")?;
            if first > last {
                return Err(Error::config(format!(
                    "trainable.layers = '{value}' is empty: the range is inclusive, \
                     so the lower bound must not exceed the upper one"
                )));
            }
            return Ok(Self::Inclusive { first, last });
        }
        Err(Error::config(format!(
            "trainable.layers must be 'all', 'last:<count>' or '<first>..<last>'; got '{value}'"
        )))
    }

    /// The selected indices for a model of `n_layer` blocks, bounds-checked.
    pub fn resolve(self, n_layer: u32) -> Result<Vec<u32>> {
        if n_layer == 0 {
            return Err(Error::config(
                "the model declares no transformer block, so no layer range can be selected",
            ));
        }
        let (first, last) = match self {
            Self::All => (0, n_layer - 1),
            Self::Last(count) => (n_layer.saturating_sub(count), n_layer - 1),
            Self::Inclusive { first, last } => {
                if last >= n_layer {
                    return Err(Error::config(format!(
                        "trainable.layers = '{first}..{last}' is out of range: \
                         the model has {n_layer} blocks, so the last index is {}",
                        n_layer - 1
                    )));
                }
                (first, last)
            }
        };
        Ok((first..=last).collect())
    }
}

impl fmt::Display for LayerRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("all"),
            Self::Last(count) => write!(f, "last:{count}"),
            Self::Inclusive { first, last } => write!(f, "{first}..{last}"),
        }
    }
}

/// What a `partial` or `hybrid` document asks for inside the selected blocks.
///
/// Every field is off by default: an omitted selector selects nothing, and a
/// partial policy with nothing selected is refused rather than silently
/// resolved to the empty set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainableSelector {
    pub layers: LayerRange,
    /// Module aliases (`attn`, `ffn`), individual stems (`attn_q`, `ffn_up`) or
    /// explicit tensor patterns. Never norms: those follow `norms`.
    pub modules: Vec<String>,
    /// Every normalization: the ones inside the selected blocks, and the
    /// model-wide ones - `output_norm`, `token_embd_norm` - which are not in
    /// any block and therefore do not follow the layer range.
    pub norms: bool,
    /// Every `.bias` inside the selected blocks, as its own family.
    pub biases: bool,
    /// The vocabulary projection, independent of the block range. Refused when
    /// the model ties it to the input embedding.
    pub output_head: bool,
}

impl TrainableSelector {
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty() && !self.norms && !self.biases && !self.output_head
    }
}

/// The resolved answer to "what does this run train, and with which optimizer".
///
/// A *policy and a selection*, not a resolved tensor list: turning it into
/// actual tensors needs the model's inventory, which a document does not have.
/// The engine resolves [`resolve_base`](super::resolve::resolve_base) against this
/// once the model is open.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrainableRunConfig {
    pub policy: TrainablePolicy,
    /// Empty for `lora`, where a base selector is refused rather than ignored.
    pub selector: TrainableSelector,
    pub optimizer: crate::optimizer::OptimizerKind,
}
