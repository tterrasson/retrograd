//! Dataset identity and reading position.

/// Dataset identity and reading position. A different dataset or a different
/// preparation is refused, not silently resumed.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Dataset {
    pub version: u32,
    /// Logical path as configured, for diagnostics.
    pub path: String,
    /// Content fingerprint of the prepared dataset.
    pub fingerprint: String,
    pub examples: u64,
    /// Row width for SFT, generation budget for rollout algorithms.
    pub row_width: u64,
    pub format: String,
    /// Current shuffle permutation when the algorithm uses one.
    #[serde(default)]
    pub permutation: Vec<u32>,
    pub cursor: u64,
}
