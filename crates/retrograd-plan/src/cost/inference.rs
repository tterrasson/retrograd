//! The serving-side estimate: one forward-only engine context, extending the
//! training cost model to inference, split the way a budget reads it.

use retrograd_core::ModelInfo;

/// The inference-side cost of one engine context, extending this module's
/// training cost model to serving: weights + attention KV + recurrent state +
/// compute (the logits buffer plus one wave of activations), split the way a
/// budget reads it. The per-token KV formula itself lives in `retrograd-core`
/// (`ModelInfo::kv_bytes_per_token`), next to the widths it multiplies.
pub struct InferenceEstimate {
    pub footprint: retrograd_core::InferenceFootprint,
}

impl InferenceEstimate {
    pub fn total_bytes(&self) -> u64 {
        self.footprint.total_bytes()
    }

    /// "Holds N sequences of L tokens": the capacity answer the engine reports
    /// at startup for a per-request length.
    pub fn sequences_of(&self, tokens_per_seq: u64) -> u64 {
        self.footprint.sequences_of(tokens_per_seq)
    }

    /// Whether the whole footprint fits a device budget of `device_bytes`.
    pub fn fits(&self, device_bytes: u64) -> bool {
        self.total_bytes() <= device_bytes
    }
}

/// Estimates one forward-only inference context of `n_ctx` cells over
/// `n_seq_max` slots with an `n_batch`-token compute wave.
pub fn inference_estimate(
    model: &ModelInfo,
    n_ctx: u64,
    n_seq_max: u64,
    n_batch: u64,
    kv_dtype: retrograd_core::EngineKvDtype,
) -> InferenceEstimate {
    InferenceEstimate {
        footprint: retrograd_core::inference_footprint(model, n_ctx, n_seq_max, n_batch, kv_dtype),
    }
}

/// Refuses a KV-storage / geometry combination the backend cannot serve
/// *before* any allocation: the support matrix lives in `retrograd-core`
/// (`validate_kv_dtype_support`); this applies it to the model's head
/// dimensions.
pub fn check_inference_kv(
    model: &ModelInfo,
    kv_dtype: retrograd_core::EngineKvDtype,
    flash_attn: bool,
) -> retrograd_core::Result<()> {
    retrograd_core::validate_kv_dtype_support(
        kv_dtype,
        model.n_embd_head_k,
        model.n_embd_head_v,
        flash_attn,
    )
}
