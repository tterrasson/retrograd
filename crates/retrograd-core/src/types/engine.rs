//! Engine-side contracts: engine geometry, model info and the memory report.

use super::device::{Device, EngineKvDtype};

/// Geometry of an inference engine: one forward-only context, no optimizer.
///
/// `n_ctx` is the total KV pool shared by all `n_seq_max` sequences. To
/// reproduce a trainer's dedicated
/// generation context bit for bit, set `n_ctx = train.n_ctx *
/// effective_generation_concurrency`, `n_seq_max =
/// effective_generation_concurrency`, `n_batch`/`n_ubatch` to the trainer's
/// generation batch, and the same KV dtype and flash-attention setting as its
/// `fast_generation_context` implies.
// Not serde-derived, like `TrainConfig`: the TOML schema for it lives in
// `retrograd-config`, which maps documents onto these structs field by field.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineConfig {
    /// Total KV cells across all sequences.
    pub n_ctx: u32,
    /// Sequence slots.
    pub n_seq_max: u32,
    /// Physical batch: prefill chunk width.
    pub n_batch: u32,
    /// Micro-batch: rows per emitting decode.
    pub n_ubatch: u32,
    /// KV-cache storage of the engine context.
    pub kv_dtype: EngineKvDtype,
    /// Request flash attention. Required for a quantized `kv_dtype`.
    pub flash_attn: bool,
    /// One unified KV stream across all `n_seq_max` slots (the historical
    /// default of the runtime). With a unified pool, a prefix copy of any
    /// position range between slots is metadata-only; a partitioned pool only
    /// supports whole-sequence copies.
    pub kv_unified: bool,
    pub device: Device,
    /// 0 resolves like the trainer (`RETRO_THREADS` included).
    pub threads: u32,
    pub verbose: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_seq_max: 8,
            n_batch: 512,
            n_ubatch: 512,
            kv_dtype: EngineKvDtype::F16,
            flash_attn: true,
            kv_unified: true,
            device: Device::Auto,
            threads: 0,
            verbose: false,
        }
    }
}

/// Geometry of a GGUF model, read without building a training context.
///
/// This is the resolver's first input: a memory estimate needs the layer count,
/// the KV width and the vocabulary size *before* anything is allocated, and
/// `Trainer` only exposed `hidden_size` / `vocab_size` / `context_size`, which
/// is not enough to size a KV cache or an activation buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelInfo {
    pub n_layer: u32,
    pub n_embd: u32,
    /// Maximum feed-forward width across transformer layers. Zero means an old
    /// producer did not publish it; consumers then use a conservative fallback.
    pub n_ff: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub n_embd_head_k: u32,
    pub n_embd_head_v: u32,
    /// Per-layer KV width in elements, maximised across layers. Sliding-window
    /// and hybrid models vary it per layer; a maximum over-estimates, which is
    /// the direction a memory budget must err in.
    pub n_embd_k_gqa: u32,
    pub n_embd_v_gqa: u32,
    /// Recurrent/state widths, non-zero only for recurrent or hybrid models.
    /// Unlike the KV cache, this memory does not scale with `n_ctx`.
    pub n_embd_r: u32,
    pub n_embd_s: u32,
    pub n_vocab: u32,
    pub n_ctx_train: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_params: u64,
    /// Bytes the weights occupy once loaded, which is the figure a budget needs
    /// - not the file length, which `file_size_bytes` carries separately.
    pub model_size_bytes: u64,
    pub file_size_bytes: u64,
    /// Bytes held by tensors of [`Self::dominant_weight_type`].
    pub dominant_weight_bytes: u64,
    /// Whether the output projection reuses the token-embedding tensor. When it
    /// does, the vocabulary head costs no weights of its own.
    pub tied_embeddings: bool,
    pub is_recurrent: bool,
    pub has_encoder: bool,
    pub architecture: String,
    /// ggml name of the type accounting for the most weight bytes (`"Q4_K"`,
    /// `"F16"`, …). The dequantization scratch cost depends on it.
    pub dominant_weight_type: String,
}

impl ModelInfo {
    /// KV-cache bytes for `n_ctx` tokens at `element_bytes` per element,
    /// summed over layers and over both K and V.
    ///
    /// Kept here rather than in the resolver because it is the one formula that
    /// has to agree with what llama.cpp actually allocates, and it belongs next
    /// to the widths it multiplies.
    pub fn kv_cache_bytes(&self, n_ctx: u64, element_bytes: u64) -> u64 {
        // Saturating for the reason `retrograd_plan::cost` states at length: a
        // cache figure that wrapped would be *smaller* than the truth, and the
        // budget that reads it would accept a run it exists to refuse.
        let per_token = (self.n_embd_k_gqa as u64).saturating_add(self.n_embd_v_gqa as u64);
        per_token
            .saturating_mul(self.n_layer as u64)
            .saturating_mul(n_ctx)
            .saturating_mul(element_bytes)
    }
}

/// Where a trainer's memory actually went, per component.
///
/// The structured form of the byte fields in the textual backend report. The
/// runtime renders both from one computation, so they cannot disagree.
///
/// `*_compute_bytes` only becomes non-zero once a graph has been reserved (after
/// the preflight); before that it is a genuine zero, not a missing measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryReport {
    pub model_weight_bytes: u64,
    pub optimizer_kv_bytes: u64,
    pub optimizer_compute_bytes: u64,
    pub generation_kv_bytes: u64,
    pub generation_compute_bytes: u64,
    /// False when generation shares the optimizer context, in which case both
    /// `generation_*` fields are zero rather than unknown.
    pub has_generation_context: bool,
    /// The resolved trainable set, whatever it is made of: LoRA factors today,
    /// selected base tensors once full/partial training lands.
    pub trainable_parameter_bytes: u64,
    pub trainable_gradient_bytes: u64,
    /// Persistent optimizer state of that set - AdamW's two moments today.
    /// Zero for an optimizer that keeps none, which is a fact and not a gap.
    pub optimizer_state_bytes: u64,
    /// Whether `trainable_parameter_bytes` is *already* counted inside
    /// `model_weight_bytes`. Adapter factors are allocated on top of the loaded
    /// model and are not; base tensors selected out of it are. Adding a subset
    /// to the model weights is the arithmetic error this flag exists to stop.
    pub trainable_parameters_are_model_subset: bool,
    /// Which budget each trainable family draws on. Tracked per family because
    /// a hybrid run can hold its adapter on the device and its selected base
    /// tensors on the host, and one boolean cannot describe both.
    pub adapter_on_host: bool,
    pub base_trainable_on_host: bool,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub device_total_bytes: u64,
    pub device_used_bytes: u64,
    pub device_peak_used_bytes: u64,
    pub backend_scratch_bytes: u64,
    pub backend_scratch_peak_bytes: u64,
    /// Zero when the runtime never sampled the device budget: every measured
    /// field above is then zero because it is unavailable, not because it is nil.
    pub device_memory_samples: u64,

    /// Number of retained activation checkpoints in the last backward graph.
    /// Zero when the run is not checkpointing or has not built one yet, which is
    /// what makes every `checkpoint_*` field below unavailable rather than nil,
    /// the same convention `device_memory_samples` carries for the block above.
    pub checkpoint_count: u64,
    /// Bytes the checkpoints hold *as held*: a run with `checkpoint_dtype = f16`
    /// reports the 16-bit copies, not the F32 tensors the forward built. It is the
    /// numerator of `checkpoint_share_of_device_peak`.
    pub checkpoint_retained_bytes: u64,
    /// Most checkpoint bytes alive at any one point of the backward, and how many
    /// tensors that was. Below `checkpoint_retained_bytes` when the lifetimes do
    /// not all overlap - which is the only case where an offload ring of finite
    /// depth has anything to gain.
    pub checkpoint_live_peak_bytes: u64,
    pub checkpoint_live_peak_count: u64,
    /// Bytes held by the checkpoints alive across at least half the backward: the
    /// subset an activation offload would move first, since they are the ones whose host
    /// round-trip has compute to hide behind.
    pub checkpoint_long_lived_bytes: u64,
    pub checkpoint_long_lived_count: u64,
    /// Lifetime spans in backward-graph node positions, **not** seconds. Nodes
    /// differ by orders of magnitude in cost, so these rank checkpoints against
    /// each other and say nothing about durations.
    pub checkpoint_graph_nodes: u64,
    pub checkpoint_max_span_nodes: u64,
    pub checkpoint_total_span_nodes: u64,
}

impl MemoryReport {
    /// Whether the measured device fields carry a real measurement.
    pub fn is_measured(&self) -> bool {
        self.device_memory_samples > 0
    }

    /// Trainable-state cost *added* to the budget: the gradients and the
    /// optimizer state always, the parameters only when they are not already
    /// inside `model_weight_bytes`. See
    /// [`Self::trainable_parameters_are_model_subset`] - a selected base tensor
    /// is a subset of the loaded weights, not an allocation on top of them.
    pub fn trainable_total_bytes(&self) -> u64 {
        let parameters = if self.trainable_parameters_are_model_subset {
            0
        } else {
            self.trainable_parameter_bytes
        };
        parameters + self.trainable_gradient_bytes + self.optimizer_state_bytes
    }

    /// Whether the retained checkpoints were measured at all. False means the run
    /// is not checkpointing or has not built a backward graph yet; every
    /// `checkpoint_*` field is then zero because it is unavailable.
    pub fn has_checkpoint_profile(&self) -> bool {
        self.checkpoint_count > 0
    }

    /// Share of the measured device peak the retained checkpoints account for.
    /// Below 0.20, an activation offload ring is not worth designing.
    ///
    /// `None` without both terms, because a ratio against an unmeasured peak is
    /// not a small share, it is no answer. Note the peak is device-wide, so on a
    /// shared GPU this reads *low*: it is a floor on the share, and a floor is the
    /// safe direction for a trigger that opens work.
    pub fn checkpoint_share_of_device_peak(&self) -> Option<f64> {
        (self.has_checkpoint_profile() && self.device_peak_used_bytes > 0)
            .then_some(self.checkpoint_retained_bytes as f64 / self.device_peak_used_bytes as f64)
    }

    /// Mean checkpoint lifetime as a fraction of the backward graph, in node
    /// positions. `None` without a profile. See `checkpoint_graph_nodes` for why
    /// this is not a duration.
    pub fn checkpoint_mean_span_fraction(&self) -> Option<f64> {
        (self.has_checkpoint_profile() && self.checkpoint_graph_nodes > 0).then_some({
            self.checkpoint_total_span_nodes as f64
                / (self.checkpoint_count as f64 * self.checkpoint_graph_nodes as f64)
        })
    }

    /// How much the measured device peak exceeds the summed allocations: the
    /// backends' own scratch and the graph allocator's transient reserve, i.e.
    /// the gap no `ggml_backend_buffer` accounts for. `None` without a
    /// measurement, and zero rather than negative when the peak sits below the
    /// sum (device-wide readings include other processes).
    pub fn unaccounted_device_bytes(&self) -> Option<u64> {
        self.is_measured().then(|| {
            self.device_peak_used_bytes
                .saturating_sub(self.device_bytes)
        })
    }
}
