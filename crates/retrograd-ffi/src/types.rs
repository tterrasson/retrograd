use super::*;
use std::ffi::{CStr, c_char, c_double, c_float, c_int, c_void};
use std::mem::size_of;

/// Check each concrete layout against the width of the ABI field at compile time.
const fn abi_size<T>() -> u32 {
    assert!(size_of::<T>() <= u32::MAX as usize);
    size_of::<T>() as u32
}

/// Commit of the vendored `llama.cpp` fork this crate was built against, set
/// by `build.rs` (`cargo:rustc-env=RETRO_LLAMA_CPP_COMMIT`).
pub const LLAMA_CPP_COMMIT: &str = env!("RETRO_LLAMA_CPP_COMMIT");

/// The chat template is valid but llama.cpp cannot derive a parser for its
/// assistant tool-call format. Unlike `-1`, callers may handle this status by
/// switching both rendering and parsing to the prompt-described convention.
pub const RETRO_CHAT_PARSER_UNAVAILABLE: c_int = -3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroLoraConfig {
    pub rank: u32,
    pub alpha: c_float,
    pub dropout: c_float,
    pub seed: u32,
    pub target_patterns: *const *const c_char,
    pub n_target_patterns: usize,
    pub dtype: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroTrainConfig {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub generation_concurrency: u32,
    pub fast_generation_context: bool,
    pub kv_dtype: c_int,
    pub threads: u32,
    pub epochs: u32,
    pub learning_rate: c_float,
    pub weight_decay: c_float,
    pub max_grad_norm: c_float,
    pub lr_scheduler: i32,
    pub warmup_steps: u64,
    pub verbose: bool,
    pub device: i32,
    pub chunked_cross_entropy: bool,
    pub chunked_ce_tiles: u32,
    pub chunked_ce_seq_chunk: u32,
    pub chunked_ce_offload_logsoftmax: bool,
    pub gradient_checkpointing: bool,
    pub checkpoint_every_n_layers: u32,
    pub checkpoint_dtype: c_int,
    pub require_gpu_resident: bool,
    pub generation_batch: u32,
    pub shuffle_dataset: bool,
    pub optimizer: i32,
    pub shuffle_seed: u64,
    pub trainable: i32,
    /// Muon, read only when `optimizer` names it. Zero in any of these selects
    /// the runtime's frozen v1 default, so a caller that fills none of them
    /// gets the declared layout rather than zeros.
    pub muon_momentum: c_float,
    pub muon_ns_epsilon: c_float,
    pub muon_fallback_learning_rate: c_float,
    pub muon_ns_steps: u32,
    pub muon_nesterov: bool,
    /// Gefen, read only when `optimizer` names it. `gefen_variant` is one of
    /// `RETRO_GEFEN_*`.
    pub gefen_variant: i32,
    pub gefen_block_size: u32,
    pub gefen_beta1: c_float,
    pub gefen_beta2: c_float,
    pub gefen_eps: c_float,
    /// One of `RETRO_MASTER_WEIGHTS_*`: whether a half-precision parameter is
    /// trained through an F32 master copy.
    pub master_weights: c_int,
    /// One of `RETRO_GENERATION_KV_DTYPE_*`: the dedicated generation context's
    /// KV-cache storage.
    pub generation_kv_dtype: c_int,
}

/// Which fixed-block state a Gefen run keeps, mirroring `retro_gefen_variant`.
/// It selects a slot table rather than scaling an update, so it moves the
/// layout version a checkpoint records.
pub const RETRO_GEFEN_SHARED_V: i32 = 0;
pub const RETRO_GEFEN_QUANTIZED_M: i32 = 1;

/// Implementation choice for [`retro_probe_op_run_ex`].
pub const RETRO_KERNEL_IMPL_AUTO: i32 = 0;
pub const RETRO_KERNEL_IMPL_NATIVE: i32 = 1;
pub const RETRO_KERNEL_IMPL_RIR: i32 = 2;

/// What [`retro_probe_op_run_ex`] actually did. `struct_size` must be set to
/// `size_of::<RetroKernelRunInfo>()` before the call.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroKernelRunInfo {
    pub struct_size: u32,
    pub requested_impl: i32,
    pub executed_impl: i32,
    pub reject_reason: i32,
    pub variant: [c_char; 64],
}

impl Default for RetroKernelRunInfo {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            requested_impl: RETRO_KERNEL_IMPL_AUTO,
            executed_impl: RETRO_KERNEL_IMPL_NATIVE,
            reject_reason: 0,
            variant: [0; 64],
        }
    }
}

/// Mirrors `retro_grouped_gradient_probe` in `retro_lora_train.h`: the gradient
/// of the grouped softmax cross-entropy of one F32 tensor against finite
/// differences. Set `struct_size` before the call.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroGroupedGradientProbe {
    pub struct_size: u32,
    pub model_path: *const c_char,
    pub use_gpu: i32,
    pub flash_attn: i32,
    pub param_name: *const c_char,
    pub tokens: *const i32,
    pub positions: *const i32,
    pub seq_ids: *const i32,
    pub outputs: *const i8,
    pub n_tokens: i32,
    pub n_groups: u32,
    pub n_opt_max: u32,
    pub rows: *const i32,
    pub columns: *const i32,
    pub targets: *const c_float,
    pub inv_temperature: c_float,
    /// `[n_groups]` or null: a pointer loss, `columns` unused.
    pub pointer_rows: *const i32,
    pub elements: *const i64,
    pub n_elements: i32,
    pub step: c_float,
    pub n_missing_backward: i32,
    pub loss_step: c_double,
    pub loss_decode: c_double,
    pub grad_analytic: *mut c_float,
    pub grad_numeric: *mut c_double,
}

/// The two fixed-block Gefen ops driven directly, with no model and no
/// training graph. Every pointer is host memory in the caller's layout; the
/// probe uploads it, runs `n_steps` full updates on the selected device and
/// reads the state back into the same buffers.
///
/// Which pointers are required depends on the variant: `shared_v` keeps
/// `moment` and no `indices`/`scales`/`codebook`, `quantized_m` the reverse.
/// Set `struct_size` before the call.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroGefenProbe {
    pub struct_size: u32,
    pub use_gpu: i32,
    pub variant: i32,
    pub block_size: i32,
    pub n_elements: i64,
    pub n_blocks: i64,
    pub levels: i32,
    pub n_steps: i32,
    pub weights: *mut c_float,
    pub grad: *const c_float,
    pub moment: *mut c_float,
    pub indices: *mut u8,
    pub scales: *mut c_float,
    pub v: *mut c_float,
    pub codebook: *const c_float,
    pub pars: *const c_float,
    pub stats: *mut c_float,
}

impl Default for RetroGefenProbe {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            use_gpu: 0,
            variant: RETRO_GEFEN_SHARED_V,
            block_size: 0,
            n_elements: 0,
            n_blocks: 0,
            levels: 0,
            n_steps: 1,
            weights: std::ptr::null_mut(),
            grad: std::ptr::null(),
            moment: std::ptr::null_mut(),
            indices: std::ptr::null_mut(),
            scales: std::ptr::null_mut(),
            v: std::ptr::null_mut(),
            codebook: std::ptr::null(),
            pars: std::ptr::null(),
            stats: std::ptr::null_mut(),
        }
    }
}

/// Process-wide RIR dispatch counters. Set `struct_size` before the call.
/// `reject_by_reason` has one bucket per `retro_kernel_reject` value, including
/// `MATCHED`; its size must stay synchronized with the C and ggml definitions.
pub const KERNEL_REJECT_COUNT: usize = 14;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroRirCounters {
    pub struct_size: u32,
    pub mode: i32,
    pub ops_seen: u64,
    pub rir_eligible: u64,
    pub rir_dispatched: u64,
    pub native_dispatched: u64,
    pub fallback_contract: u64,
    pub fallback_feature: u64,
    pub fallback_pipeline: u64,
    pub reject_by_reason: [u64; KERNEL_REJECT_COUNT],
}

impl Default for RetroRirCounters {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            mode: 0,
            ops_seen: 0,
            rir_eligible: 0,
            rir_dispatched: 0,
            native_dispatched: 0,
            fallback_contract: 0,
            fallback_feature: 0,
            fallback_pipeline: 0,
            reject_by_reason: [0; KERNEL_REJECT_COUNT],
        }
    }
}

/// Process-wide runtime policy, applied before any backend context exists.
/// Versioned by `struct_size` rather than by widening
/// [`RetroTrainConfig`], whose size is part of the existing ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroRuntimeConfig {
    pub struct_size: u32,
    /// 0 off, 1 observe, 2 prefer, 3 require. Takes precedence over
    /// `RETRO_RIR_MODE`.
    pub rir_mode: i32,
}

impl Default for RetroRuntimeConfig {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            // `off`: RIR stays opt-in, so a caller that does not ask for it
            // cannot get it by upgrading.
            rir_mode: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroTrainMetrics {
    pub epoch: u32,
    pub epoch_complete: bool,
    pub global_step: u64,
    pub train_loss: c_float,
    pub eval_loss: c_float,
    pub tokens_per_second: c_float,
    pub learning_rate: c_float,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroOptimizerTiming {
    pub graph_build_seconds: c_double,
    pub allocation_seconds: c_double,
    pub execution_seconds: c_double,
}

/// Device-memory counters for the optimizer path, sampled by the runtime inside
/// each step. `device_*` come from the backend's device-wide budget (other
/// processes included); `scratch_*` are this process's backend-owned scratch,
/// the CUDA pool and Vulkan `prealloc_*` buffers, which belong to no
/// `ggml_backend_buffer` and are therefore invisible to the byte breakdown.
/// `n_samples == 0` means unavailable, not "measured zero".
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroOptimizerMemory {
    pub device_used_bytes: u64,
    pub device_total_bytes: u64,
    pub device_peak_used_bytes: u64,
    pub scratch_bytes: u64,
    pub scratch_peak_bytes: u64,
    pub n_samples: u64,
}

/// Capacity of the fixed-size name fields in [`RetroModelInfo`], mirroring
/// `RETRO_MODEL_INFO_NAME_MAX`.
pub const MODEL_INFO_NAME_MAX: usize = 64;

/// Geometry of a GGUF model, read without creating a training context. See
/// `retro_model_info` in the C header for the meaning of each field; in
/// particular `n_embd_k_gqa`/`n_embd_v_gqa` are the per-layer KV widths
/// maximised across layers, which is what a KV-cache estimate needs.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroModelInfo {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub n_embd_head_k: u32,
    pub n_embd_head_v: u32,
    pub n_embd_k_gqa: u32,
    pub n_embd_v_gqa: u32,
    pub n_embd_r: u32,
    pub n_embd_s: u32,
    pub n_vocab: u32,
    pub n_ctx_train: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_params: u64,
    pub model_size_bytes: u64,
    pub file_size_bytes: u64,
    pub dominant_weight_bytes: u64,
    pub tied_embeddings: bool,
    pub is_recurrent: bool,
    pub has_encoder: bool,
    pub architecture: [c_char; MODEL_INFO_NAME_MAX],
    pub dominant_weight_type: [c_char; MODEL_INFO_NAME_MAX],
}

/// Schema version of the tensor inventory, mirroring
/// `RETRO_TENSOR_INVENTORY_VERSION`.
pub const TENSOR_INVENTORY_VERSION: u32 = 1;

/// Mirrors `RETRO_TENSOR_NAME_MAX`.
pub const TENSOR_NAME_MAX: usize = 128;

/// One tensor as the loader sees it. The per-tensor counterpart of
/// [`RetroModelInfo`], which carries only aggregate geometry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroTensorDesc {
    pub name: [c_char; TENSOR_NAME_MAX],
    pub ne: [i64; 4],
    pub n_elements: u64,
    pub n_bytes: u64,
    pub storage_id: u64,
    pub type_name: [c_char; MODEL_INFO_NAME_MAX],
}

impl Default for RetroTensorDesc {
    fn default() -> Self {
        Self {
            name: [0; TENSOR_NAME_MAX],
            ne: [0; 4],
            n_elements: 0,
            n_bytes: 0,
            storage_id: 0,
            type_name: [0; MODEL_INFO_NAME_MAX],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroModelCapabilities {
    pub struct_size: u32,
    pub shared_prefix_packed_training: bool,
    pub fused_sparse_cross_entropy: bool,
    pub differentiable_flash_attention: bool,
}

pub const PREFLIGHT_FINGERPRINT_MAX: usize = 65;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroPreflightSummary {
    pub struct_size: u32,
    pub missing_gradient_rules: i32,
    pub active_device_fallback_nodes: u64,
    pub graph_fingerprint: [c_char; PREFLIGHT_FINGERPRINT_MAX],
}

impl Default for RetroPreflightSummary {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            missing_gradient_rules: 0,
            active_device_fallback_nodes: 0,
            graph_fingerprint: [0; PREFLIGHT_FINGERPRINT_MAX],
        }
    }
}

impl Default for RetroModelCapabilities {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            shared_prefix_packed_training: false,
            fused_sparse_cross_entropy: false,
            differentiable_flash_attention: false,
        }
    }
}

impl Default for RetroModelInfo {
    fn default() -> Self {
        // The struct is a plain C value with two fixed char arrays, so a zeroed
        // instance is both valid and the natural "nothing read yet" state.
        unsafe { std::mem::zeroed() }
    }
}

/// Measured host<->device transfer rates, pinned and pageable. `pinned_is_pageable`
/// says the backend has no dedicated host buffer type, so the two pairs are the
/// same measurement rather than a comparison.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroTransferRates {
    pub bytes_per_transfer: u64,
    pub iterations: u64,
    pub pinned_h2d_bytes_per_second: f64,
    pub pinned_d2h_bytes_per_second: f64,
    pub pageable_h2d_bytes_per_second: f64,
    pub pageable_d2h_bytes_per_second: f64,
    pub pinned_is_pageable: bool,
    pub device_buffer_is_host: bool,
}

/// Structured counterpart of the byte fields in the textual backend report.
/// Both are rendered from one computation in the runtime, so they cannot
/// disagree. `device_memory_samples == 0` means the measured fields are
/// unavailable, not measured zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroMemoryReport {
    pub model_weight_bytes: u64,
    pub optimizer_kv_bytes: u64,
    pub optimizer_compute_bytes: u64,
    pub generation_kv_bytes: u64,
    pub generation_compute_bytes: u64,
    pub has_generation_context: bool,
    pub trainable_parameter_bytes: u64,
    pub trainable_gradient_bytes: u64,
    pub optimizer_state_bytes: u64,
    pub trainable_parameters_are_model_subset: bool,
    pub adapter_on_host: bool,
    pub base_trainable_on_host: bool,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub device_total_bytes: u64,
    pub device_used_bytes: u64,
    pub device_peak_used_bytes: u64,
    pub backend_scratch_bytes: u64,
    pub backend_scratch_peak_bytes: u64,
    pub device_memory_samples: u64,
    pub checkpoint_count: u64,
    pub checkpoint_retained_bytes: u64,
    pub checkpoint_live_peak_bytes: u64,
    pub checkpoint_live_peak_count: u64,
    pub checkpoint_long_lived_bytes: u64,
    pub checkpoint_long_lived_count: u64,
    pub checkpoint_graph_nodes: u64,
    pub checkpoint_max_span_nodes: u64,
    pub checkpoint_total_span_nodes: u64,
}

/// Monotonic counters for the shared-prefix behavior scorer. `prefix_decodes`
/// greater than `calls` indicates that a branch could not be evicted and the
/// shared prefix had to be rebuilt. `device_logprob_positions` less than
/// `scored_positions` indicates host-side log-probability reduction.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroScoringStats {
    pub calls: u64,
    pub prefix_decodes: u64,
    pub prefix_reprefills: u64,
    pub branch_evictions_refused: u64,
    pub scored_positions: u64,
    pub device_logprob_positions: u64,
}

/// Monotonic counters of the generation context's prefix reuse. `prompt_tokens`
/// is what the caller asked to be resident before sampling; `prefilled_tokens`
/// is what had to be decoded to get there.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroGenerationStats {
    pub calls: u64,
    pub sequences: u64,
    pub prompt_tokens: u64,
    pub prefilled_tokens: u64,
    pub reused_tokens: u64,
    pub hits: u64,
    pub evictions: u64,
}

/// Wall-clock accounting of the GPU duty-cycle limiter, in seconds. The pair
/// `requested_fraction` / `active` distinguishes "not requested" from
/// "requested on a CPU backend", which neither field alone can.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroDutyCycleStats {
    pub requested_fraction: c_float,
    pub active: bool,
    pub compute_seconds: c_double,
    pub idle_seconds: c_double,
    pub wall_seconds: c_double,
}

/// One step of a [`retro_probe_duty_cycle`] script. `micros` is simulated
/// microseconds, ignored by the kinds that do not span time.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroDutyCycleEvent {
    pub kind: i32,
    pub micros: u64,
}

/// `micros` of synchronized GPU work, accounted at its completion.
pub const RETRO_DUTY_CYCLE_EVENT_WORK: i32 = 0;
/// One idle boundary: repay what is owed, up to the internal sleep cap.
pub const RETRO_DUTY_CYCLE_EVENT_IDLE: i32 = 1;
/// `micros` of host time the limiter did not choose, between two accounted
/// windows - a progress callback, a run-control pause.
pub const RETRO_DUTY_CYCLE_EVENT_HOST: i32 = 2;
/// An explicit window reset.
pub const RETRO_DUTY_CYCLE_EVENT_RESET: i32 = 3;

/// Outcome of a [`retro_probe_duty_cycle`] replay. `clock_reads` and
/// `sleep_calls` count the fake clock's use: a disabled replay must leave both
/// at zero, which is the zero-overhead property and is not observable from the
/// seconds alone.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroDutyCycleProbe {
    pub stats: RetroDutyCycleStats,
    pub clock_reads: u64,
    pub sleep_calls: u64,
}

/// One call of a [`retro_probe_expert_route`] script, as the MoE route observer
/// receives it: `event` is one of `RETRO_EXPERT_ROUTE_*`; `ids` holds
/// `n_tokens` rows of `n_expert_used` ids, `row_stride` ids apart, and is
/// ignored by begin and end.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroExpertRouteEvent {
    pub event: i32,
    pub layer: i32,
    pub ids: *const i32,
    pub n_expert_used: i64,
    pub n_tokens: i64,
    pub row_stride: i64,
}

/// A micro-batch starts; the counter decides whether it samples it.
pub const RETRO_EXPERT_ROUTE_BEGIN: i32 = 0;
/// A layer's ids, read by the expert cache's slot planner.
pub const RETRO_EXPERT_ROUTE_SLOTS: i32 = 1;
/// A layer's ids, read by the scheduler's expert copy.
pub const RETRO_EXPERT_ROUTE_COPY: i32 = 2;
/// A layer's ids, read back after the graph.
pub const RETRO_EXPERT_ROUTE_READBACK: i32 = 3;
/// The micro-batch computed successfully.
pub const RETRO_EXPERT_ROUTE_END: i32 = 4;

/// Outcome of a [`retro_probe_expert_route`] replay: the begins the counter
/// sampled and the observed layer-micro-batches per path (slots, copy,
/// readback).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroExpertRouteProbe {
    pub sampled: u64,
    pub paths: [u64; 3],
}

/// Mirror of `retro_expert_advise_stats`: what the paging advice of the mapped
/// expert banks covers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetroExpertAdviseStats {
    pub bank_bytes: u64,
    pub locked_bytes: u64,
    pub lock_failed_bytes: u64,
    pub willneed_calls: u64,
    pub willneed_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroEvalMetrics {
    pub negative_log_likelihood: c_double,
    pub supervised_tokens: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroSftDataset {
    pub tokens: *const i32,
    pub labels: *const i32,
    pub n_rows: usize,
    pub n_ctx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroSamplingParams {
    pub temperature: c_float,
    pub top_p: c_float,
    pub max_new_tokens: u32,
    pub seed: u32,
}

#[repr(C)]
pub struct RetroTokenSuffixSequence {
    pub tokens: *const i32,
    pub n_tokens: usize,
    pub n_prompt: usize,
}

#[repr(C)]
pub struct RetroGenerationSequence {
    pub prompt_tokens: *const i32,
    pub n_prompt: usize,
    pub sampling: RetroSamplingParams,
}

/// Mirror of `retro_generation_sequence_v2`: one independently sampled prompt
/// with extended (v2) sampling, grammar handle included.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RetroGenerationSequenceV2 {
    pub prompt_tokens: *const i32,
    pub n_prompt: usize,
    pub sampling: RetroSamplingParamsV2,
}

/// Mirror of `RETRO_STATE_SEQ_FLAGS_PARTIAL_ONLY`: save/load only the partial
/// state (recurrent state, plus the SWA KV of a sliding-window layer).
pub const RETRO_STATE_SEQ_FLAGS_PARTIAL_ONLY: u32 = 1;
/// Mirror of `RETRO_STATE_SEQ_FLAGS_ON_DEVICE`.
pub const RETRO_STATE_SEQ_FLAGS_ON_DEVICE: u32 = 2;

/// Mirror of `retro_step_row`, versioned by `struct_size`: one row of a step
/// plan in `retro_*_step`. See the published header for the full contract
/// (residency, logits validity, partial mutation on failure).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroStepRow {
    /// Filled by the caller: the evolution key. Must be `size_of::<Self>()`.
    pub struct_size: u32,
    /// Per-request state id (sampler RNG, reasoning-budget machine); >= 0 on
    /// rows that join a request, required on sampling rows.
    pub request: i32,
    /// Sequence id in the context's KV pool.
    pub slot: i32,
    pub tokens: *const i32,
    pub n: u32,
    /// Absolute position of `tokens[0]`.
    pub pos0: i32,
    /// Request logits on the last token and sample it.
    pub sample: bool,
    /// Read when `sample` is set (`seed` seeds the request's RNG once).
    pub sampling: RetroSamplingParams,
    pub n_top_logprobs: u32,
    /// The adapter this row decodes under: 0 for the context's own adapter
    /// set, [`RETRO_STEP_ADAPTER_BASE`] for the base model alone, or a
    /// per-row adapter id. Rows of one slot in one step must agree.
    pub adapter: i32,
}

/// Mirror of `RETRO_STEP_ADAPTER_BASE`: a step row decoding under the base
/// model alone, whatever adapter the context applies to its other rows.
pub const RETRO_STEP_ADAPTER_BASE: i32 = -1;

/// Mirror of `retro_adapter_rows_info`: what the per-row adapters of a
/// context cost (F32 stacks, zero-padded to the largest rank).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetroAdapterRowsInfo {
    /// Filled by the runtime.
    pub struct_size: u32,
    pub n_adapters: u32,
    /// The rank every stacked adapter is padded to.
    pub max_rank: u32,
    /// Bytes of the stacks, padding included.
    pub stacked_bytes: u64,
    /// What the same adapters would take unpadded, in F32.
    pub unpadded_bytes: u64,
}

/// Mirror of `retro_step_out_row`: what one step produced for one row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroStepOutRow {
    /// Filled by the runtime.
    pub struct_size: u32,
    /// The emitted token; valid when `sampled` is set.
    pub token: i32,
    /// Temperature-1 policy logprob of `token`, as the batched generators
    /// report it.
    pub logprob: c_float,
    /// Top entries written at the row's slice of the top output buffers.
    pub n_top: u32,
    /// The reasoning budget forced `token`.
    pub forced: u8,
    /// A sample was produced for this row.
    pub sampled: u8,
}

/// Mirror of `retro_grammar` (opaque): an owned GBNF string. See [`Grammar`].
#[repr(C)]
pub struct RetroGrammar {
    _private: [u8; 0],
}

/// Mirror of `RETRO_TOOL_GRAMMAR_UNAVAILABLE`: the chat template cannot
/// express the requested tool-call grammar mode.
pub const RETRO_TOOL_GRAMMAR_UNAVAILABLE: c_int = -2;

/// Mirror of `RETRO_EMBED_NO_POOLING`: the model declares no pooling (a causal
/// chat model), so `retro_engine_embed` refuses rather than inventing an
/// embedding.
pub const RETRO_EMBED_NO_POOLING: c_int = -3;

/// Mirror of `RETRO_EMBED_INVALID_INPUT`: invalid tokens or an input that
/// exceeds the embedding context or micro-batch capacity.
pub const RETRO_EMBED_INVALID_INPUT: c_int = -4;

/// Mirror of the `RETRO_DECIDE_*` readouts of `retro_engine_decide`:
/// `embeddings[column]` at each read position.
pub const RETRO_DECIDE_MARKER_COLUMN: i32 = 0;
/// The logits of each read token id, at the last position.
pub const RETRO_DECIDE_LABEL_LOGITS: i32 = 1;
/// `q.k / sqrt(n/2)`: `q` the first half of the embeddings at `pointer`, `k`
/// the second half at each read position.
pub const RETRO_DECIDE_POINTER: i32 = 2;
/// Column 0 of the first `n_scores` rows of the embeddings output of a head
/// that reads the decision order of each token (`reads`).
pub const RETRO_DECIDE_JOINT: i32 = 3;
/// The first `n_scores` values of the pooled embeddings of the sequence.
pub const RETRO_DECIDE_POOLED: i32 = 4;
/// Mirror of `RETRO_DECIDE_INVALID_INPUT`: a prompt the context cannot
/// evaluate, or a read out of range.
pub const RETRO_DECIDE_INVALID_INPUT: c_int = -4;

/// Mirror of `retro_decision_prompt`: the tokens of one question as the model
/// reads them, and where its scores are read.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroDecisionPrompt {
    pub tokens: *const i32,
    pub n_tokens: usize,
    /// Positions, label token ids for `RETRO_DECIDE_LABEL_LOGITS`, the
    /// decision order of each token for `RETRO_DECIDE_JOINT`.
    pub reads: *const i32,
    pub n_reads: usize,
    /// `RETRO_DECIDE_MARKER_COLUMN` only.
    pub column: i32,
    /// `RETRO_DECIDE_POINTER` only: the position of the query.
    pub pointer: i32,
    /// `RETRO_DECIDE_LABEL_LOGITS` only, null for one label per score: the
    /// consecutive labels of each score, the score is their largest logit.
    pub label_groups: *const i32,
    pub n_label_groups: usize,
    /// `RETRO_DECIDE_JOINT` and `RETRO_DECIDE_POOLED` only.
    pub n_scores: usize,
}

/// Mirror of `retro_grouped_batch`: one physical step of the grouped softmax
/// cross-entropy, questions as sequences and the groups of scores the loss
/// reads from the embeddings output.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroGroupedBatch {
    pub tokens: *const i32,
    /// Per sequence.
    pub positions: *const i32,
    pub seq_ids: *const i32,
    /// 1 exactly where a group reads the token.
    pub outputs: *const i8,
    pub n_tokens: usize,
    pub n_groups: u32,
    pub n_opt_max: u32,
    /// `[n_groups * n_opt_max]`, batch token index or -1.
    pub rows: *const i32,
    /// `[n_groups]`.
    pub columns: *const i32,
    /// `[n_groups * n_opt_max]`, each group summing to 1.
    pub targets: *const f32,
    pub inv_temperature: f32,
    pub accumulation_steps: u32,
    /// `[n_groups]` or null: the query token of each group of a pointer
    /// head; `columns` is then unused.
    pub pointer_rows: *const i32,
}

/// Mirror of `retro_sampling_params_v2`: extended sampling parameters for v2
/// step rows. See the published header for the field contracts and the pinned
/// transformation order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroSamplingParamsV2 {
    /// Filled by the caller: the evolution key. Must be `size_of::<Self>()`.
    pub struct_size: u32,
    /// Finite, > 0.
    pub temperature: c_float,
    /// In (0, 1].
    pub top_p: c_float,
    /// > 0; the caller's stop criterion, not read by the runtime.
    pub max_new_tokens: u32,
    /// Seeds the request's RNG once, at its first sampling row.
    pub seed: u32,
    /// <= 0: disabled.
    pub top_k: i32,
    /// In [0, 1]; <= 0: disabled.
    pub min_p: c_float,
    /// > 0 finite; 1.0: disabled.
    pub repeat_penalty: c_float,
    /// Finite; 0.0: disabled.
    pub frequency_penalty: c_float,
    /// Finite; 0.0: disabled.
    pub presence_penalty: c_float,
    /// Last N accepted tokens the penalties see; 0 = the whole history.
    pub penalty_window: u32,
    /// 0 = none.
    pub n_logit_bias: u32,
    /// `n_logit_bias` entries, each a valid token id.
    pub logit_bias_ids: *const i32,
    /// `n_logit_bias` finite values.
    pub logit_bias_values: *const c_float,
    /// NULL: unconstrained.
    pub grammar: *const RetroGrammar,
}

/// Mirror of `retro_step_row_v2`, versioned by `struct_size`: one row of a v2
/// step plan, same row contracts as [`RetroStepRow`] plus extended sampling.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroStepRowV2 {
    /// Filled by the caller: the evolution key. Must be `size_of::<Self>()`.
    pub struct_size: u32,
    /// Per-request state id; >= 0 required on sampling rows.
    pub request: i32,
    /// Sequence id in the context's KV pool.
    pub slot: i32,
    pub tokens: *const i32,
    pub n: u32,
    /// Absolute position of `tokens[0]`.
    pub pos0: i32,
    /// Request logits on the last token and sample it.
    pub sample: bool,
    /// Read when `sample` is set.
    pub sampling: RetroSamplingParamsV2,
    pub n_top_logprobs: u32,
    /// Also fill `sampled_logprob`.
    pub want_logprob: u8,
    /// Same contract as [`RetroStepRow::adapter`].
    pub adapter: i32,
}

/// Mirror of `retro_step_out_row_v2`: what one v2 step produced for one row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroStepOutRowV2 {
    /// Filled by the runtime.
    pub struct_size: u32,
    /// The emitted token; valid when `sampled` is set.
    pub token: i32,
    /// Temperature-1 policy logprob of `token` (unchanged contract).
    pub logprob: c_float,
    /// Top entries written at the row's slice of the top output buffers.
    pub n_top: u32,
    /// The reasoning budget forced `token`.
    pub forced: u8,
    /// A sample was produced for this row.
    pub sampled: u8,
    /// Post-transformation logprob of `token`; 0 when `want_logprob` was 0.
    pub sampled_logprob: c_float,
}

/// Safe handle to a `retro_grammar`: an owned GBNF string. Dropping it frees
/// the handle; the runtime copies the GBNF into the per-request sampler state
/// at the request's first sampling row, so a handle may be dropped as soon as
/// the step call that carried it has returned.
pub struct Grammar {
    raw: *mut RetroGrammar,
}

impl Grammar {
    /// The raw handle, for embedding in a `RetroSamplingParamsV2` row for the
    /// duration of one FFI call (see the struct's safety note above).
    pub fn as_ptr(&self) -> *mut RetroGrammar {
        self.raw
    }

    /// Converts a JSON schema to a GBNF grammar (`retro_grammar_from_json_schema`).
    pub fn from_json_schema(schema: &str) -> Result<Grammar, String> {
        let schema = std::ffi::CString::new(schema).map_err(|err| err.to_string())?;
        let raw = unsafe { retro_grammar_from_json_schema(schema.as_ptr()) };
        if raw.is_null() {
            return Err(last_error());
        }
        Ok(Grammar { raw })
    }

    /// Takes the GBNF text as-is (`retro_grammar_from_gbnf`).
    pub fn from_gbnf(gbnf: &str) -> Result<Grammar, String> {
        let gbnf = std::ffi::CString::new(gbnf).map_err(|err| err.to_string())?;
        let raw = unsafe { retro_grammar_from_gbnf(gbnf.as_ptr()) };
        if raw.is_null() {
            return Err(last_error());
        }
        Ok(Grammar { raw })
    }

    /// The built-in any-JSON grammar (`retro_grammar_json_object`).
    pub fn json_object() -> Grammar {
        let raw = unsafe { retro_grammar_json_object() };
        assert!(
            !raw.is_null(),
            "retro_grammar_json_object failed: {}",
            last_error()
        );
        Grammar { raw }
    }

    /// The owned GBNF text (`retro_grammar_gbnf`).
    pub fn gbnf(&self) -> String {
        unsafe {
            let ptr = retro_grammar_gbnf(self.raw);
            if ptr.is_null() {
                return String::new();
            }
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

impl Drop for Grammar {
    fn drop(&mut self) {
        unsafe { retro_grammar_free(self.raw) }
    }
}

/// Mirror of `retro_engine_memory_info`: KV-pool occupancy of a generation
/// context.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroEngineMemoryInfo {
    /// Filled by the runtime.
    pub struct_size: u32,
    /// Sequence slots of the context (n_seq_max).
    pub n_slots: u32,
    /// KV cells of the pool.
    pub cells_total: u64,
    /// Occupied cells: sum of the resident position spans of non-empty slots.
    pub cells_used: u64,
    /// Bytes of the attention KV buffers.
    pub kv_bytes: u64,
    /// Partial state bytes summed over all slots (recurrent state, plus SWA KV
    /// where the model has a sliding window).
    pub recurrent_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
/// `n_topk` sparse targets per position instead of one.
/// `labels` and `weights` then hold `n_rows * n_ctx * n_topk` values, entry `j`
/// of position `p` of row `r` at `((r * n_ctx + p) * n_topk + j)`. `0` and `1`
/// are the same one-target layout and the same run, bit for bit.
pub struct RetroWeightedDataset {
    pub tokens: *const i32,
    pub labels: *const i32,
    pub weights: *const c_float,
    pub n_rows: usize,
    pub n_ctx: u32,
    pub n_topk: u32,
}

#[repr(C)]
pub struct RetroPackedSequenceBatch {
    pub tokens: *const i32,
    pub labels: *const i32,
    pub weights: *const c_float,
    pub positions: *const i32,
    pub seq_offsets: *const usize,
    pub seq_ids: *const i32,
    pub n_tokens: usize,
    pub n_seq_ids: usize,
    pub n_sequences: u32,
    /// Same layout and meaning as [`RetroWeightedDataset::n_topk`].
    pub n_topk: u32,
}

/// Scope of an optimizer state slot, mirroring `RETRO_SLOT_SCOPE_*`.
///
/// Two namespaces rather than one list: a parameter slot is owned by the
/// tensor it updates, a shared slot by whatever the optimizer declares, and a
/// shared slot exists once per owner rather than once per parameter.
pub const SLOT_SCOPE_PARAMETER: i32 = 0;
pub const SLOT_SCOPE_SHARED: i32 = 1;

/// One persistent optimizer tensor: what owns it, what it is called inside the
/// optimizer's layout, and the exact payload a checkpoint round-trips.
///
/// Deliberately not a pair of momenta. AdamW happens to contribute `m` and `v`
/// per parameter; SGD contributes nothing and keeps a step counter anyway, and
/// an optimizer with block-shaped state contributes rows of other dtypes. Only
/// the enumeration is contract.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroOptimizerSlot {
    pub owner: [c_char; TENSOR_NAME_MAX],
    pub slot: [c_char; MODEL_INFO_NAME_MAX],
    pub type_name: [c_char; MODEL_INFO_NAME_MAX],
    pub ne: [i64; 4],
    pub n_elements: u64,
    pub n_bytes: u64,
}

impl Default for RetroOptimizerSlot {
    fn default() -> Self {
        Self {
            owner: [0; TENSOR_NAME_MAX],
            slot: [0; MODEL_INFO_NAME_MAX],
            type_name: [0; MODEL_INFO_NAME_MAX],
            ne: [0; 4],
            n_elements: 0,
            n_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroOptimizerState {
    pub iter: i64,
    pub has_persistent_state: bool,
    /// Whether the optimizer graph exists. Separate from
    /// `has_persistent_state`, which is false both for a cold optimizer and
    /// for one that keeps no state.
    pub graph_ready: bool,
    pub optimizer: i32,
    pub learning_rate: c_float,
    pub weight_decay: c_float,
    pub max_grad_norm: c_float,
    pub scheduler_step: u64,
    pub scheduler_total_steps: u64,
    pub last_learning_rate: c_float,
    /// AdamW's coefficients as the update step reads them. Reported, not
    /// configured: a checkpoint records the values that ran.
    pub adamw_beta1: c_float,
    pub adamw_beta2: c_float,
    pub adamw_eps: c_float,
    /// One of `RETRO_GEFEN_*`, and meaningless for any other optimizer. The
    /// name alone does not say which slot table was allocated, so the variant
    /// travels beside it.
    pub gefen_variant: i32,
    /// The chosen optimizer's own coefficients, reported the same way the
    /// AdamW three are: a checkpoint records the values that ran.
    pub muon_momentum: c_float,
    pub muon_ns_epsilon: c_float,
    pub muon_fallback_learning_rate: c_float,
    pub muon_ns_steps: u32,
    pub muon_nesterov: bool,
    pub gefen_beta1: c_float,
    pub gefen_beta2: c_float,
    pub gefen_eps: c_float,
    pub gefen_block_size: u32,
}

#[repr(C)]
pub struct RetroTrainer {
    _private: [u8; 0],
}

/// The inference engine handle: a mapped model with one forward-only context,
/// no optimizer. Opaque, like [`RetroTrainer`].
#[repr(C)]
pub struct RetroEngine {
    _private: [u8; 0],
}

/// One of `RETRO_ENGINE_KV_DTYPE_*`: the engine context's KV-cache storage.
pub const RETRO_ENGINE_KV_DTYPE_F32: c_int = 0;
pub const RETRO_ENGINE_KV_DTYPE_F16: c_int = 1;
pub const RETRO_ENGINE_KV_DTYPE_Q8_0: c_int = 2;
pub const RETRO_ENGINE_KV_DTYPE_Q4_0: c_int = 3;

/// Mirror of `retro_engine_config`. Versioned by `struct_size`: the runtime
/// reads only the prefix a caller's `struct_size` covers.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroEngineConfig {
    /// Filled by the caller: the evolution key. Must be `size_of::<Self>()`.
    pub struct_size: u32,
    /// Total KV cells across all sequences.
    pub n_ctx: u32,
    /// Sequence slots.
    pub n_seq_max: u32,
    /// Physical batch: prefill chunk width.
    pub n_batch: u32,
    /// Micro-batch: rows per emitting decode.
    pub n_ubatch: u32,
    /// One of `RETRO_ENGINE_KV_DTYPE_*`.
    pub kv_dtype: c_int,
    /// Request flash attention; required for a quantized `kv_dtype`.
    pub flash_attn: bool,
    /// One of the `RETRO_DEVICE_*` values.
    pub device: i32,
    /// 0 resolves like the trainer (RETRO_THREADS included).
    pub threads: u32,
    pub verbose: bool,
    /// One unified KV stream across all slots (0 or 1); see the C header.
    /// A u32 so the field lands past the old 40-byte layout and the runtime's
    /// struct_size versioning detects callers compiled before it existed.
    pub kv_unified: u32,
    /// One of `RETRO_EXPERT_PLACEMENT_*`. DEVICE (the default) is today's
    /// behaviour: every tensor follows the device offload.
    pub expert_placement: i32,
    /// HOST: MoE layers (counted from the end) whose expert banks stay in host
    /// memory; 0 = all of them.
    pub expert_host_layers: u32,
    /// HOST + GPU: budget of the MoE expert device cache; 0 = disabled.
    pub expert_device_cache_bytes: u64,
}

impl Default for RetroEngineConfig {
    fn default() -> Self {
        Self {
            struct_size: const { abi_size::<Self>() },
            n_ctx: 4096,
            n_seq_max: 8,
            n_batch: 512,
            n_ubatch: 512,
            kv_dtype: RETRO_ENGINE_KV_DTYPE_F16,
            flash_attn: true,
            device: 0, // RETRO_DEVICE_AUTO
            threads: 0,
            verbose: false,
            kv_unified: 1,
            expert_placement: RETRO_EXPERT_PLACEMENT_DEVICE,
            expert_host_layers: 0,
            expert_device_cache_bytes: 0,
        }
    }
}

/// Mirror of `RETRO_EXPERT_PLACEMENT_DEVICE`: every tensor follows the device
/// offload.
pub const RETRO_EXPERT_PLACEMENT_DEVICE: c_int = 0;
/// Mirror of `RETRO_EXPERT_PLACEMENT_HOST`: the expert banks of the chosen
/// layers stay in host memory.
pub const RETRO_EXPERT_PLACEMENT_HOST: c_int = 1;

/// Mirror of `RETRO_EXPERT_BANKS_MOE`: the model has at least one expert bank.
pub const RETRO_EXPERT_BANKS_MOE: u32 = 1;
/// Mirror of `RETRO_EXPERT_BANKS_VALIDATED`: the architecture is on the
/// validated list for explicit expert placement.
pub const RETRO_EXPERT_BANKS_VALIDATED: u32 = 2;

/// Mirrors `retro_expert_bank_desc`: one routed expert bank of one layer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RetroExpertBankDesc {
    pub layer: u32,
    pub role: [c_char; 16],
    pub tensor: RetroTensorDesc,
}

/// Mirrors `RETRO_EXPERT_CACHE_MAX_GROUPS`.
pub const EXPERT_CACHE_MAX_GROUPS: usize = 16;

/// Mirror of `retro_expert_cache_group`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroExpertCacheGroup {
    pub n_slots: i32,
    pub n_layers: i32,
    pub n_expert: i32,
    pub device_bytes: u64,
    pub n_pinned: i32,
    pub pin_limit: i32,
}

/// Mirror of `retro_expert_cache_stats`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroExpertCachePathStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetroExpertCacheStats {
    pub small: RetroExpertCachePathStats,
    pub large: RetroExpertCachePathStats,
    pub copy: RetroExpertCachePathStats,
    pub pin: RetroExpertCachePathStats,
    pub pin_revoked: u64,
    pub n_groups: i32,
    pub groups: [RetroExpertCacheGroup; EXPERT_CACHE_MAX_GROUPS],
}

pub type RetroTrainProgressCallback =
    unsafe extern "C" fn(u32, *const RetroTrainMetrics, *mut c_void) -> bool;
