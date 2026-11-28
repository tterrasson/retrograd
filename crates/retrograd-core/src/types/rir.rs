//! RIR contracts: probe ops, kernel implementation and reject reasons, dispatch mode, counters and the fused cross-entropy probe.

/// Ceiling on the number of sparse targets a position may carry, mirroring
/// `RETRO_FUSED_CE_K_MAX` / `GGML_FUSED_SPARSE_CE_K_MAX`. The bound is the
/// scratch the Vulkan and Metal kernels reserve per position, so it is part of
/// the operator's contract rather than a preference of this crate.
pub const FUSED_CE_K_MAX: usize = 64;
/// A single ggml training-backward op that can be run in isolation on a chosen
/// backend, for GPU-vs-CPU correctness testing via `probe_op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeOp {
    /// SILU backward: `dst = dy * s * (1 + x*(1-s))`, `s = sigmoid(x)`.
    /// `src0 = dy` (grad), `src1 = x` (forward input), same shape.
    SiluBack,
    /// RMS-norm backward. `src0 = dy` (grad), `src1 = x` (forward input), same
    /// shape; `params[0] = eps`. Output shape == `src0`.
    RmsNormBack,
    /// Out-prod / weight-gradient GEMM: `dst[i0,i1] = Σ_k src0[i0,k]·src1[i1,k]`
    /// per batch. Output shape is `[src0.ne0, src1.ne0,...]`, so size the output
    /// buffer accordingly.
    OutProd,
    /// Soft-max backward: `dx = (dy - dot(y, dy)) * y * scale` per row.
    /// `src0 = dy` (grad of softmax output), `src1 = y` (softmax output), same
    /// shape; `params[0] = scale`, `params[1] = max_bias` (must be 0).
    SoftMaxBack,
    /// Cross-entropy loss forward: `src0 = logits`, `src1 = labels` (same
    /// shape); output is a single scalar (`out_len = 1`).
    CrossEntropyLoss,
    /// Cross-entropy loss backward: `src0 = grad` of the loss (scalar, shape
    /// `[1,1,1,1]`), `src1 = logits`, `src2 = labels`. Output has the logits
    /// shape.
    CrossEntropyLossBack,
    /// Get-rows backward (scatter-add): `src0 = grad rows [n_embd, n_rows]`,
    /// `src1 = row indices` as floats (cast to i32 internally, shape
    /// `[n_rows,1,1,1]`), `src2 = shape template [n_embd, n_vocab]` (data
    /// unused). Output has the `src2` shape; duplicate indices accumulate.
    GetRowsBack,
    /// Out-prod with a Q8_0-quantized `src0` (the activation-gradient case
    /// where `src0` is a quantized model weight). `src0` is passed as F32 and
    /// quantized to Q8_0 internally, so both backends dequantize identical
    /// blocks; `ne_src0[0]` must be a multiple of 32 (the Q8_0 block size).
    OutProdQ80,
    /// Out-prod with a Q5_0-quantized `src0`.
    OutProdQ50,
    /// Out-prod with a Q4_0-quantized `src0`.
    OutProdQ40,
    /// Out-prod with a Q4_1-quantized `src0`.
    OutProdQ41,
    /// Out-prod with a Q5_1-quantized `src0`.
    OutProdQ51,
    /// Out-prod with a Q2_K-quantized `src0` (256-value blocks).
    OutProdQ2K,
    /// Out-prod with a Q3_K-quantized `src0` (256-value blocks).
    OutProdQ3K,
    /// Out-prod with a Q4_K-quantized `src0` (256-value blocks).
    OutProdQ4K,
    /// Out-prod with a Q5_K-quantized `src0` (256-value blocks).
    OutProdQ5K,
    /// Out-prod with a Q6_K-quantized `src0` (256-value blocks).
    OutProdQ6K,
    /// SSM convolution backward; `src2` is the convolution-output gradient.
    SsmConvBack,
    /// SSM scan backward probe; see `retro_probe_op` for its packed input.
    SsmScanBack,
    /// One AdamW update of an F16 parameter with F32 gradient and moments.
    /// `params = [learning_rate, weight_decay]` and output shape == `src0`.
    /// `src2`, when given, holds the single gradient-clipping scale the kernel
    /// folds into the gradient; it defaults to 1.
    OptStepAdamwF16,
    /// Streaming Vulkan Flash Attention backward (packed probe ABI).
    FlashAttnBack,
    /// L2-norm backward. `src0 = dy` (grad), `src1 = x` (forward input), same
    /// shape; `params[0] = eps`. Output shape == `src0`.
    L2NormBack,
    /// Gated delta net (Qwen3-Next / KDA) backward probe; see
    /// `retro_probe_op` for its packed input layout.
    GatedDeltaNetBack,
    /// Recurrent-state rollback snapshot gather. `src0 = conv_input`
    /// `[kernel_m1 + n_seq_tokens, n_channels, n_seqs]`,
    /// `params = [kernel_m1, K]`; `src1` is ignored but must be non-null.
    /// Output shape is `[kernel_m1 * n_channels, n_seqs, K]`.
    ConvRsGather,
    /// Repeat backward: `src0` is the broadcast gradient, `src1` the shape
    /// template it reduces onto (its data is unused, only its shape). Every
    /// `src1` dimension must divide the matching `src0` one. Output has the
    /// `src1` shape.
    RepeatBack,
    /// Out-prod with a non-F32 `src0`, the type given by `params[0]` as a
    /// `ggml_type` id; enumerate the valid ids with `retrograd_engine::dequant_types`.
    /// BF16 (30) is accepted beside them, and refused with an error on a backend
    /// that does not decode it.
    /// Supersedes the `OutProd<T>` variants above, which remain for the
    /// existing targeted tests: one op parameterized by type rather than one
    /// variant per type, so a type added to `GGML_RETRO_DEQUANT_TYPES` needs no new
    /// ABI. `src0` is passed as F32 and converted internally, so both backends
    /// decode identical bytes; `ne_src0[0]` must be a multiple of the type's block
    /// size (and of 16, which every block size here already implies).
    OutProdQuant,
    /// Inclusive prefix sum along `ne0`. `src0 = x`; `src1` is ignored but must
    /// be passed (the probe ABI always carries two inputs). Output shape ==
    /// `src0`. The second op with a RIR variant.
    Cumsum,
    /// One AdamW update of a BF16 parameter; same inputs as
    /// [`ProbeOp::OptStepAdamwF16`]. A separate variant because the kernels
    /// are separate.
    OptStepAdamwBf16,
    /// One SGD update of an F16 parameter; same inputs as
    /// [`ProbeOp::OptStepAdamwF16`]. SGD keeps no moments, so `src2`'s
    /// clipping scale is multiplied into the gradient rather than folded
    /// into the coefficients.
    OptStepSgdF16,
    /// One SGD update of a BF16 parameter.
    OptStepSgdBf16,
    /// The store cast alone: `CPY F32 -> F16` on the active device. `src0` is
    /// the F32 source, `src1` is ignored but must be passed. The output is
    /// `2N`: the device's stored values widened back, then the `ggml-impl.h`
    /// reference conversion's, widened the same way. A half-precision value
    /// widens exactly, so equality of the two halves is equality of the stored
    /// bits.
    CastStoreF16,
    /// The same cast into a BF16 store.
    CastStoreBf16,
    /// Add `src1` into a slice of `src0`, preserving the rest of `src0`.
    /// `params[0]` is the slice offset in F32 elements; strides follow `src0`.
    Acc,
}

impl ProbeOp {
    pub fn id(self) -> i32 {
        match self {
            ProbeOp::SiluBack => 1,
            ProbeOp::RmsNormBack => 2,
            ProbeOp::OutProd => 3,
            ProbeOp::SoftMaxBack => 4,
            ProbeOp::CrossEntropyLoss => 5,
            ProbeOp::CrossEntropyLossBack => 6,
            ProbeOp::GetRowsBack => 7,
            ProbeOp::OutProdQ80 => 8,
            ProbeOp::OutProdQ50 => 9,
            ProbeOp::SsmConvBack => 10,
            ProbeOp::SsmScanBack => 11,
            ProbeOp::OutProdQ2K => 12,
            ProbeOp::OutProdQ3K => 13,
            ProbeOp::OutProdQ4K => 14,
            ProbeOp::OutProdQ5K => 15,
            ProbeOp::OutProdQ6K => 16,
            ProbeOp::OutProdQ40 => 17,
            ProbeOp::OutProdQ41 => 18,
            ProbeOp::OutProdQ51 => 19,
            ProbeOp::OptStepAdamwF16 => 20,
            ProbeOp::FlashAttnBack => 21,
            ProbeOp::L2NormBack => 22,
            ProbeOp::GatedDeltaNetBack => 23,
            ProbeOp::ConvRsGather => 24,
            ProbeOp::RepeatBack => 25,
            ProbeOp::OutProdQuant => 26,
            ProbeOp::Cumsum => 27,
            ProbeOp::OptStepAdamwBf16 => 28,
            ProbeOp::OptStepSgdF16 => 29,
            ProbeOp::OptStepSgdBf16 => 30,
            ProbeOp::CastStoreF16 => 31,
            ProbeOp::CastStoreBf16 => 32,
            ProbeOp::Acc => 33,
        }
    }
}

/// Which kernel implementation a probe asks for, and which one ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelImpl {
    /// Whatever the configured RIR mode selects; a rejected contract falls back
    /// to the native kernel before launch and is reported, never hidden.
    Auto,
    /// Force the native kernel for this run, whatever the configured mode is.
    Native,
    /// Require the RIR variant. The probe fails instead of falling back, so a
    /// green "RIR" test cannot be exercising the native kernel.
    Rir,
}

impl KernelImpl {
    pub fn id(self) -> i32 {
        match self {
            KernelImpl::Auto => 0,
            KernelImpl::Native => 1,
            KernelImpl::Rir => 2,
        }
    }

    pub fn from_id(id: i32) -> Option<Self> {
        match id {
            0 => Some(KernelImpl::Auto),
            1 => Some(KernelImpl::Native),
            2 => Some(KernelImpl::Rir),
            _ => None,
        }
    }
}

/// Buckets `RirCounters::reject_by_reason` carries: one per [`KernelReject`]
/// value, `Matched` included. Mirrors `RETRO_KERNEL_REJECT_COUNT` in
/// `retro_lora_train.h` and `GGML_RIR_REJECT_COUNT` in ggml.
pub const KERNEL_REJECT_COUNT: usize = 14;

/// Why a RIR variant did not run. Mirrors `ggml_rir_reject`; the values are ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelReject {
    /// The contract matched. Paired with [`KernelImpl::Native`] it means the
    /// mode did not dispatch (observe), or the op has no registered variant.
    Matched,
    WrongOp,
    Dtype,
    Rank,
    Shape,
    Stride,
    QuantBlock,
    IntegerRange,
    MissingFeature,
    Pipeline,
    PolicyNative,
    DeviceGrid,
    DeviceAlignment,
    /// The node names a member of an op family no registered kernel writes.
    OpVariant,
    /// A value this build does not know; carried through rather than dropped.
    Unknown(i32),
}

impl KernelReject {
    pub fn from_id(id: i32) -> Self {
        match id {
            0 => KernelReject::Matched,
            1 => KernelReject::WrongOp,
            2 => KernelReject::Dtype,
            3 => KernelReject::Rank,
            4 => KernelReject::Shape,
            5 => KernelReject::Stride,
            6 => KernelReject::QuantBlock,
            7 => KernelReject::IntegerRange,
            8 => KernelReject::MissingFeature,
            9 => KernelReject::Pipeline,
            10 => KernelReject::PolicyNative,
            11 => KernelReject::DeviceGrid,
            12 => KernelReject::DeviceAlignment,
            13 => KernelReject::OpVariant,
            other => KernelReject::Unknown(other),
        }
    }
}

/// What a probe run actually did. See `retrograd_engine::probe_op_ex`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelRunInfo {
    pub requested: KernelImpl,
    /// Always [`KernelImpl::Native`] or [`KernelImpl::Rir`], never `Auto`.
    pub executed: KernelImpl,
    pub reject: KernelReject,
    /// `variant_id` of the RIR variant that ran; empty when native ran.
    pub variant: String,
}

/// The RIR activation policy. Fixed before any backend
/// context is created, because the mode is what decides which pipelines get
/// built; changing it afterwards could only make a report lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RirMode {
    /// Native path only. The default, and it must stay the same default as the
    /// runtime's (`retro_lora_train.h`: `RETRO_RIR_MODE_OFF` is what
    /// `retro_runtime_config` starts from). This value is what a profile falls
    /// back to when nobody probed the engine, so disagreeing with the runtime
    /// would make a plan claim `prefer` for a run that executes `off`. Flipping
    /// it is a live open point with an unmet prerequisite (changing the default
    /// from `off` to `prefer`) - not a default to change on the Rust side alone.
    #[default]
    Off,
    /// Decide eligibility and count it, but always run the native kernel.
    Observe,
    /// Run the RIR variant when the contract matches; fall back before launch.
    Prefer,
    /// `Prefer` plus a graph preflight: a backend refuses to run a graph in
    /// which any node with an integrated `(op, backend)` is outside its
    /// variant's contract, instead of falling back to the native kernel. The
    /// failure surfaces as an error before anything is encoded, so
    /// `native_dispatched` stays at zero.
    ///
    /// Only nodes the registry actually targets are required: an op with no
    /// variant on that backend, or one the policy table pins to native, still
    /// runs natively under `Require`.
    Require,
}

impl RirMode {
    pub fn id(self) -> i32 {
        match self {
            RirMode::Off => 0,
            RirMode::Observe => 1,
            RirMode::Prefer => 2,
            RirMode::Require => 3,
        }
    }

    /// Anything unrecognized maps to `Off`: an unknown policy must never
    /// silently enable a variant.
    pub fn from_i32(value: i32) -> Self {
        match value {
            1 => RirMode::Observe,
            2 => RirMode::Prefer,
            3 => RirMode::Require,
            _ => RirMode::Off,
        }
    }
}

/// Snapshot of the process-wide RIR dispatch counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RirCounters {
    /// Configured mode: 0 off, 1 observe, 2 prefer, 3 require.
    pub mode: i32,
    /// Ops with a registered variant that reached a dispatch site.
    pub ops_seen: u64,
    /// Of those, how many matched the variant's contract.
    pub rir_eligible: u64,
    /// Of those, how many were actually encoded as the RIR pipeline.
    pub rir_dispatched: u64,
    /// Native kernel ran for an op that has a variant.
    pub native_dispatched: u64,
    pub fallback_contract: u64,
    pub fallback_feature: u64,
    pub fallback_pipeline: u64,
    /// The same rejections bucketed by [`KernelReject`] discriminant, in the
    /// enum's declaration order. The aggregates above say how much fell back;
    /// this says what to widen first on a real graph.
    pub reject_by_reason: [u64; KERNEL_REJECT_COUNT],
}

/// Loss and grad-of-`h` from both the full-vocab path and the fused/tiled
/// reference, for the same inputs. See `fused_sparse_ce_probe`.
#[derive(Debug, Clone)]
pub struct FusedCeProbe {
    /// Scalar loss from the current path (`mul_mat` → weighted cross-entropy).
    pub loss_full: f32,
    /// Scalar loss from the fused/tiled reference.
    pub loss_fused: f32,
    /// `d loss / d h` (`[n_embd, n_tokens]`, token-major) from the full path.
    pub grad_h_full: Vec<f32>,
    /// `d loss / d h` from the fused/tiled reference.
    pub grad_h_fused: Vec<f32>,
}

/// Projection-head storage exercised by the fused path in `fused_sparse_ce_probe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedCeWeightType {
    /// Full-precision head.
    F32,
    /// Q8_0-quantized head (the fused operator dequantizes each row on the fly).
    Q8_0,
    /// Q6_K-quantized head - the type of a tied `token_embd`/`output` weight in
    /// common k-quant models (e.g. Qwen3 Q4_K_M).
    Q6K,
    /// Q4_0-quantized head - a legacy quant (block 32, `QUANT_R == 2`), exercising
    /// the other dequant interleave of the generic path.
    Q4_0,
    /// Q4_K-quantized head (k-quant, block 256).
    Q4K,
    /// Q5_K-quantized head (k-quant, block 256).
    Q5K,
    /// F16 head (converted to F32 for the CPU oracle).
    F16,
    /// Any head type, named by its raw `ggml_type` id. Lets a test sweep every
    /// entry of `retrograd_engine::dequant_types` without a variant per type; the
    /// named variants above stay for the readable targeted tests.
    Ggml(i32),
}

impl FusedCeWeightType {
    pub fn id(self) -> i32 {
        match self {
            FusedCeWeightType::F32 => 0,
            FusedCeWeightType::Q8_0 => 1,
            FusedCeWeightType::Q6K => 2,
            FusedCeWeightType::Q4_0 => 3,
            FusedCeWeightType::Q4K => 4,
            FusedCeWeightType::Q5K => 5,
            FusedCeWeightType::F16 => 6,
            // Must match RETRO_FUSED_CE_W_TYPE_GGML_BASE in retro_lora_train.h.
            FusedCeWeightType::Ggml(type_id) => Self::GGML_BASE + type_id,
        }
    }

    /// Offset that distinguishes a raw `ggml_type` id from the shorthand wire
    /// values above.
    pub const GGML_BASE: i32 = 1000;
}
