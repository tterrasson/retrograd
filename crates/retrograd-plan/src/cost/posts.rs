//! The estimate as data: the line-item struct, the phase/post reporting view
//! published on the wire, and the measured report mapped onto the same shape.

use serde::Serialize;

use retrograd_core::MemoryReport;

use super::total;

/// Increment whenever a cost formula, a lifetime assumption *or a post
/// name* changes. Calibration keys include this value, so stale measurements
/// cannot silently correct a different model - and `dominant_posts` is
/// published on the wire, so a reader that keys on a post name must be able to
/// tell an answer from an older model version rather than silently miss a
/// renamed line.
pub const COST_MODEL_VERSION: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum EstimateOrigin {
    Exact,
    Analytical,
    Catalog,
    Calibrated,
    Measured,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum EstimateBound {
    Exact,
    Upper,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ResourcePost {
    pub name: &'static str,
    pub bytes: u64,
    pub origin: EstimateOrigin,
    pub bound: EstimateBound,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct PhaseResources {
    pub bytes: u64,
    pub posts: Vec<ResourcePost>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ResourceEstimate {
    pub cost_model_version: u32,
    pub persistent_device: PhaseResources,
    pub persistent_host: PhaseResources,
    pub optimizer_transient: PhaseResources,
    pub generation_transient: PhaseResources,
    pub kernel: PhaseResources,
    /// Common persistent allocations plus the larger mutually-exclusive phase.
    pub device_peak_bytes: u64,
    pub host_peak_bytes: u64,
    pub lower_bound_device_bytes: u64,
    pub upper_bound_device_bytes: u64,
}

/// The estimate, one field per line item.
///
/// The names that also exist in [`MemoryReport`] are spelled identically, so
/// `estimated` and `measured` can be subtracted field by field instead of
/// aligned. The fields with no measured
/// counterpart (`dequant_scratch_bytes`, the activation/logit split, the host
/// lines) are the estimate's own detail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct MemoryEstimate {
    pub model_weight_bytes: u64,
    /// The models held beside this one for the whole run: a distillation
    /// teacher, a fixed-reference anchor, or both. Separate from
    /// `model_weight_bytes` so an estimate can be compared with a
    /// `MemoryReport` byte by byte.
    pub co_resident_bytes: u64,
    /// Transient dequantization buffers the backend allocates for a quantized
    /// weight. Several GiB have been observed on CUDA.
    pub dequant_scratch_bytes: u64,
    pub optimizer_kv_bytes: u64,
    /// `activation_bytes + attention_bytes + logits_bytes`, the figure
    /// [`MemoryReport::optimizer_compute_bytes`] measures.
    pub optimizer_compute_bytes: u64,
    pub activation_bytes: u64,
    /// The materialized attention scores. The optimizer context has no flash
    /// attention on the differentiable path, so this term is real and grows
    /// with `n_ctx`.
    pub attention_bytes: u64,
    pub logits_bytes: u64,
    pub generation_kv_bytes: u64,
    pub generation_compute_bytes: u64,
    /// The resolved trainable set - LoRA factors today. Named for the role
    /// rather than for one policy, so a partial or hybrid estimate lands in the
    /// same posts instead of inventing parallel ones.
    pub trainable_parameter_bytes: u64,
    pub trainable_gradient_bytes: u64,
    /// Persistent optimizer state of that set: `8N` for AdamW, `0` for SGD,
    /// `4N` for a Muon-eligible matrix.
    pub optimizer_state_bytes: u64,
    /// Whether `trainable_parameter_bytes` is already inside
    /// `model_weight_bytes`, i.e. selected out of the loaded weights rather
    /// than allocated on top of them. The device rollup adds the parameters
    /// only when this is false.
    pub trainable_parameters_are_model_subset: bool,
    /// Prepared dataset rows: `tokens` and `labels`, `i32` each.
    pub host_dataset_bytes: u64,
    /// Rollout trajectories held for one update.
    pub host_rollout_bytes: u64,
}

impl MemoryEstimate {
    /// Everything drawn from the device budget.
    pub fn device_bytes(&self) -> u64 {
        total([
            self.model_weight_bytes,
            self.co_resident_bytes,
            self.dequant_scratch_bytes,
            self.optimizer_kv_bytes,
            self.optimizer_compute_bytes,
            self.generation_kv_bytes,
            self.generation_compute_bytes,
            self.trainable_parameter_bytes_on_top(),
            self.trainable_gradient_bytes,
            self.optimizer_state_bytes,
        ])
    }

    /// The trainable parameters *added* to the device budget: zero when they
    /// are a subset of the model weights already counted above. Never add
    /// `trainable_parameter_bytes` to `model_weight_bytes` directly.
    fn trainable_parameter_bytes_on_top(&self) -> u64 {
        if self.trainable_parameters_are_model_subset {
            0
        } else {
            self.trainable_parameter_bytes
        }
    }

    /// Everything drawn from the host budget.
    pub fn host_bytes(&self) -> u64 {
        total([self.host_dataset_bytes, self.host_rollout_bytes])
    }

    /// The line items, largest first, as `(name, bytes)`. What an
    /// `insufficient_memory` answer quotes so the caller sees *which* post
    /// overflows and by how much, not just that it does.
    pub fn dominant_posts(&self) -> Vec<(&'static str, u64)> {
        let mut posts = vec![
            ("model_weight_bytes", self.model_weight_bytes),
            ("dequant_scratch_bytes", self.dequant_scratch_bytes),
            ("optimizer_kv_bytes", self.optimizer_kv_bytes),
            ("activation_bytes", self.activation_bytes),
            ("attention_bytes", self.attention_bytes),
            ("logits_bytes", self.logits_bytes),
            ("generation_kv_bytes", self.generation_kv_bytes),
            ("generation_compute_bytes", self.generation_compute_bytes),
            (
                "trainable_parameter_bytes",
                self.trainable_parameter_bytes_on_top(),
            ),
            ("trainable_gradient_bytes", self.trainable_gradient_bytes),
            ("optimizer_state_bytes", self.optimizer_state_bytes),
            ("host_dataset_bytes", self.host_dataset_bytes),
            ("host_rollout_bytes", self.host_rollout_bytes),
        ];
        posts.retain(|(_, bytes)| *bytes > 0);
        // Ties broken by name: two posts of equal size must not reorder between
        // two identical resolutions (invariant 3, byte-identical output).
        posts.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(right.0)));
        posts
    }

    /// V2 lifetime-aware view of the same line items: which phase each post is
    /// reserved for, with its origin and its bound.
    ///
    /// The phases are a reporting split, not an exclusion: the runtime creates
    /// the generation context alongside the optimizer one and holds both for the
    /// trainer's lifetime, so `memory_totals` sums the two compute reserves and
    /// the device peak has to as well. Splitting them with `max` would let the
    /// resolver admit a rollout configuration the runtime then reports as over
    /// budget in phase 4.
    pub fn resources(&self) -> ResourceEstimate {
        let calibrated = |name, bytes| ResourcePost {
            name,
            bytes,
            origin: EstimateOrigin::Calibrated,
            bound: EstimateBound::Upper,
        };
        let analytical = |name, bytes| ResourcePost {
            name,
            bytes,
            origin: EstimateOrigin::Analytical,
            bound: EstimateBound::Upper,
        };
        let exact = |name, bytes| ResourcePost {
            name,
            bytes,
            origin: EstimateOrigin::Exact,
            bound: EstimateBound::Exact,
        };
        let phase = |posts: Vec<ResourcePost>| {
            let bytes = posts.iter().map(|post| post.bytes).sum();
            PhaseResources { bytes, posts }
        };

        // The co-resident models - a teacher, an anchor, a local judge's
        // snapshot engine - are persistent device memory like the run's own
        // weights, and the peak must carry them. The post is only listed when
        // it is non-zero, so an estimate without one is unchanged.
        let mut persistent_posts = vec![
            exact("model_weight_bytes", self.model_weight_bytes),
            analytical("optimizer_kv_bytes", self.optimizer_kv_bytes),
            analytical("generation_kv_bytes", self.generation_kv_bytes),
            analytical(
                "trainable_parameter_bytes",
                self.trainable_parameter_bytes_on_top(),
            ),
            analytical("trainable_gradient_bytes", self.trainable_gradient_bytes),
            analytical("optimizer_state_bytes", self.optimizer_state_bytes),
        ];
        if self.co_resident_bytes > 0 {
            persistent_posts.insert(1, analytical("co_resident_bytes", self.co_resident_bytes));
        }
        let persistent_device = phase(persistent_posts);
        let persistent_host = phase(vec![
            analytical("host_dataset_bytes", self.host_dataset_bytes),
            analytical("host_rollout_bytes", self.host_rollout_bytes),
        ]);
        let optimizer_transient = phase(vec![
            calibrated("dequant_scratch_bytes", self.dequant_scratch_bytes),
            calibrated("optimizer_compute_bytes", self.optimizer_compute_bytes),
        ]);
        let generation_transient = phase(vec![
            calibrated("dequant_scratch_bytes", self.dequant_scratch_bytes),
            calibrated("generation_compute_bytes", self.generation_compute_bytes),
        ]);
        let kernel = PhaseResources::default();
        // Both transients are live at once, and `dequant_scratch_bytes` appears
        // in both phase breakdowns because either graph may use it - it is one
        // buffer, so it is added once here.
        let transient_peak = self
            .dequant_scratch_bytes
            .saturating_add(self.optimizer_compute_bytes)
            .saturating_add(self.generation_compute_bytes)
            .saturating_add(kernel.bytes);
        let device_peak_bytes = persistent_device.bytes.saturating_add(transient_peak);
        ResourceEstimate {
            cost_model_version: COST_MODEL_VERSION,
            persistent_device,
            persistent_host: persistent_host.clone(),
            optimizer_transient,
            generation_transient,
            kernel,
            device_peak_bytes,
            host_peak_bytes: persistent_host.bytes,
            // The analytical estimate is intentionally an upper bound; without
            // a preflight there is no defensible tighter lower bound than the
            // exact persistent weights and trainable allocations.
            lower_bound_device_bytes: self
                .model_weight_bytes
                .saturating_add(self.trainable_parameter_bytes_on_top())
                .saturating_add(self.trainable_gradient_bytes)
                .saturating_add(self.optimizer_state_bytes),
            upper_bound_device_bytes: device_peak_bytes,
        }
    }
}

impl From<&MemoryReport> for MemoryEstimate {
    /// The measured counterpart, in the same shape. The posts the runtime does
    /// not separate (the activation/attention/logit split, the dequantization
    /// scratch, the host lines) stay zero rather than being invented.
    fn from(report: &MemoryReport) -> Self {
        Self {
            model_weight_bytes: report.model_weight_bytes,
            optimizer_kv_bytes: report.optimizer_kv_bytes,
            optimizer_compute_bytes: report.optimizer_compute_bytes,
            generation_kv_bytes: report.generation_kv_bytes,
            generation_compute_bytes: report.generation_compute_bytes,
            trainable_parameter_bytes: report.trainable_parameter_bytes,
            trainable_gradient_bytes: report.trainable_gradient_bytes,
            optimizer_state_bytes: report.optimizer_state_bytes,
            trainable_parameters_are_model_subset: report.trainable_parameters_are_model_subset,
            ..Default::default()
        }
    }
}
