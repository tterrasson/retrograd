//! Keyword-argument parsing: every string and dict the Python side passes in
//! is resolved here, through the same parsers and defaults the TOML frontend
//! uses so both sides share the same refusals.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use retrograd::config::{GefenToml, MuonToml, OptimizerToml, build_optimizer};
use retrograd::dataset::DataFormat;
use retrograd::{
    CheckpointDtype, Device, FeatureDtype, GenerationKvDtype, ImportanceSamplingLevel, KvDtype,
    LayerRange, LrScheduler, MasterWeights, OptimizerKind, RewardMode, RewardProtocol,
    TrainablePolicy, TrainableSelector,
};

use crate::error::python_error;

pub(crate) fn parse_device(value: &str) -> PyResult<Device> {
    value.parse().map_err(python_error)
}

pub(crate) fn parse_kv_dtype(value: &str) -> PyResult<KvDtype> {
    match value.trim().to_ascii_lowercase().as_str() {
        "f32" => Ok(KvDtype::F32),
        "f16" => Ok(KvDtype::F16),
        _ => Err(PyValueError::new_err(format!(
            "unknown kv_dtype '{value}'; use f32 or f16"
        ))),
    }
}

/// Storage of the fast sampling context's KV cache. The quantized types halve
/// (`q8_0`) or quarter (`q4_0`) the cache that grows with `context_size *
/// generation_concurrency`, at the cost of sampling further from the trained
/// policy (see `GenerationKvDtype`).
pub(crate) fn parse_generation_kv_dtype(value: &str) -> PyResult<GenerationKvDtype> {
    match value.trim().to_ascii_lowercase().as_str() {
        "f16" => Ok(GenerationKvDtype::F16),
        "q8_0" => Ok(GenerationKvDtype::Q8_0),
        "q4_0" => Ok(GenerationKvDtype::Q4_0),
        _ => Err(PyValueError::new_err(format!(
            "unknown generation_kv_dtype '{value}'; use f16, q8_0, or q4_0"
        ))),
    }
}

/// Precision the gradient-checkpoint activations are held in. `f32` inserts no
/// casts and keeps the recompute bit-exact; the 16-bit options trade real gradient
/// fidelity for memory (see `CheckpointDtype`).
pub(crate) fn parse_checkpoint_dtype(value: &str) -> PyResult<CheckpointDtype> {
    match value.trim().to_ascii_lowercase().as_str() {
        "f32" => Ok(CheckpointDtype::F32),
        "f16" => Ok(CheckpointDtype::F16),
        "bf16" => Ok(CheckpointDtype::Bf16),
        _ => Err(PyValueError::new_err(format!(
            "unknown checkpoint_dtype '{value}'; use f32, f16, or bf16"
        ))),
    }
}

/// Whether half-precision base weights are trained through an F32 master copy.
/// `auto` keeps one exactly when a marked base tensor is half precision, which
/// is the only case it changes anything (see `MasterWeights`).
pub(crate) fn parse_master_weights(value: &str) -> PyResult<MasterWeights> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(MasterWeights::Auto),
        "f32" => Ok(MasterWeights::F32),
        "off" => Ok(MasterWeights::Off),
        _ => Err(PyValueError::new_err(format!(
            "unknown master_weights '{value}'; use auto, f32, or off"
        ))),
    }
}

/// Precision the PPO critic's host-side feature matrix is stored in. `f32` keeps
/// the hidden states as the runtime produced them; the 16-bit options halve the
/// run's largest host allocation and round the rows the value head regresses on
/// (see `FeatureDtype`).
pub(crate) fn parse_feature_dtype(value: &str) -> PyResult<FeatureDtype> {
    match value.trim().to_ascii_lowercase().as_str() {
        "f32" => Ok(FeatureDtype::F32),
        "f16" => Ok(FeatureDtype::F16),
        "bf16" => Ok(FeatureDtype::Bf16),
        _ => Err(PyValueError::new_err(format!(
            "unknown feature_dtype '{value}'; use f32, f16, or bf16"
        ))),
    }
}

/// How the reward command is spoken to. Same two spellings as the TOML
/// `reward_mode`, and the same default: one persistent worker for the loop.
pub(crate) fn parse_reward_protocol(mode: &str, timeout_seconds: u64) -> PyResult<RewardProtocol> {
    let mode = match mode.trim().to_ascii_lowercase().as_str() {
        "persistent" => RewardMode::Persistent,
        "oneshot" | "one_shot" => RewardMode::OneShot,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown reward_mode '{other}'; use persistent or oneshot"
            )));
        }
    };
    if timeout_seconds == 0 {
        return Err(PyValueError::new_err(
            "reward_timeout_seconds must be greater than zero",
        ));
    }
    Ok(RewardProtocol {
        mode,
        timeout: std::time::Duration::from_secs(timeout_seconds),
    })
}

/// Same spellings as the TOML `importance_sampling_level`.
pub(crate) fn parse_importance_sampling_level(value: &str) -> PyResult<ImportanceSamplingLevel> {
    let value = value.trim().to_ascii_lowercase();
    ImportanceSamplingLevel::ALL
        .iter()
        .copied()
        .find(|level| level.as_str() == value)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown importance_sampling_level '{value}'; use token or sequence"
            ))
        })
}

pub(crate) fn parse_scheduler(value: &str) -> PyResult<LrScheduler> {
    match value.trim().to_ascii_lowercase().as_str() {
        "constant" => Ok(LrScheduler::Constant),
        "linear" => Ok(LrScheduler::Linear),
        "cosine" => Ok(LrScheduler::Cosine),
        _ => Err(PyValueError::new_err(format!(
            "unknown scheduler '{value}'; use constant, linear, or cosine"
        ))),
    }
}

/// The optimizer the run's update step builds. An unknown name is refused
/// rather than substituted.
pub(crate) fn parse_optimizer(value: &str) -> PyResult<OptimizerKind> {
    OptimizerKind::parse(value).map_err(python_error)
}

/// One `[optimizer.<name>]` section, as a dict of TOML keys. Unknown keys
/// are refused rather than ignored.
struct OptimizerSection<'py> {
    name: &'static str,
    dict: Bound<'py, pyo3::types::PyDict>,
}

impl<'py> OptimizerSection<'py> {
    fn new(
        name: &'static str,
        dict: Bound<'py, pyo3::types::PyDict>,
        known: &[&str],
    ) -> PyResult<Self> {
        for key in dict.keys() {
            let key: String = key.extract()?;
            if !known.contains(&key.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "unknown {name} option '{key}'; known options are {}",
                    known.join(", ")
                )));
            }
        }
        Ok(Self { name, dict })
    }

    /// `None` and a missing key are the same: the row keeps the declared
    /// default.
    fn item(&self, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(self.dict.get_item(key)?.filter(|value| !value.is_none()))
    }

    fn wrong_type(&self, key: &str, expected: &str) -> PyErr {
        PyValueError::new_err(format!("{}.{key} must be {expected}", self.name))
    }

    fn get_f32(&self, key: &str) -> PyResult<Option<f32>> {
        match self.item(key)? {
            None => Ok(None),
            Some(value) => value
                .extract::<f32>()
                .map(Some)
                .map_err(|_| self.wrong_type(key, "a number")),
        }
    }

    fn get_bool(&self, key: &str) -> PyResult<Option<bool>> {
        match self.item(key)? {
            None => Ok(None),
            Some(value) => value
                .extract::<bool>()
                .map(Some)
                .map_err(|_| self.wrong_type(key, "a bool")),
        }
    }

    fn get_u32(&self, key: &str) -> PyResult<Option<u32>> {
        match self.item(key)? {
            None => Ok(None),
            Some(value) => value
                .extract::<u32>()
                .map(Some)
                .map_err(|_| self.wrong_type(key, "a non-negative integer")),
        }
    }

    fn get_u64(&self, key: &str) -> PyResult<Option<u64>> {
        match self.item(key)? {
            None => Ok(None),
            Some(value) => value
                .extract::<u64>()
                .map(Some)
                .map_err(|_| self.wrong_type(key, "a non-negative integer")),
        }
    }

    fn get_string(&self, key: &str) -> PyResult<Option<String>> {
        match self.item(key)? {
            None => Ok(None),
            Some(value) => value
                .extract::<String>()
                .map(Some)
                .map_err(|_| self.wrong_type(key, "a string")),
        }
    }
}

const MUON_OPTIONS: [&str; 5] = [
    "momentum",
    "nesterov",
    "ns_steps",
    "ns_epsilon",
    "fallback_learning_rate",
];

const GEFEN_OPTIONS: [&str; 9] = [
    "variant",
    "block_size",
    "min_numel",
    "codebook",
    "codebook_levels",
    "partition",
    "beta1",
    "beta2",
    "eps",
];

/// The chosen optimizer with its layout resolved and the vector its update
/// reads, built by the same function the TOML frontend calls so both sides
/// share the same refusals.
pub(crate) fn resolve_optimizer(
    optimizer: &str,
    muon: Option<&Bound<'_, pyo3::types::PyDict>>,
    gefen: Option<&Bound<'_, pyo3::types::PyDict>>,
    learning_rate: f32,
    weight_decay: f32,
    max_grad_norm: f32,
) -> PyResult<(OptimizerKind, retrograd::HyperparameterVector)> {
    let chosen = parse_optimizer(optimizer)?;
    let muon = match muon {
        None => None,
        Some(dict) => {
            let section = OptimizerSection::new("muon", dict.clone(), &MUON_OPTIONS)?;
            Some(MuonToml {
                momentum: section.get_f32("momentum")?,
                nesterov: section.get_bool("nesterov")?,
                ns_steps: section.get_u32("ns_steps")?,
                ns_epsilon: section.get_f32("ns_epsilon")?,
                fallback_learning_rate: section.get_f32("fallback_learning_rate")?,
            })
        }
    };
    let gefen = match gefen {
        None => None,
        Some(dict) => {
            let section = OptimizerSection::new("gefen", dict.clone(), &GEFEN_OPTIONS)?;
            Some(GefenToml {
                variant: section.get_string("variant")?,
                block_size: section.get_u64("block_size")?,
                min_numel: section.get_u64("min_numel")?,
                codebook: section.get_string("codebook")?,
                codebook_levels: section.get_u64("codebook_levels")?,
                partition: section.get_string("partition")?,
                beta1: section.get_f32("beta1")?,
                beta2: section.get_f32("beta2")?,
                eps: section.get_f32("eps")?,
            })
        }
    };
    let section = OptimizerToml { muon, gefen };
    let resolved = build_optimizer(
        Some(&section),
        chosen,
        learning_rate,
        weight_decay,
        max_grad_norm,
    )
    .map_err(python_error)?;
    Ok((resolved.kind, resolved.hyperparameters))
}

/// Parses the base-weight policy and its selection, refusing a selection the
/// policy would ignore rather than silently dropping it.
pub(crate) fn parse_trainable(
    policy: &str,
    layers: &str,
    modules: Vec<String>,
    norms: bool,
    biases: bool,
    output_head: bool,
) -> PyResult<(TrainablePolicy, TrainableSelector)> {
    let policy = TrainablePolicy::parse(policy).map_err(python_error)?;
    let selector = TrainableSelector {
        layers: LayerRange::parse(layers).map_err(python_error)?,
        modules,
        norms,
        biases,
        output_head,
    };
    let selects = !selector.is_empty() || selector.layers != LayerRange::All;
    match policy {
        TrainablePolicy::Lora if selects => Err(PyValueError::new_err(
            "trainable_policy = 'lora' trains no base tensor: drop the trainable_* \
             selectors, or ask for 'partial' or 'hybrid'",
        )),
        TrainablePolicy::Full if selects => Err(PyValueError::new_err(
            "trainable_policy = 'full' trains every supported eligible tensor and takes \
             no selectors: use 'partial' to narrow it",
        )),
        TrainablePolicy::Lora | TrainablePolicy::Full => Ok((policy, TrainableSelector::default())),
        TrainablePolicy::Partial | TrainablePolicy::Hybrid if selector.is_empty() => {
            Err(PyValueError::new_err(format!(
                "trainable_policy = '{policy}' selects nothing: set at least one of \
                 trainable_modules, trainable_norms, trainable_biases or \
                 trainable_output_head"
            )))
        }
        TrainablePolicy::Hybrid if !selector.modules.is_empty() || selector.output_head => {
            Err(PyValueError::new_err(
                "trainable_policy = 'hybrid' permits only base norms and biases beside the \
                 adapter: trainable_modules and trainable_output_head are not supported \
                 with it",
            ))
        }
        TrainablePolicy::Partial | TrainablePolicy::Hybrid => Ok((policy, selector)),
    }
}

pub(crate) fn parse_format(value: &str) -> PyResult<DataFormat> {
    match value {
        "text" => Ok(DataFormat::Text),
        "chat_jsonl" => Ok(DataFormat::ChatJsonl),
        _ => Err(PyValueError::new_err(format!(
            "unknown dataset format '{value}'; use text or chat_jsonl"
        ))),
    }
}
