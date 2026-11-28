//! Harness shared by the `f16_base_training_*` integration binaries: the
//! storage/fixture matrix the lanes iterate over and the per-case,
//! per-device drivers, the training document builder, the checkpoint
//! metadata/compatibility scaffolding, and the byte decoders, the ulp grid
//! and the parameter/gradient readers the admission, master-copy, rounding,
//! parity, stability and resume cases compare against.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use retrograd::checkpoint;
use retrograd::{
    BaseDtypeCapability, CheckpointMetadata, Device, MasterWeights, OptimizerKind, ProbeOp,
    TensorDtype, TrainConfig, TrainablePolicy, TrainableRunConfig, TrainableSelector, TrainableSet,
    Trainer, base_dtype_capability, resolve_base, tensor_inventory,
};

pub const TEXT: &str = concat!(
    "The quick brown fox jumps over the lazy dog. ",
    "Pack my box with five dozen liquor jugs. ",
    "How vexingly quick daft zebras jump! ",
    "Sphinx of black quartz, judge my vow. ",
);

/// One training row of the generated fixtures: one context plus the label
/// shift, and therefore exactly one optimizer step.
pub const ONE_ROW_TOKENS: usize = 257;

/// The tensors both parity runs train: two attention projections in the middle
/// of the stack, matrices rather than vectors (the generator keeps every
/// vector F32), and far enough from the head that the gradient reaching them
/// has been through something.
pub const PARITY_MODULES: [&str; 2] = ["attn_q", "attn_v"];

macro_rules! f32_fixture {
    () => {
        match common::tiny_model_path_if_available() {
            Some(model) => model,
            None => {
                eprintln!("skipping: generated fixture not available");
                return;
            }
        }
    };
}

pub(crate) use f32_fixture;

/// One storage precision the lane asks its four questions of, with the
/// control those questions are answered against.
///
/// The F16 and BF16 grids are not nested, so each storage carries its own
/// control rather than sharing the F32 fixture.
pub struct Storage {
    pub dtype: TensorDtype,
    model: fn() -> Option<PathBuf>,
    control: fn() -> Option<PathBuf>,
}

pub fn storages() -> Vec<Storage> {
    vec![
        Storage {
            dtype: TensorDtype::F16,
            model: super::tiny_f16_model_path_if_available,
            control: super::tiny_model_path_if_available,
        },
        Storage {
            dtype: TensorDtype::BF16,
            model: super::tiny_bf16_model_path_if_available,
            control: super::tiny_bf16_control_model_path_if_available,
        },
    ]
}

/// The optimizers whose update step writes a half-precision parameter; Muon
/// and Gefen are F32-only and the refusal test covers them.
pub fn optimizers() -> [OptimizerKind; 2] {
    [OptimizerKind::AdamW, OptimizerKind::Sgd]
}

impl Storage {
    /// The fixture pair, or `None` with a skip printed: a missing fixture
    /// cannot run the lane, and that is not a failure.
    pub fn pair(&self) -> Option<(PathBuf, PathBuf)> {
        match ((self.model)(), (self.control)()) {
            (Some(model), Some(control)) => Some((model, control)),
            _ => {
                eprintln!("skipping: the {} fixture pair is not available", self.dtype);
                None
            }
        }
    }

    /// The update step driven on its own, without a model: one probe id per
    /// (optimizer, storage), because that is one kernel each.
    pub fn probe(&self, optimizer: OptimizerKind) -> ProbeOp {
        match (optimizer, &self.dtype) {
            (OptimizerKind::Sgd, TensorDtype::BF16) => ProbeOp::OptStepSgdBf16,
            (OptimizerKind::Sgd, _) => ProbeOp::OptStepSgdF16,
            (_, TensorDtype::BF16) => ProbeOp::OptStepAdamwBf16,
            (_, _) => ProbeOp::OptStepAdamwF16,
        }
    }

    /// The store cast alone, without an optimizer: the second node of a
    /// master-copy step.
    pub fn cast_probe(&self) -> ProbeOp {
        match &self.dtype {
            TensorDtype::BF16 => ProbeOp::CastStoreBf16,
            _ => ProbeOp::CastStoreF16,
        }
    }
}

pub fn selector() -> TrainableSelector {
    TrainableSelector {
        modules: PARITY_MODULES.iter().map(|m| (*m).to_string()).collect(),
        ..Default::default()
    }
}

/// The devices this build can run a lane on: the CPU, plus the GPU when the
/// runtime can create a context on it.
pub fn devices() -> Vec<Device> {
    let mut devices = vec![Device::Cpu];
    if super::gpu_device_present() {
        devices.push(Device::Gpu);
    }
    devices
}

/// Runs `lane` once per device, naming the device on the way in so a failure
/// says which backend produced it.
pub fn per_device(lane: impl Fn(Device)) {
    for device in devices() {
        eprintln!("--- device {device:?} ---");
        lane(device);
    }
}

/// The two update paths a half-precision store can be trained on, as the
/// table's `master` column spells them.
///
/// Not a variation of one lane but two lanes: an in-place rounded step and an
/// F32 step followed by a cast are different arithmetic, which is why the row
/// is keyed on this and why every lane below runs once per value.
pub fn master_paths() -> [bool; 2] {
    [false, true]
}

/// Runs `lane` once per (storage, optimizer, device, master) case, naming all
/// four on the way in.
pub fn per_case(lane: impl Fn(&Storage, OptimizerKind, Device, bool)) {
    for storage in storages() {
        for optimizer in optimizers() {
            for device in devices() {
                for master in master_paths() {
                    eprintln!(
                        "--- {} under {optimizer} on device {device:?}, master copy {} ---",
                        storage.dtype,
                        if master { "on" } else { "off" }
                    );
                    lane(&storage, optimizer, device, master);
                }
            }
        }
    }
}

/// The step size each optimizer's lane runs at. AdamW normalizes its step to
/// roughly `alpha`; SGD's step is the raw gradient, two orders of magnitude
/// smaller here, so it needs a larger rate to leave a visible trace.
pub fn learning_rate(optimizer: OptimizerKind) -> f32 {
    match optimizer {
        OptimizerKind::Sgd => 1.0e-1,
        _ => 1.0e-3,
    }
}

/// `f32` and `off` rather than `auto` in either case: a lane that let the
/// runtime derive the path would be measuring whichever one it derived.
pub fn master_setting(master: bool) -> MasterWeights {
    if master {
        MasterWeights::F32
    } else {
        MasterWeights::Off
    }
}

pub fn config(optimizer: OptimizerKind, device: Device, master: bool) -> TrainConfig {
    TrainConfig {
        master_weights: master_setting(master),
        n_ctx: 256,
        n_batch: 256,
        n_ubatch: 64,
        epochs: 1,
        learning_rate: learning_rate(optimizer),
        weight_decay: 0.0,
        device,
        trainable: TrainableRunConfig {
            policy: TrainablePolicy::Partial,
            selector: selector(),
            optimizer,
        },
        ..TrainConfig::default()
    }
}

pub fn resolved_set(model: &Path, device: Device) -> TrainableSet {
    let inventory = tensor_inventory(model, device).expect("read the tensor inventory");
    resolve_base(&inventory, TrainablePolicy::Partial, &selector())
        .expect("the selected projections resolve")
}

/// One optimizer step, on exactly one row.
pub fn train_one_row(trainer: &mut Trainer) -> u64 {
    let mut tokens = trainer.tokenize_text(&TEXT.repeat(8)).expect("tokenize");
    assert!(tokens.len() >= ONE_ROW_TOKENS, "{} tokens", tokens.len());
    tokens.truncate(ONE_ROW_TOKENS);
    trainer
        .train_tokens(&tokens)
        .expect("training run")
        .global_step
}

pub fn read_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_ne_bytes)
        .collect()
}

/// F16 bits, widened. The parameter read returns the parameter's own storage;
/// comparing it is comparing what a half-precision run keeps.
pub fn read_f16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(|pair| f16_to_f32(u16::from_ne_bytes(pair)))
        .collect()
}

/// BF16 bits, widened. BF16 is the top half of the F32 with the same value, so
/// the decode is a shift and there is no subnormal or infinity special case.
pub fn read_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(|pair| f32::from_bits(u32::from(u16::from_ne_bytes(pair)) << 16))
        .collect()
}

/// IEEE binary16 to binary32, written out rather than pulled in: the test
/// compares storage, so the decode has to be the standard one.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1F);
    let mantissa = u32::from(bits & 0x03FF);
    if exponent == 0 {
        // Subnormal (or zero): the F16 grid is uniform here, so the value is
        // the mantissa in units of the smallest one.
        let magnitude = f32::from(mantissa as u16) * 5.960_464_5e-8;
        return f32::from_bits(sign) + if sign == 0 { magnitude } else { -magnitude };
    }
    if exponent == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mantissa << 13));
    }
    f32::from_bits(sign | ((exponent + 127 - 15) << 23) | (mantissa << 13))
}

/// One unit in the last place of the grid a parameter of `dtype` is stored on.
/// The natural unit for comparing two update trajectories when one is
/// quantized; a relative error would count a correct rounding near zero as an
/// error of one.
pub fn storage_ulp(dtype: &TensorDtype, value: f32) -> f32 {
    match dtype {
        TensorDtype::BF16 => bf16_ulp(value),
        _ => f16_ulp(value),
    }
}

pub fn f16_ulp(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude < 6.103_515_6e-5 {
        // Subnormal range: the grid is uniform.
        return 5.960_464_5e-8;
    }
    let exponent = magnitude.log2().floor();
    (exponent - 10.0).exp2()
}

/// BF16 carries 8 significand bits against F16's 11 and F32's exponent range,
/// so its grid is F32's shifted by 16 bits: one ulp is 2^(e-7), and the
/// smallest normal is F32's.
pub fn bf16_ulp(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude < f32::MIN_POSITIVE {
        return (-133.0_f32).exp2();
    }
    let exponent = magnitude.log2().floor();
    (exponent - 7.0).exp2()
}

pub fn parameter_bytes(trainer: &mut Trainer, index: usize, n_bytes: u64) -> Vec<u8> {
    let mut bytes = vec![0_u8; usize::try_from(n_bytes).expect("a host-sized tensor")];
    trainer
        .read_marked_parameter(index, 0, &mut bytes)
        .expect("read a marked parameter");
    bytes
}

/// A marked parameter's values, decoded from whatever it is stored as.
pub fn parameter_values(
    trainer: &mut Trainer,
    index: usize,
    entry_dtype: &TensorDtype,
    n_bytes: u64,
) -> Vec<f32> {
    let bytes = parameter_bytes(trainer, index, n_bytes);
    match entry_dtype {
        TensorDtype::F16 => read_f16(&bytes),
        TensorDtype::BF16 => read_bf16(&bytes),
        _ => read_f32(&bytes),
    }
}

pub fn parameter_gradient(trainer: &mut Trainer, index: usize) -> Vec<f32> {
    let info = trainer
        .parameter_gradient_info(index)
        .expect("describe a gradient");
    // F32 whatever the parameter's own storage: no master copy, and the two
    // runs compared below produce gradients in the same units.
    assert_eq!(info.dtype, TensorDtype::F32, "{}", info.name);
    let mut bytes = vec![0_u8; usize::try_from(info.n_bytes).expect("a host-sized tensor")];
    trainer
        .read_parameter_gradient(index, 0, &mut bytes)
        .expect("read a gradient");
    read_f32(&bytes)
}

/// The ggml registry this process trains on, read from the trainer's own
/// report rather than guessed from the build features.
pub fn backend_registry(trainer: &mut Trainer) -> String {
    let report = trainer.backend_report().expect("a backend report");
    report
        .lines()
        .find_map(|line| line.trim().strip_prefix("backend_registry: "))
        .expect("the report names the active registry")
        .trim()
        .to_string()
}

pub fn report_line(trainer: &mut Trainer, key: &str) -> String {
    let report = trainer.backend_report().expect("a backend report");
    report
        .lines()
        .find_map(|line| line.trim().strip_prefix(&format!("{key}: ")))
        .unwrap_or_else(|| panic!("the report has no '{key}' line"))
        .trim()
        .to_string()
}

/// The row that admitted this combination here, or `None`: a pair with no
/// row was never measured and is skipped.
pub fn row_for(
    trainer: &mut Trainer,
    dtype: &TensorDtype,
    optimizer: OptimizerKind,
    master: bool,
) -> Option<&'static BaseDtypeCapability> {
    let registry = backend_registry(trainer);
    base_dtype_capability(dtype, optimizer, &registry, master)
}

/// The live device's own answer, read from the `cap_opt_step` line, which
/// spells the matrix as `adamw{f16, bf16}, sgd{f16, bf16}`.
pub fn device_probe_admits(
    trainer: &mut Trainer,
    dtype: &TensorDtype,
    optimizer: OptimizerKind,
) -> bool {
    let line = report_line(trainer, "cap_opt_step");
    let named = format!("{optimizer}{{");
    let Some(rest) = line.split(&named).nth(1) else {
        return false;
    };
    let storages = rest.split('}').next().unwrap_or_default();
    storages
        .split(',')
        .any(|storage| storage.trim().eq_ignore_ascii_case(dtype.name()))
}

pub fn metadata(model: &Path, global_step: u64) -> CheckpointMetadata {
    CheckpointMetadata {
        checkpoint_id: format!("step-{global_step:012}"),
        algorithm: "sft".into(),
        trajectory_signature: "test-f16-v1".into(),
        resume_boundary: "epoch".into(),
        scheduler_kind: "constant".into(),
        warmup_steps: 0,
        progress: checkpoint::Progress {
            version: checkpoint::FORMAT_VERSION,
            epoch: 1,
            global_step,
            cursor: 0,
            algorithm: "sft".into(),
            phase: "train".into(),
            best_eval: None,
            stale_evaluations: 0,
            kl_multiplier: None,
        },
        dataset: checkpoint::Dataset {
            version: checkpoint::FORMAT_VERSION,
            path: "inline".into(),
            fingerprint: checkpoint::fingerprint(TEXT.as_bytes()),
            examples: 1,
            row_width: 32,
            format: "text".into(),
            permutation: Vec::new(),
            cursor: 0,
        },
        seeds: BTreeMap::from([("sampling".to_string(), 7_u64)]),
        artifacts: BTreeMap::new(),
        model_path: model.to_path_buf(),
    }
}

pub fn compatibility_for(
    trainer: &mut Trainer,
    model: &Path,
    optimizer: OptimizerKind,
    device: Device,
    master: bool,
) -> checkpoint::Compatibility {
    let reference = config(optimizer, device, master);
    let hyperparameters = trainer
        .optimizer_hyperparameters()
        .expect("optimizer hyperparameters");
    checkpoint::Compatibility {
        model_signature: trainer.model_signature().expect("model signature"),
        model_bytes: std::fs::metadata(model).map(|meta| meta.len()).unwrap_or(0),
        model_fingerprint: checkpoint::fingerprint_file(model).expect("fingerprint"),
        reference_fingerprint: trainer.reference_fingerprint().expect("anchor fingerprint"),
        algorithm: "sft".into(),
        trajectory_signature: "test-f16-v1".into(),
        dataset_fingerprint: checkpoint::fingerprint(TEXT.as_bytes()),
        scheduler_kind: "constant".into(),
        learning_rate: reference.learning_rate,
        warmup_steps: 0,
        total_steps: None,
        optimizer_kind: optimizer.as_str().into(),
        optimizer_layout_version: trainer
            .optimizer_layout_version()
            .expect("the layout version"),
        optimizer_hyperparameters: hyperparameters.lines(),
        weight_decay: reference.weight_decay,
        max_grad_norm: reference.max_grad_norm,
        trainable_policy: trainer.trainable_policy().as_str().to_string(),
        trainable_signature: trainer.trainable_signature().expect("trainable signature"),
    }
}
