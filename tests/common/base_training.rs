//! Helpers shared by the `base_training_*` integration binaries: the training
//! document builders, the fixture accessors and their macros, the score
//! probes, the checkpoint metadata/compatibility scaffolding, the
//! frozen-prefix measurement, and the parameter/gradient readers the
//! optimizer arithmetic cases compare against.

use std::collections::BTreeMap;
use std::path::Path;

use retrograd::checkpoint;
use retrograd::{
    CheckpointMetadata, Device, LoraConfig, LoraDtype, OptimizerKind, TargetSet, TensorDtype,
    TrainConfig, TrainableEntry, TrainablePolicy, TrainableRunConfig, TrainableSelector,
    TrainableSet, Trainer, resolve_base, tensor_inventory,
};

pub const TEXT: &str = concat!(
    "The quick brown fox jumps over the lazy dog. ",
    "Pack my box with five dozen liquor jugs. ",
    "How vexingly quick daft zebras jump! ",
    "Sphinx of black quartz, judge my vow. ",
);

pub fn base_config(policy: TrainablePolicy, optimizer: OptimizerKind) -> TrainConfig {
    base_config_on(Device::Cpu, policy, optimizer)
}

/// [`base_config`] on a chosen device.
pub fn base_config_on(
    device: Device,
    policy: TrainablePolicy,
    optimizer: OptimizerKind,
) -> TrainConfig {
    TrainConfig {
        n_ctx: 32,
        n_batch: 32,
        n_ubatch: 16,
        epochs: 1,
        // Large enough that a norms-only update is visible in the scores, and
        // still small enough to stay finite over one step.
        learning_rate: 1.0e-3,
        device,
        trainable: TrainableRunConfig {
            policy,
            selector: TrainableSelector {
                norms: true,
                ..Default::default()
            },
            optimizer,
        },
        // The declared vector of whichever optimizer the case names, which is
        // what a built document would carry.
        optimizer_hyperparameters: optimizer.declared_hyperparameters(),
        ..TrainConfig::default()
    }
}

/// The norms of the fixture, resolved the way a run would resolve them.
pub fn resolved_norm_set(model: &Path, policy: TrainablePolicy) -> TrainableSet {
    let inventory = tensor_inventory(model, Device::Cpu).expect("read the tensor inventory");
    let selector = TrainableSelector {
        norms: true,
        ..Default::default()
    };
    resolve_base(&inventory, policy, &selector).expect("a quantized fixture still has F32 norms")
}

pub fn resolved_norms(model: &Path) -> Vec<TrainableEntry> {
    resolved_norm_set(model, TrainablePolicy::Partial).entries
}

pub fn names(entries: &[TrainableEntry]) -> Vec<String> {
    entries.iter().map(|entry| entry.name.clone()).collect()
}

/// SGD's update kernel is F32-only, and F16 is the default adapter storage, so
/// an SGD run has to say which one it wants. The refusal is asserted in
/// `sgd_refuses_an_adapter_its_update_step_cannot_write`.
pub fn f32_lora() -> LoraConfig {
    let mut lora = LoraConfig::qv(2, 4.0);
    lora.seed = 7;
    lora.dtype = LoraDtype::F32;
    lora.targets = TargetSet::Patterns(vec!["blk.2.attn_q.weight".to_string()]);
    lora
}

pub fn scores(trainer: &mut Trainer) -> Vec<f32> {
    let tokens = trainer.tokenize_text(TEXT).expect("tokenize");
    trainer.score_tokens(&tokens).expect("score")
}

pub fn deviation(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max)
}

pub fn train_once(trainer: &mut Trainer) -> u64 {
    let tokens = trainer.tokenize_text(&TEXT.repeat(12)).expect("tokenize");
    trainer
        .train_tokens(&tokens)
        .expect("training run")
        .global_step
}

macro_rules! fixture {
    () => {
        match common::model_path_if_available() {
            Some(model) => model,
            None => {
                eprintln!("skipping: test model not available");
                return;
            }
        }
    };
}

/// The generated F32 fixture: untied head, F32 throughout.
macro_rules! tiny_fixture {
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

/// Exactly one training row, and therefore exactly one optimizer step.
///
/// One row is `n_ctx + 1` tokens: one context plus the label shift.
/// `train_once` feeds a whole text instead, which on this fixture's
/// byte-fallback vocabulary is eighteen steps, while the arithmetic cases
/// below compare against a cold optimizer's first update.
pub fn train_one_row(trainer: &mut Trainer, n_tokens: usize) -> u64 {
    let mut tokens = trainer.tokenize_text(&TEXT.repeat(8)).expect("tokenize");
    assert!(
        tokens.len() >= n_tokens,
        "a byte-fallback vocabulary produced only {} tokens",
        tokens.len()
    );
    tokens.truncate(n_tokens);
    trainer
        .train_tokens(&tokens)
        .expect("training run")
        .global_step
}

/// One training row of the generated fixture, whose effective context is its
/// declared `n_ctx_train`.
pub const TINY_ONE_ROW_TOKENS: usize = 257;

/// A run that selects the projection head, and nothing else.
pub fn head_config(chunked: bool) -> TrainConfig {
    let mut config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);
    config.trainable.selector = TrainableSelector {
        output_head: true,
        ..Default::default()
    };
    config.chunked_cross_entropy = chunked;
    config
}

/// The head set of the generated fixture, resolved the way a run resolves it.
pub fn resolved_head_set(model: &Path) -> TrainableSet {
    let inventory = tensor_inventory(model, Device::Cpu).expect("read the tensor inventory");
    resolve_base(
        &inventory,
        TrainablePolicy::Partial,
        &TrainableSelector {
            output_head: true,
            ..Default::default()
        },
    )
    .expect("an untied head resolves")
}

pub fn metadata(model: &Path, global_step: u64) -> CheckpointMetadata {
    CheckpointMetadata {
        checkpoint_id: format!("step-{global_step:012}"),
        algorithm: "sft".into(),
        trajectory_signature: "test-base-v1".into(),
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
    optimizer: &str,
) -> checkpoint::Compatibility {
    let config = base_config(TrainablePolicy::Lora, OptimizerKind::Sgd);
    // From the trainer, the same side that records it.
    let hyperparameters = trainer
        .optimizer_hyperparameters()
        .expect("optimizer hyperparameters");
    checkpoint::Compatibility {
        model_signature: trainer.model_signature().expect("model signature"),
        model_bytes: std::fs::metadata(model).map(|meta| meta.len()).unwrap_or(0),
        model_fingerprint: checkpoint::fingerprint_file(model).expect("fingerprint"),
        reference_fingerprint: trainer.reference_fingerprint().expect("anchor fingerprint"),
        algorithm: "sft".into(),
        trajectory_signature: "test-base-v1".into(),
        dataset_fingerprint: checkpoint::fingerprint(TEXT.as_bytes()),
        scheduler_kind: "constant".into(),
        learning_rate: config.learning_rate,
        warmup_steps: 0,
        total_steps: None,
        optimizer_kind: optimizer.into(),
        optimizer_layout_version: trainer
            .optimizer_layout_version()
            .expect("the layout version"),
        optimizer_hyperparameters: hyperparameters.lines(),
        weight_decay: config.weight_decay,
        max_grad_norm: config.max_grad_norm,
        trainable_policy: trainer.trainable_policy().as_str().to_string(),
        trainable_signature: trainer.trainable_signature().expect("trainable signature"),
    }
}

/// What a frozen prefix costs. Same-size selections (one block's norms) at
/// different heights: the parameter, gradient and state halves are identical
/// by construction, so anything that differs is the backward graph.
/// `norms = true` cannot ask this, since the model-wide norms sit below every
/// block.
///
/// Only the shape is asserted: monotonic, and at least a factor of two between
/// the ends. The per-block coefficient is printed, not checked, since it is a
/// property of one architecture's block width.
pub fn assert_the_frozen_prefix_is_pruned(model: &Path, label: &str) {
    let inventory = tensor_inventory(model, Device::Cpu).expect("inventory");
    let last = inventory.n_layer - 1;
    assert!(last >= 3, "{label} is too shallow to have a prefix");

    // One measurement per height.
    let measure = |block: u32| -> (usize, u64, u64) {
        let mut config = base_config(TrainablePolicy::Partial, OptimizerKind::AdamW);
        config.trainable.selector = TrainableSelector {
            modules: vec![format!("blk.{block}.*norm.weight")],
            ..Default::default()
        };
        let set = resolve_base(
            &inventory,
            TrainablePolicy::Partial,
            &config.trainable.selector,
        )
        .expect("one block's norms resolve");
        let mut trainer = Trainer::new(model, config).expect("load trainer");
        trainer
            .set_trainable_base(&names(&set.entries))
            .expect("declare the set");
        trainer.prepare_optimizer().expect("build the graph");
        let report = trainer.memory_report().expect("memory report");
        (
            set.entries.len(),
            report.trainable_gradient_bytes,
            report.optimizer_compute_bytes,
        )
    };

    let (bottom_tensors, bottom_gradient, bottom_compute) = measure(0);
    let (top_tensors, top_gradient, top_compute) = measure(last);
    // Same work: if the tensors or gradients differ, the comparison below is
    // measuring the selection instead.
    assert_eq!(bottom_tensors, top_tensors, "{label}");
    assert_eq!(bottom_gradient, top_gradient, "{label}");
    assert!(
        top_compute * 2 < bottom_compute,
        "{label}: the frozen prefix was not pruned: {bottom_compute} bytes at \
         block 0, {top_compute} at block {last}"
    );

    // A middle selection costs strictly between the two ends.
    let middle = last / 2;
    let (_, _, middle_compute) = measure(middle);
    assert!(
        top_compute < middle_compute && middle_compute < bottom_compute,
        "{label}: compute is not monotonic in the lowest trainable block: \
         {bottom_compute} / {middle_compute} / {top_compute}"
    );

    let per_block = (bottom_compute - top_compute) as f64 / f64::from(last);
    eprintln!(
        "{label}: {} blocks, optimizer compute {bottom_compute} B at block 0, \
         {middle_compute} B at block {middle}, {top_compute} B at block {last} \
         - {per_block:.0} B per frozen block",
        inventory.n_layer
    );
}

/// Whole-tensor reads because the fixture's tensors are small; the FFI
/// surface is byte ranges for the ones that are not.
pub fn read_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_ne_bytes)
        .collect()
}

pub fn parameter_values(trainer: &mut Trainer, index: usize, n_bytes: u64) -> Vec<f32> {
    let mut bytes = vec![0_u8; usize::try_from(n_bytes).expect("a host-sized tensor")];
    trainer
        .read_marked_parameter(index, 0, &mut bytes)
        .expect("read a marked parameter");
    read_f32(&bytes)
}

pub fn parameter_gradient(trainer: &mut Trainer, index: usize) -> Vec<f32> {
    let info = trainer
        .parameter_gradient_info(index)
        .expect("describe a gradient");
    // F32 and parameter-shaped, whatever the parameter's own storage: both
    // are what the arithmetic below assumes.
    assert_eq!(info.dtype, TensorDtype::F32, "{}", info.name);
    assert_eq!(info.n_bytes, info.n_elements * 4, "{}", info.name);
    let mut bytes = vec![0_u8; usize::try_from(info.n_bytes).expect("a host-sized tensor")];
    trainer
        .read_parameter_gradient(index, 0, &mut bytes)
        .expect("read a gradient");
    read_f32(&bytes)
}

pub(crate) use fixture;
pub(crate) use tiny_fixture;
