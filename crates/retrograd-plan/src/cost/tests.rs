//! Unit tests for the cost model: each one measures what a single setting
//! changes against the unoptimised baseline, so a term that silently stopped
//! moving is caught by the fixture, not by reading the formula.

use super::*;
use crate::testing::{sft_workload, tiny_model};
use retrograd_core::{
    CheckpointDtype, EngineKvDtype, GenerationKvDtype, KvDtype, LoraConfig, MemoryReport,
    TargetSet, TrainConfig, TrainableSet,
};

#[test]
fn inference_estimate_splits_weights_kv_recurrent_compute_and_answers_capacity() {
    let model = tiny_model();
    let est = inference_estimate(&model, 4096, 8, 512, EngineKvDtype::F16);
    let fp = est.footprint;
    assert_eq!(fp.n_ctx, 4096);
    assert_eq!(fp.n_seq_max, 8);
    // KV = layers * (K+V widths) * 2 bytes * n_ctx, from the core formula.
    assert_eq!(
        fp.kv_bytes,
        model.kv_bytes_per_token(EngineKvDtype::F16) * 4096
    );
    // Logits + one activation wave.
    assert_eq!(fp.logits_bytes, 512 * model.n_vocab as u64 * 4);
    assert!(fp.activation_bytes > 0);
    assert_eq!(
        est.total_bytes(),
        fp.weight_bytes + fp.kv_bytes + fp.recurrent_bytes + fp.compute_bytes()
    );
    // Capacity: min(n_seq_max, n_ctx / L).
    assert_eq!(est.sequences_of(1024), 4);
    assert_eq!(est.sequences_of(512), 8);
    assert_eq!(est.sequences_of(8192), 0);
    assert!(est.fits(est.total_bytes()));
    assert!(!est.fits(est.total_bytes() - 1));
    // Quantized KV shrinks the cache and is block-accounted.
    let q8 = inference_estimate(&model, 4096, 8, 512, EngineKvDtype::Q8_0);
    assert!(q8.footprint.kv_bytes < fp.kv_bytes);
    assert_eq!(
        q8.footprint.kv_bytes,
        model.kv_bytes_per_token(EngineKvDtype::Q8_0) * 4096
    );
}

#[test]
fn check_inference_kv_applies_the_support_matrix() {
    let model = tiny_model(); // head dims 64/64
    assert!(check_inference_kv(&model, EngineKvDtype::Q8_0, true).is_ok());
    assert!(check_inference_kv(&model, EngineKvDtype::Q8_0, false).is_err());
    assert!(check_inference_kv(&model, EngineKvDtype::F16, false).is_ok());
    let mut odd = tiny_model();
    odd.n_embd_head_k = 100;
    assert!(check_inference_kv(&odd, EngineKvDtype::Q8_0, true).is_err());
    assert!(check_inference_kv(&odd, EngineKvDtype::F16, true).is_ok());
}

fn rollout_training(n_ctx: u32) -> TrainConfig {
    TrainConfig {
        generation_concurrency: 8,
        ..training(n_ctx)
    }
}

/// A distillation workload: the same rollout shape, plus a resident teacher.
fn distill_workload(teacher_bytes: u64) -> Workload {
    Workload {
        co_resident_bytes: teacher_bytes,
        ..rollout_workload()
    }
}

fn rollout_workload() -> Workload {
    Workload {
        kind: WorkloadKind::Rollout {
            rollouts_per_update: 16,
        },
        examples: 0,
        co_resident_bytes: 0,
    }
}

/// The unoptimised baseline, spelled out.
///
/// Every test below measures what one setting *changes*, so the fixture pins
/// the side of each one it treats as the starting point. Inheriting the
/// defaults instead would leave the fused cross-entropy and the F16 cache on
/// both sides of the comparison and make it vacuous - which is exactly how
/// a cost model stops noticing that a term stopped shrinking.
fn training(n_ctx: u32) -> TrainConfig {
    TrainConfig {
        n_ctx,
        n_batch: n_ctx,
        n_ubatch: 32,
        device: retrograd_core::Device::Gpu,
        kv_dtype: KvDtype::F32,
        chunked_cross_entropy: false,
        chunked_ce_seq_chunk: 0,
        ..Default::default()
    }
}

/// Two F32 norms, plus the vocabulary projection when `with_head`.
fn base_set(with_head: bool) -> TrainableSet {
    use retrograd_core::{OUTPUT_HEAD, TensorDtype, TensorRole, TrainableEntry};
    let entry = |name: &str, ne: [i64; 4]| {
        let n_elements = ne.iter().product::<i64>() as u64;
        TrainableEntry {
            name: name.to_string(),
            role: TensorRole::Base,
            ne,
            dtype: TensorDtype::F32,
            n_elements,
            n_bytes: n_elements * 4,
            storage_id: 0,
        }
    };
    let mut entries = vec![
        entry("blk.0.attn_norm.weight", [512, 1, 1, 1]),
        entry("blk.1.attn_norm.weight", [512, 1, 1, 1]),
    ];
    if with_head {
        entries.push(entry(OUTPUT_HEAD, [512, 32_000, 1, 1]));
    }
    TrainableSet {
        policy: retrograd_core::TrainablePolicy::Partial,
        entries,
        exclusions: Vec::new(),
    }
}

/// A base set is priced per tensor and its parameters are a slice of the
/// model's weights, not added on top of them.
#[test]
fn a_base_set_is_priced_per_tensor_and_never_added_on_top_of_the_model_weights() {
    let set = base_set(false);
    let priced = estimate(
        &tiny_model(),
        &training(1024),
        Trainable::base(&set),
        &sft_workload(),
        Calibration::default(),
    );
    assert_eq!(priced.trainable_parameter_bytes, 2 * 512 * 4);
    assert_eq!(priced.trainable_gradient_bytes, 2 * 512 * 4);
    assert_eq!(priced.optimizer_state_bytes, 2 * 512 * 8);
    assert!(priced.trainable_parameters_are_model_subset);

    // The device rollup honours that.
    let adapter = estimate(
        &tiny_model(),
        &training(1024),
        Trainable::adapter(&LoraConfig::auto(8, 16.0)),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(!adapter.trainable_parameters_are_model_subset);
    assert_eq!(
        priced.device_bytes() + priced.trainable_parameter_bytes,
        estimate(
            &tiny_model(),
            &training(1024),
            Trainable::default(),
            &sft_workload(),
            Calibration::default(),
        )
        .device_bytes()
            + priced.trainable_gradient_bytes
            + priced.optimizer_state_bytes
            + priced.trainable_parameter_bytes
    );
}

/// A partial selection that starts above the first block is charged only
/// for the blocks its backward reaches: the activation term is over the
/// span, not over the model.
#[test]
fn a_partial_selection_is_charged_for_the_layers_its_backward_reaches() {
    use retrograd_core::{TensorDtype, TensorRole, TrainableEntry};
    let norm = |name: &str| {
        let n_elements = 512_u64;
        TrainableEntry {
            name: name.to_string(),
            role: TensorRole::Base,
            ne: [512, 1, 1, 1],
            dtype: TensorDtype::F32,
            n_elements,
            n_bytes: n_elements * 4,
            storage_id: 0,
        }
    };
    let of = |entries: Vec<TrainableEntry>| TrainableSet {
        policy: retrograd_core::TrainablePolicy::Partial,
        entries,
        exclusions: Vec::new(),
    };
    let priced = |set: &TrainableSet| {
        estimate(
            &tiny_model(),
            &training(1024),
            Trainable::base(set),
            &sft_workload(),
            Calibration::default(),
        )
        .activation_bytes
    };

    // 24 blocks, so the last four cost a sixth of all of them.
    let bottom = of(vec![norm("blk.0.attn_norm.weight")]);
    let top = of(vec![norm("blk.20.attn_norm.weight")]);
    assert_eq!(priced(&bottom), priced(&top) * 6);

    // The lowest selected block decides, not the highest.
    let both = of(vec![
        norm("blk.0.attn_norm.weight"),
        norm("blk.20.attn_norm.weight"),
    ]);
    assert_eq!(priced(&both), priced(&bottom));

    // A tensor outside every block gets the conservative answer.
    let with_global = of(vec![
        norm("blk.20.attn_norm.weight"),
        norm("output_norm.weight"),
    ]);
    assert_eq!(priced(&with_global), priced(&bottom));

    // An adapter never prunes.
    let hybrid = Trainable {
        adapter: Some(&LoraConfig::auto(8, 16.0)),
        base: Some(&top),
    };
    assert_eq!(
        estimate(
            &tiny_model(),
            &training(1024),
            hybrid,
            &sft_workload(),
            Calibration::default(),
        )
        .activation_bytes,
        priced(&bottom)
    );
}

/// The optimizer state follows the chosen optimizer's own formula.
#[test]
fn a_base_sets_optimizer_state_follows_the_chosen_optimizer() {
    let set = base_set(false);
    let mut config = training(1024);
    config.trainable.optimizer = retrograd_core::OptimizerKind::Sgd;
    let sgd = estimate(
        &tiny_model(),
        &config,
        Trainable::base(&set),
        &sft_workload(),
        Calibration::default(),
    );
    assert_eq!(sgd.optimizer_state_bytes, 0);
    assert_eq!(sgd.trainable_gradient_bytes, 2 * 512 * 4);
}

/// A run that trains the projection head takes the dense path even with
/// `chunked_cross_entropy` on.
#[test]
fn training_the_head_prices_dense_logits_even_with_chunked_cross_entropy_on() {
    let mut config = training(1024);
    config.chunked_cross_entropy = true;
    config.chunked_ce_tiles = 8;
    let norms = base_set(false);
    let with_head = base_set(true);
    let tiled = estimate(
        &tiny_model(),
        &config,
        Trainable::base(&norms),
        &sft_workload(),
        Calibration::default(),
    );
    let dense = estimate(
        &tiny_model(),
        &config,
        Trainable::base(&with_head),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(
        dense.logits_bytes > tiled.logits_bytes,
        "dense {} is not above tiled {}",
        dense.logits_bytes,
        tiled.logits_bytes
    );
    // Same figure the option-off run pays: same graph.
    let off = estimate(
        &tiny_model(),
        &training(1024),
        Trainable::base(&with_head),
        &sft_workload(),
        Calibration::default(),
    );
    assert_eq!(dense.logits_bytes, off.logits_bytes);
}

/// A base policy without an inventory is refused rather than priced.
#[test]
fn a_base_policy_without_an_inventory_is_refused_rather_than_priced() {
    let mut trainable = retrograd_core::TrainableRunConfig {
        policy: retrograd_core::TrainablePolicy::Partial,
        ..Default::default()
    };
    let error = resolve_trainable_set(&trainable, None).unwrap_err();
    assert!(error.to_string().contains("tensor inventory"), "{error}");
    // A LoRA document needs none and gets none.
    trainable.policy = retrograd_core::TrainablePolicy::Lora;
    assert!(resolve_trainable_set(&trainable, None).unwrap().is_none());
}

#[test]
fn the_saturating_helpers_keep_a_total_above_its_terms() {
    assert_eq!(product([2, 3, 7]), 42);
    assert_eq!(total([1, 2, 3]), 6);
    assert_eq!(product([u64::MAX, 2]), u64::MAX);
    assert_eq!(total([u64::MAX, 1]), u64::MAX);
    // The property the model rests on, and the one plain `*` breaks: a
    // figure is never smaller than one of its own factors.
    let huge = product([u64::MAX / 3, 9, 4]);
    assert!(huge >= u64::MAX / 3);
}

#[test]
fn rollout_counts_above_u32_are_not_underpriced() {
    let rollouts = u64::from(u32::MAX) + 9;
    assert_eq!(rollout_host_bytes(rollouts, 1), rollouts * 16);
    assert!(rollout_host_bytes(rollouts, 1) > rollout_host_bytes(u64::from(u32::MAX), 1));
}

/// Geometry whose factors can wrap. Each factor is inside its own `u32`
/// field, so nothing upstream refuses this configuration; the product of
/// four of them is not.
///
/// With wrapping arithmetic the attention post comes out at a few gigabytes
/// and the plan is accepted. What is asserted here is not a number but a *direction*:
/// an absurd geometry must not price below a merely large one.
#[test]
fn an_overflowing_geometry_prices_above_a_large_one_instead_of_below_it() {
    let mut model = tiny_model();
    model.n_head = u32::MAX;
    let mut config = training(u32::MAX);
    config.n_ubatch = u32::MAX;

    let absurd = estimate(
        &model,
        &config,
        Trainable::adapter(&LoraConfig::auto(8, 16.0)),
        &sft_workload(),
        Calibration::default(),
    );
    let large = estimate(
        &tiny_model(),
        &training(131_072),
        Trainable::adapter(&LoraConfig::auto(8, 16.0)),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(
        absurd.attention_bytes >= large.attention_bytes,
        "attention: {} < {}",
        absurd.attention_bytes,
        large.attention_bytes
    );
    assert!(absurd.device_bytes() >= large.device_bytes());
}

#[test]
fn the_kv_cache_grows_linearly_with_the_context_and_halves_in_f16() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let small = estimate(
        &model,
        &training(1024),
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    let large = estimate(
        &model,
        &training(2048),
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert_eq!(large.optimizer_kv_bytes, 2 * small.optimizer_kv_bytes);

    let half = estimate(
        &model,
        &TrainConfig {
            kv_dtype: KvDtype::F16,
            ..training(2048)
        },
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert_eq!(half.optimizer_kv_bytes, large.optimizer_kv_bytes / 2);
}

#[test]
fn sgd_removes_only_the_persistent_optimizer_state_from_the_budget() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let mut config = training(1024);
    let adamw = estimate(
        &model,
        &config,
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    config.trainable.optimizer = retrograd_core::OptimizerKind::Sgd;
    let sgd = estimate(
        &model,
        &config,
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(adamw.optimizer_state_bytes > 0);
    assert_eq!(sgd.optimizer_state_bytes, 0);
    assert_eq!(
        adamw.device_bytes() - sgd.device_bytes(),
        adamw.optimizer_state_bytes
    );
}

#[test]
fn chunked_cross_entropy_divides_the_logit_term_by_the_tile_count() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let plain = estimate(
        &model,
        &training(1024),
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    let chunked = estimate(
        &model,
        &TrainConfig {
            chunked_cross_entropy: true,
            chunked_ce_tiles: 8,
            ..training(1024)
        },
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(
        chunked.logits_bytes < plain.logits_bytes,
        "{} is not below {}",
        chunked.logits_bytes,
        plain.logits_bytes
    );
    // More tiles never costs more memory.
    let more = estimate(
        &model,
        &TrainConfig {
            chunked_cross_entropy: true,
            chunked_ce_tiles: 32,
            ..training(1024)
        },
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(more.logits_bytes <= chunked.logits_bytes);
}

#[test]
fn a_snapshot_judge_counts_its_dedicated_generation_cache() {
    let model = tiny_model();
    let mut training = training(1024);
    training.generation_concurrency = 1;
    training.fast_generation_context = false;
    training.generation_batch = 0;
    let plain = local_judge_snapshot_bytes(&model, &training, None);
    assert_eq!(plain, co_resident_model_bytes(&model, &training));
    training.fast_generation_context = true;
    let fast = local_judge_snapshot_bytes(&model, &training, None);
    assert_eq!(
        fast - plain,
        model.kv_cache_bytes(u64::from(training.n_ctx), 2) + recurrent_state_bytes(&model, 1)
    );
}

#[test]
fn a_resident_teacher_is_charged_to_the_device_and_not_to_the_host() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let training = training(1024);
    let alone = estimate(
        &model,
        &training,
        Trainable::adapter(&lora),
        &rollout_workload(),
        Calibration::default(),
    );
    const TEACHER: u64 = 4 * 1024 * 1024 * 1024;
    let with_teacher = estimate(
        &model,
        &training,
        Trainable::adapter(&lora),
        &distill_workload(TEACHER),
        Calibration::default(),
    );

    // Exactly the term, added exactly once, and to the device only: a
    // teacher's weights and KV are device residency, and charging them to
    // the host budget too would refuse machines that run.
    assert_eq!(with_teacher.co_resident_bytes, TEACHER);
    assert_eq!(alone.co_resident_bytes, 0);
    assert_eq!(with_teacher.device_bytes(), alone.device_bytes() + TEACHER);
    assert_eq!(with_teacher.host_bytes(), alone.host_bytes());
    // And nothing else moved: the student's own posts are a function of its
    // geometry, which the teacher does not touch.
    assert_eq!(with_teacher.model_weight_bytes, alone.model_weight_bytes);
    assert_eq!(with_teacher.optimizer_kv_bytes, alone.optimizer_kv_bytes);
}

#[test]
fn a_forward_only_teacher_costs_its_weights_and_its_kv() {
    let model = tiny_model();
    let narrow = training(1024);
    let bytes = co_resident_model_bytes(&model, &narrow);
    let weights = model.model_size_bytes.max(model.file_size_bytes);

    // Weights plus a cache, never less than the weights and never the whole
    // optimizer footprint: a teacher has no adapter, so no gradients and no
    // AdamW moments exist for it to pay for.
    assert!(bytes > weights, "{bytes} is not above {weights}");
    let student = estimate(
        &model,
        &narrow,
        Trainable::adapter(&LoraConfig::auto(8, 16.0)),
        &rollout_workload(),
        Calibration::default(),
    );
    assert!(bytes < student.device_bytes());

    // A wider context is a bigger teacher, because the KV is the only term
    // that reads one.
    let wide = co_resident_model_bytes(&model, &training(4096));
    assert!(wide > bytes, "{wide} is not above {bytes}");
}

#[test]
fn gradient_checkpointing_lowers_the_activation_term() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let plain = estimate(
        &model,
        &training(1024),
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    let checkpointed = estimate(
        &model,
        &TrainConfig {
            gradient_checkpointing: true,
            checkpoint_every_n_layers: 4,
            ..training(1024)
        },
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(checkpointed.activation_bytes < plain.activation_bytes);

    // An F16 checkpoint halves the retained part, never raises the total.
    let f16 = estimate(
        &model,
        &TrainConfig {
            gradient_checkpointing: true,
            checkpoint_every_n_layers: 4,
            checkpoint_dtype: CheckpointDtype::F16,
            ..training(1024)
        },
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert!(f16.activation_bytes < checkpointed.activation_bytes);
}

#[test]
fn sft_pays_for_no_generation_context() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let sft = estimate(
        &model,
        &training(1024),
        Trainable::adapter(&lora),
        &sft_workload(),
        Calibration::default(),
    );
    assert_eq!(sft.generation_kv_bytes, 0);
    assert_eq!(sft.host_rollout_bytes, 0);

    let rollout = estimate(
        &model,
        &rollout_training(1024),
        Trainable::adapter(&lora),
        &rollout_workload(),
        Calibration::default(),
    );
    assert!(rollout.generation_kv_bytes > 0);
    assert!(rollout.host_rollout_bytes > 0);
}

#[test]
fn fast_generation_halves_the_sampling_cache() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let workload = rollout_workload();
    let plain = estimate(
        &model,
        &TrainConfig {
            fast_generation_context: false,
            ..rollout_training(1024)
        },
        Trainable::adapter(&lora),
        &workload,
        Calibration::default(),
    );
    let fast = estimate(
        &model,
        &rollout_training(1024),
        Trainable::adapter(&lora),
        &workload,
        Calibration::default(),
    );
    assert_eq!(fast.generation_kv_bytes, plain.generation_kv_bytes / 2);
}

#[test]
fn a_quantized_generation_cache_is_budgeted_by_its_blocks() {
    let model = tiny_model();
    let lora = LoraConfig::auto(8, 16.0);
    let workload = rollout_workload();
    let with = |generation_kv_dtype| {
        estimate(
            &model,
            &TrainConfig {
                generation_kv_dtype,
                ..rollout_training(1024)
            },
            Trainable::adapter(&lora),
            &workload,
            Calibration::default(),
        )
        .generation_kv_bytes
    };
    let f16 = with(GenerationKvDtype::F16);
    // Exact: the tiny model carries no recurrent state, and its rows divide
    // into whole blocks.
    assert_eq!(with(GenerationKvDtype::Q8_0), f16 / 64 * 34);
    assert_eq!(with(GenerationKvDtype::Q4_0), f16 / 64 * 18);
    // Ignored without the fast context, whose type it is.
    let inherited = |generation_kv_dtype| {
        estimate(
            &model,
            &TrainConfig {
                fast_generation_context: false,
                generation_kv_dtype,
                ..rollout_training(1024)
            },
            Trainable::adapter(&lora),
            &workload,
            Calibration::default(),
        )
        .generation_kv_bytes
    };
    assert_eq!(
        inherited(GenerationKvDtype::Q8_0),
        inherited(GenerationKvDtype::F16)
    );
}

#[test]
fn snapshot_budget_includes_the_null_stack_slot() {
    let model = tiny_model();
    let lora = LoraConfig::qv(8, 16.0);
    let factors = trainable_parameters(&model, Some(&lora));
    let copy = factors * lora_element_bytes(lora.dtype);
    let one_f32_slot = factors * 4;
    assert!(local_judge_snapshot_adapter_bytes(&model, Some(&lora)) >= copy + 2 * one_f32_slot);
}

#[test]
fn trainable_parameters_follow_the_target_set_and_the_rank() {
    let model = tiny_model();
    let qv = trainable_parameters(&model, Some(&LoraConfig::qv(8, 16.0)));
    let auto = trainable_parameters(&model, Some(&LoraConfig::auto(8, 16.0)));
    assert!(qv < auto, "QV must be cheaper than every projection");
    let rank16 = trainable_parameters(&model, Some(&LoraConfig::qv(16, 16.0)));
    assert_eq!(rank16, 2 * qv);

    let mut patterns = LoraConfig::auto(8, 16.0);
    patterns.targets = TargetSet::Patterns(vec![
        "blk.*.attn_q.weight".to_string(),
        "blk.*.attn_v.weight".to_string(),
    ]);
    assert_eq!(trainable_parameters(&model, Some(&patterns)), qv);
}

#[test]
fn the_feed_forward_width_is_solved_from_the_parameter_count() {
    // A model whose parameters are exactly embeddings + attention + a
    // 4× gated FFN must read back that width.
    let mut model = tiny_model();
    model.n_expert = 0;
    let n_ff = 4 * model.n_embd as u64;
    model.n_params = model.n_vocab as u64 * model.n_embd as u64
        + model.n_layer as u64 * attention_parameters(&model)
        + model.n_layer as u64 * 3 * model.n_embd as u64 * n_ff;
    model.tied_embeddings = true;
    assert_eq!(feed_forward_width(&model), n_ff);

    // Nonsense arithmetic falls back rather than producing a silly width.
    model.n_params = 1;
    assert_eq!(feed_forward_width(&model), 4 * model.n_embd as u64);
}

#[test]
fn dominant_posts_are_ordered_and_stable() {
    let estimate = MemoryEstimate {
        model_weight_bytes: 10,
        optimizer_kv_bytes: 30,
        logits_bytes: 20,
        ..Default::default()
    };
    assert_eq!(
        estimate.dominant_posts(),
        vec![
            ("optimizer_kv_bytes", 30),
            ("logits_bytes", 20),
            ("model_weight_bytes", 10)
        ]
    );
}

#[test]
fn a_measured_report_maps_onto_the_same_posts() {
    let report = MemoryReport {
        model_weight_bytes: 7,
        optimizer_kv_bytes: 9,
        optimizer_compute_bytes: 11,
        device_memory_samples: 1,
        ..Default::default()
    };
    let measured = MemoryEstimate::from(&report);
    assert_eq!(measured.model_weight_bytes, 7);
    assert_eq!(measured.optimizer_kv_bytes, 9);
    assert_eq!(measured.optimizer_compute_bytes, 11);
    // Not measured is not zero-because-nil; the resolver must not read the
    // split as "the runtime says the activations are free".
    assert_eq!(measured.activation_bytes, 0);
}

#[test]
fn the_device_peak_counts_both_compute_reserves_once_each() {
    let estimate = MemoryEstimate {
        model_weight_bytes: 1_000,
        optimizer_kv_bytes: 100,
        generation_kv_bytes: 200,
        optimizer_compute_bytes: 400,
        generation_compute_bytes: 700,
        dequant_scratch_bytes: 50,
        trainable_parameter_bytes: 1,
        trainable_gradient_bytes: 2,
        optimizer_state_bytes: 4,
        host_dataset_bytes: 9,
        ..Default::default()
    };
    let resources = estimate.resources();
    // The runtime holds both contexts at once, so the peak is the sum. A
    // `max` here would hide 400 bytes and admit a run the device refuses.
    assert_eq!(resources.device_peak_bytes, estimate.device_bytes());
    assert_eq!(
        resources.device_peak_bytes,
        1_000 + 100 + 200 + 400 + 700 + 50 + 7
    );
    // The scratch appears in both phase breakdowns because either graph may
    // use it, and it is one buffer: counted once in the peak.
    assert_eq!(resources.optimizer_transient.bytes, 450);
    assert_eq!(resources.generation_transient.bytes, 750);
    assert_eq!(resources.host_peak_bytes, estimate.host_bytes());
    assert!(resources.lower_bound_device_bytes <= resources.device_peak_bytes);
    assert_eq!(
        resources.upper_bound_device_bytes,
        resources.device_peak_bytes
    );
}
