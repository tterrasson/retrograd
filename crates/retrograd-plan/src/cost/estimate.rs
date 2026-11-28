//! The pass that fills a [`MemoryEstimate`]: every cost post sized from the
//! model geometry, the training configuration and the workload.

use retrograd_core::{ModelInfo, TrainConfig, TrainableSet};

use super::compute::{checkpoint_element_bytes, dequant_scratch, logits_estimate};
use super::generation::{generation_batch, has_generation_context, rollout_host_bytes};
use super::kv::{
    blocked_kv_cache_bytes, generation_kv_block, kv_element_bytes, recurrent_state_bytes,
};
use super::posts::MemoryEstimate;
use super::trainable::{Trainable, keeps_master_copy, lora_element_bytes, trainable_parameters};
use super::workload::{Calibration, Workload, WorkloadKind};
use super::{product, total};

/// Live tensors the backward pass keeps per transformer layer, in units of
/// `n_tokens × n_embd × 4`.
///
/// A judgement call, not a derivation: the residual stream is retained at the
/// layer boundary, the norm inputs, the attention projections and the FFN
/// intermediate all live at once inside a layer, and each has a gradient
/// counterpart. Twelve is above what a careful count gives on a plain
/// llama-style block, which is the side to err on. Calibration corrects it.
const ACTIVATION_TENSORS_PER_LAYER: u64 = 12;

/// Layers whose activations are live at once when gradient checkpointing is on:
/// the retained checkpoints, plus one segment being recomputed.
const RECOMPUTED_SEGMENTS: u64 = 1;

/// Estimates the footprint of one configuration.
///
/// `trainable` carries whichever halves the policy has; a base policy missing
/// its set is refused upstream by [`crate::base_training_unpriced`].
pub fn estimate(
    model: &ModelInfo,
    training: &TrainConfig,
    trainable: Trainable<'_>,
    workload: &Workload,
    calibration: Calibration,
) -> MemoryEstimate {
    let lora = trainable.adapter;
    let n_ctx = training.n_ctx as u64;
    let n_ubatch = training.n_ubatch.max(1) as u64;
    let n_embd = model.n_embd as u64;
    let n_layer = model.n_layer.max(1) as u64;
    let n_vocab = model.n_vocab as u64;

    let model_weight_bytes = if model.model_size_bytes > 0 {
        model.model_size_bytes
    } else {
        model.file_size_bytes
    };

    // --- Optimizer KV ------------------------------------------------------
    // `kv_unified = true` in the runtime, so the cache holds `n_ctx` cells in
    // total whatever `n_seq_max` is.
    let optimizer_kv_bytes = total([
        model.kv_cache_bytes(n_ctx, kv_element_bytes(training.kv_dtype)),
        recurrent_state_bytes(model, training.n_seq_max.max(1) as u64),
    ]);

    // --- Activations -------------------------------------------------------
    // Retained layer outputs, plus the segment currently being recomputed, over
    // the layers the backward actually reaches. The blocks below the lowest
    // trainable one carry no backward node, so their forward tensors are freed
    // as they are consumed (see the `the_backward_prunes_the_blocks_below_...`
    // test in `tests/base_training_pruning.rs`).
    let backward_layers = trainable.backward_layers(n_layer);
    let per_layer_tokens = product([n_ubatch, n_embd]);
    let activation_bytes = if training.gradient_checkpointing {
        let every = training.checkpoint_every_n_layers.max(1) as u64;
        let retained = backward_layers.div_ceil(every);
        let checkpoints = product([
            retained,
            per_layer_tokens,
            checkpoint_element_bytes(training.checkpoint_dtype),
        ]);
        let recompute = product([
            product([every, RECOMPUTED_SEGMENTS]).min(backward_layers),
            per_layer_tokens,
            ACTIVATION_TENSORS_PER_LAYER,
            4,
        ]);
        total([checkpoints, recompute])
    } else {
        product([
            backward_layers,
            per_layer_tokens,
            ACTIVATION_TENSORS_PER_LAYER,
            4,
        ])
    };

    // --- Attention scores --------------------------------------------------
    // `[n_ctx, n_ubatch, n_head]` forward plus its gradient. The differentiable
    // optimizer context runs without flash attention, so this is materialized.
    let attention_bytes = product([2, model.n_head.max(1) as u64, n_ubatch, n_ctx, 4]);

    // --- Vocabulary logits -------------------------------------------------
    // The loss graph, not the option: a run that trains the projection head
    // takes the dense path, because the fused loss differentiates only its
    // hidden-state input.
    let fused_loss = training.chunked_cross_entropy
        && !trainable.base.is_some_and(TrainableSet::trains_loss_head);
    let logits_bytes = logits_estimate(model, training, n_ubatch, fused_loss);

    let optimizer_compute_bytes = scale(
        total([activation_bytes, attention_bytes, logits_bytes]),
        calibration.compute_scale,
    );

    // --- Generation context (RL only) --------------------------------------
    let (generation_kv_bytes, generation_compute_bytes, host_rollout_bytes) = match workload.kind {
        WorkloadKind::Sft => (0, 0, 0),
        WorkloadKind::Rollout {
            rollouts_per_update,
        } => {
            let concurrency = training.generation_concurrency.max(1) as u64;
            if !has_generation_context(training, concurrency) {
                // Sampling shares the optimizer context: no second cache, and
                // the rollouts still sit on the host.
                (0, 0, rollout_host_bytes(rollouts_per_update, n_ctx))
            } else {
                let kv = total([
                    blocked_kv_cache_bytes(
                        model,
                        product([n_ctx, concurrency]),
                        generation_kv_block(training),
                    ),
                    recurrent_state_bytes(model, concurrency),
                ]);
                let batch = generation_batch(training, model, concurrency);
                // The output buffer llama.cpp reserves for the context, plus one
                // wave of activations.
                let compute = total([
                    product([batch, n_vocab, 4]),
                    product([batch, n_embd, ACTIVATION_TENSORS_PER_LAYER, 4]),
                ]);
                (
                    kv,
                    scale(compute, calibration.compute_scale),
                    rollout_host_bytes(rollouts_per_update, n_ctx),
                )
            }
        }
    };

    // --- Trainable set and optimizer state ---------------------------------
    // Two halves, summed. The adapter's factors sit *next to* the model and
    // add parameter bytes to the budget; the resolved base tensors are already
    // *inside* its weights, so only their gradients and optimizer state are
    // new. That is what `trainable_parameters_are_model_subset` records.
    let adapter_elements = trainable_parameters(model, lora);
    let adapter_parameter_bytes = product([
        adapter_elements,
        lora.map_or(0, |lora| lora_element_bytes(lora.dtype)),
    ]);
    let base = trainable.base.filter(|set| !set.is_empty());
    let base_elements = base.map_or(0, TrainableSet::n_parameters);
    let trainable_parameter_bytes = total([
        adapter_parameter_bytes,
        base.map_or(0, TrainableSet::parameter_bytes),
    ]);
    let trainable_gradient_bytes = product([total([adapter_elements, base_elements]), 4]);
    // The optimizer's own formula rather than AdamW's `8N`: an SGD run planned
    // against `8N` is over-budgeted by the whole optimizer. The adapter half
    // goes through the element-count entry point; the base half through the
    // resolved set, which is what Muon's shape rule needs.
    let optimizer = training.trainable.optimizer;
    let master_weights = keeps_master_copy(training, base);
    // The adapter's factors keep a master copy only when the run named one:
    // `auto` looks at the base tensors, and a rank-16 factor sits far above
    // its own grid anyway.
    let adapter_master_bytes =
        if master_weights && lora.is_some_and(|lora| lora_element_bytes(lora.dtype) == 2) {
            product([adapter_elements, 4])
        } else {
            0
        };
    let optimizer_state_bytes = total([
        optimizer.adapter_state_bytes(adapter_elements),
        adapter_master_bytes,
        base.map_or(0, |set| {
            optimizer.state_bytes_with_master(set, master_weights)
        }),
    ]);
    // Neither answer is right for a hybrid set, and the conservative one is
    // "added on top": the runtime's own report makes the same choice, so a
    // hybrid budget over-counts its base half in both places rather than
    // disagreeing with itself.
    let trainable_parameters_are_model_subset = base.is_some() && adapter_parameter_bytes == 0;

    MemoryEstimate {
        model_weight_bytes,
        co_resident_bytes: workload.co_resident_bytes,
        dequant_scratch_bytes: scale(dequant_scratch(model, training), calibration.scratch_scale),
        optimizer_kv_bytes,
        optimizer_compute_bytes,
        activation_bytes,
        attention_bytes,
        logits_bytes,
        generation_kv_bytes,
        generation_compute_bytes,
        trainable_parameter_bytes,
        trainable_gradient_bytes,
        optimizer_state_bytes,
        trainable_parameters_are_model_subset,
        // `tokens` and `labels`, one `i32` each per position.
        host_dataset_bytes: product([workload.examples, n_ctx, 8]),
        host_rollout_bytes,
    }
}

fn scale(bytes: u64, factor: f64) -> u64 {
    if factor == 1.0 {
        return bytes;
    }
    ((bytes as f64) * factor.max(0.0)) as u64
}
