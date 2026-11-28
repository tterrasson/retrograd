//! The dense loss path for a head-training run, and its price in the planner:
//! the selection, not the `chunked_cross_entropy` option, decides the path.

mod common;

use common::base_training::*;

use retrograd::{Device, TrainablePolicy, TrainableSet, Trainer};

/// The dense loss path, executed. The fused backward asserts on a projection
/// that needs a gradient, inside the graph build: building the optimizer graph
/// is the gate, and the arithmetic below proves the head actually got a
/// gradient.
#[test]
fn a_run_that_trains_the_head_takes_the_dense_loss_path_and_moves_both_its_tensors() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let set = resolved_head_set(&model);
    let selected = names(&set.entries);
    assert!(
        selected.contains(&retrograd::OUTPUT_HEAD.to_string())
            && selected.contains(&retrograd::OUTPUT_HEAD_BIAS.to_string()),
        "rule 3 selects the head's weight and its bias together: {selected:?}"
    );

    // The option is on and loses to the selection; both reports say so.
    let mut trainer = Trainer::new(&model, head_config(true)).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("declare the head");
    let backend = trainer.backend_report().expect("backend report");
    assert!(
        backend.contains("chunked_cross_entropy: enabled"),
        "{backend}"
    );
    assert!(backend.contains("loss_path: dense"), "{backend}");
    assert!(
        backend.contains("loss_path_status: dense_fallback"),
        "{backend}"
    );
    let preflight = trainer.train_preflight().expect("preflight the base graph");
    assert!(preflight.contains("loss_path: dense"), "{preflight}");

    // The abort this case exists to rule out happens here, in the build.
    trainer
        .prepare_optimizer()
        .expect("the dense backward differentiates the head");

    let marked = trainer
        .marked_trainable_set()
        .expect("the marked parameters");
    let index_of = |name: &str| {
        marked
            .entries
            .iter()
            .position(|entry| entry.name == name)
            .unwrap_or_else(|| panic!("'{name}' is not marked"))
    };
    let head = index_of(retrograd::OUTPUT_HEAD);
    let bias = index_of(retrograd::OUTPUT_HEAD_BIAS);
    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let before: Vec<Vec<f32>> = [head, bias]
        .iter()
        .map(|index| parameter_values(&mut trainer, *index, sizes[*index]))
        .collect();

    train_once(&mut trainer);

    let after: Vec<Vec<f32>> = [head, bias]
        .iter()
        .map(|index| parameter_values(&mut trainer, *index, sizes[*index]))
        .collect();
    let gradients: Vec<Vec<f32>> = [head, bias]
        .iter()
        .map(|index| parameter_gradient(&mut trainer, *index))
        .collect();

    // Both halves move: a run where only one moved would mean the selection
    // and the graph disagree about what the head is.
    for (position, name) in [retrograd::OUTPUT_HEAD, retrograd::OUTPUT_HEAD_BIAS]
        .into_iter()
        .enumerate()
    {
        assert!(
            deviation(&before[position], &after[position]) > 0.0,
            "'{name}' did not move"
        );
        assert!(
            gradients[position].iter().any(|value| *value != 0.0),
            "'{name}' has an all-zero gradient, so the update was a no-op the \
             comparison above cannot distinguish from a fused-path run"
        );
        assert!(
            gradients[position].iter().all(|value| value.is_finite()),
            "'{name}' has a non-finite gradient"
        );
    }
}

/// The same selection with `chunked_cross_entropy` off: the same graph, and a
/// report that does not claim a fallback nothing fell back from.
#[test]
fn the_head_selection_decides_the_loss_path_whatever_the_option_says() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let set = resolved_head_set(&model);

    let mut trainer = Trainer::new(&model, head_config(false)).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("declare the head");
    let backend = trainer.backend_report().expect("backend report");
    assert!(
        backend.contains("chunked_cross_entropy: disabled"),
        "{backend}"
    );
    assert!(backend.contains("loss_path: dense"), "{backend}");
    assert!(
        !backend.contains("loss_path_status:"),
        "nothing fell back, so nothing should say so:\n{backend}"
    );
    trainer.prepare_optimizer().expect("build the dense graph");
}

/// A document that trains the head is priced against the dense buffer, not
/// the tiled one, asserted against the arithmetic rather than the fused
/// figure alone.
#[test]
fn the_planner_prices_the_dense_logits_buffer_for_a_head_training_document() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    let info = retrograd::model_info(&model, Device::Cpu).expect("model info");
    let head = resolved_head_set(&model);
    let norms = resolved_norm_set(&model, TrainablePolicy::Partial);
    assert!(head.trains_loss_head() && !norms.trains_loss_head());

    let config = head_config(true);
    let workload = retrograd_plan::cost::Workload {
        kind: retrograd_plan::cost::WorkloadKind::Sft,
        examples: 1,
        co_resident_bytes: 0,
    };
    let estimate = |set: &TrainableSet| {
        retrograd_plan::cost::estimate(
            &info,
            &config,
            retrograd_plan::cost::Trainable::base(set),
            &workload,
            retrograd_plan::cost::Calibration::default(),
        )
    };

    // `[n_ubatch, n_vocab]` reserved outputs, plus the dense logits and their
    // gradient: the whole vocabulary, materialized.
    let n_ubatch = u64::from(config.n_ubatch.max(1));
    let n_vocab = info.n_vocab as u64;
    let dense = 3 * n_ubatch * n_vocab * 4;
    assert_eq!(estimate(&head).logits_bytes, dense);
    // ... and the same document, differing only in whether its selection
    // reaches the head, is priced against the tiled buffer.
    assert!(
        estimate(&norms).logits_bytes < dense,
        "the option is priced for a selection that does not train the head"
    );
}
