//! Unit tests for the shared contract types.

use super::*;
use crate::error::Error;

#[test]
fn device_ffi_values_match_the_c_header() {
    // These must stay in lock-step with retro_device in
    // runtime/include/retro_lora_train.h (AUTO=0, CPU=1, GPU=2). A silent
    // drift here would mis-select the backend at runtime.
    assert_eq!(Device::Auto.as_ffi(), 0);
    assert_eq!(Device::Cpu.as_ffi(), 1);
    assert_eq!(Device::Gpu.as_ffi(), 2);
}

#[test]
fn rir_device_reject_ids_stay_distinct_from_portable_rejects() {
    assert_eq!(KernelReject::from_id(7), KernelReject::IntegerRange);
    assert_eq!(KernelReject::from_id(11), KernelReject::DeviceGrid);
    assert_eq!(KernelReject::from_id(12), KernelReject::DeviceAlignment);
    assert_eq!(KernelReject::from_id(13), KernelReject::OpVariant);
}

/// The bucket count is ABI: the C side copies `GGML_RIR_REJECT_COUNT`
/// entries into an array this constant sizes, so a taxonomy that grows
/// without this growing writes past the end. The
/// `static_assert` in retro_probe.cpp holds C against ggml; this holds Rust
/// against the enum it mirrors - every id below `KERNEL_REJECT_COUNT` must
/// be a value this build knows.
#[test]
fn every_reject_bucket_has_a_known_reason() {
    for id in 0..KERNEL_REJECT_COUNT as i32 {
        assert!(
            !matches!(KernelReject::from_id(id), KernelReject::Unknown(_)),
            "bucket {id} has no known reason: \
             KERNEL_REJECT_COUNT and KernelReject diverged"
        );
    }
    assert!(matches!(
        KernelReject::from_id(KERNEL_REJECT_COUNT as i32),
        KernelReject::Unknown(_)
    ));
}

#[test]
fn device_default_is_auto() {
    assert_eq!(Device::default(), Device::Auto);
}

#[test]
fn eval_metrics_report_mean_loss_and_perplexity() {
    let metrics = EvalMetrics {
        negative_log_likelihood: 6.0,
        supervised_tokens: 3,
    };
    assert_eq!(metrics.loss(), 2.0);
    assert!((metrics.perplexity() - 2.0_f64.exp()).abs() < 1.0e-12);
}

#[test]
fn device_parser_does_not_promise_a_backend_it_cannot_select() {
    for alias in ["metal", "Vulkan", "cuda", "CUDA"] {
        assert!(alias.parse::<Device>().is_err(), "{alias}");
    }
    assert_eq!(" auto ".parse::<Device>().unwrap(), Device::Auto);
    assert_eq!("CPU".parse::<Device>().unwrap(), Device::Cpu);
    assert!("tpu".parse::<Device>().is_err());
}

#[test]
fn qv_target_set_expands_to_q_and_v_projections() {
    let patterns = TargetSet::QV.patterns();
    assert_eq!(
        patterns,
        vec![
            "blk.*.attn_q.weight".to_string(),
            "blk.*.attn_v.weight".to_string(),
        ]
    );
}

#[test]
fn explicit_patterns_are_passed_through_verbatim() {
    let custom = vec!["blk.0.ffn_up.weight".to_string()];
    let patterns = TargetSet::Patterns(custom.clone()).patterns();
    assert_eq!(patterns, custom);
}

#[test]
fn lora_qv_constructor_sets_expected_defaults() {
    let cfg = LoraConfig::qv(8, 16.0);
    assert_eq!(cfg.rank, 8);
    assert_eq!(cfg.alpha, 16.0);
    assert_eq!(cfg.dropout, 0.0);
    assert_eq!(cfg.seed, 42);
    assert_eq!(cfg.dtype, LoraDtype::F16);
    assert!(matches!(cfg.targets, TargetSet::QV));
}

fn descriptor(rows: usize, width: usize, topk: usize) -> WeightedBatch {
    WeightedBatch {
        tokens: Vec::new(),
        labels: Vec::new(),
        weights: Vec::new(),
        n_rows: rows,
        n_ctx: width,
        n_topk: topk,
    }
}

#[test]
fn synthetic_weighted_shapes_reject_element_and_byte_overflow_before_length_checks() {
    for batch in [
        descriptor(usize::MAX, 2, 1),
        descriptor(usize::MAX / 4 + 1, 1, 1),
    ] {
        assert!(matches!(batch.validate(), Err(Error::Overflow(_))));
    }
    if usize::BITS > 32 {
        let width = usize::try_from(u64::from(u32::MAX) + 1).unwrap();
        assert!(matches!(
            descriptor(1, width, 1).validate(),
            Err(Error::Overflow(_))
        ));
    }
    let valid = WeightedBatch {
        tokens: vec![1; 4],
        labels: vec![1; 8],
        weights: vec![0.5; 8],
        n_rows: 2,
        n_ctx: 2,
        n_topk: 2,
    };
    assert!(valid.validate().is_ok());
}
