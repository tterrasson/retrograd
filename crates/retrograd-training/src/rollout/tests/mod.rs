//! Unit tests for the rollout building blocks, split by the sibling file they
//! exercise: `prompts` and `judge` cover reading prompts and rendering judged
//! groups, `reward` the reward-process protocol, `weights` the per-token
//! objective coefficients, `sampling` the row geometry and decode waves,
//! `packing` the physical batches, `step` the optimizer-step accounting, and
//! `driver` the scheduler-based rollout runs on a fake backend. The helpers
//! here are the ones several of those files share.

mod driver;
mod judge;
mod packing;
mod prompts;
mod reward;
mod sampling;
mod step;
mod weights;

use super::step::GrpoObjective;
use retrograd_core::ImportanceSamplingLevel;

/// Builds the four objective values by name so call sites state which value is
/// the clip range, KL coefficient, or loss denominator.
fn objective(
    clip_range_low: f32,
    clip_range_high: f32,
    kl_coefficient: f32,
    loss_denominator: usize,
) -> GrpoObjective {
    GrpoObjective {
        clip_range_low,
        clip_range_high,
        kl_coefficient,
        loss_denominator,
        importance_sampling: ImportanceSamplingLevel::Token,
    }
}

/// [`objective`], with GSPO's sequence-level ratio.
fn sequence_objective(
    clip_range_low: f32,
    clip_range_high: f32,
    kl_coefficient: f32,
    loss_denominator: usize,
) -> GrpoObjective {
    GrpoObjective {
        importance_sampling: ImportanceSamplingLevel::Sequence,
        ..objective(
            clip_range_low,
            clip_range_high,
            kl_coefficient,
            loss_denominator,
        )
    }
}

fn temp_prompts(name: &str, source: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("retrograd-prompts-{name}-"))
        .tempdir()
        .expect("create the prompts directory");
    let path = dir.path().join("prompts.jsonl");
    std::fs::write(&path, source).unwrap();
    (dir, path)
}

fn shell(script: &str) -> Vec<String> {
    vec!["/bin/sh".into(), "-c".into(), script.into()]
}
