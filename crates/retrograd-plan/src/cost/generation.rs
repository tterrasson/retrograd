//! The generation-context posts (RL only): whether the runtime builds a
//! dedicated context, the batch it derives, and the host rollout buffer.

use retrograd_core::{ModelInfo, TrainConfig};

use super::product;

/// Whether the runtime builds a dedicated generation context, in exactly the
/// conditions `retro_backend.cpp` builds one.
pub(crate) fn has_generation_context(training: &TrainConfig, concurrency: u64) -> bool {
    concurrency > 1 || training.fast_generation_context || training.generation_batch != 0
}

/// The generation context's batch, mirroring the runtime's derivation: the
/// largest value keeping the reserved output buffer inside 64 MiB, capped by
/// `n_ctx` and 512, then raised to the concurrency so one decode wave fits a
/// single launch.
///
/// Public because the first memory lever needs it: `generation_batch = 0` means
/// "let the runtime derive it", and a lever cannot lower a number it cannot see.
pub fn generation_batch(training: &TrainConfig, model: &ModelInfo, concurrency: u64) -> u64 {
    let derived = if training.generation_batch != 0 {
        training.generation_batch as u64
    } else {
        let budget = 64u64 << 20;
        let affordable = (budget / (model.n_vocab.max(1) as u64 * 4)).max(1);
        (training.n_ctx as u64).min(512).min(affordable)
    };
    derived.max(concurrency)
}

/// Trajectories held on the host for one update: tokens, logprobs and the
/// weights the packed step consumes, at four bytes a position each.
pub(crate) fn rollout_host_bytes(rollouts_per_update: u64, n_ctx: u64) -> u64 {
    product([rollouts_per_update, n_ctx, 4, 4])
}
