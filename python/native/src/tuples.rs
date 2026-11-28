//! The plain-tuple shapes the Python side reads back: metrics and progress
//! cross as tuples, and so do the resolved trainable set and the resume record.

use retrograd::TrainMetrics;
use retrograd::training::Progress;

pub(crate) type MetricsTuple = (u32, bool, u64, f32, f32, f32, f32);
pub(crate) type ProgressTuple = (MetricsTuple, Vec<(String, f32)>);
/// name, role, dtype, ggml dimensions, elements, stored bytes.
pub(crate) type TrainableEntryTuple = (String, String, String, Vec<i64>, u64, u64);
/// policy, resolved entries, eligible tensors left out with the reason.
pub(crate) type TrainableSetTuple = (String, Vec<TrainableEntryTuple>, Vec<(String, String)>);
/// global_step, epoch, cursor, seeds, adapter, trainable bundle, optimizer
/// graph present at save time, slots restored.
pub(crate) type ResumeTuple = (
    u64,
    u64,
    u64,
    Vec<(String, u64)>,
    Option<String>,
    Option<String>,
    bool,
    usize,
);

pub(crate) fn metrics_tuple(metrics: TrainMetrics) -> MetricsTuple {
    (
        metrics.epoch,
        metrics.epoch_complete,
        metrics.global_step,
        metrics.train_loss,
        metrics.eval_loss,
        metrics.tokens_per_second,
        metrics.learning_rate,
    )
}

pub(crate) fn progress_tuple(progress: Progress) -> ProgressTuple {
    (
        metrics_tuple(progress.metrics),
        progress
            .values
            .into_iter()
            .map(|value| (value.name.into_owned(), value.value))
            .collect(),
    )
}
