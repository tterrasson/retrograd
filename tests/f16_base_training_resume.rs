//! Resume: a half-precision checkpoint restores the stored bytes, the
//! optimizer iteration and the next forward loss, the other update path
//! refuses the state by name, and an interrupted run lands bit-for-bit where
//! an uninterrupted one does.

mod common;

use std::path::PathBuf;

use common::f16_base_training::*;

use retrograd::checkpoint::{self, Checkpoint};
use retrograd::{Device, OptimizerKind, TensorDtype, Trainer};

/// Restores the stored bytes and the optimizer iteration, then checks the next
/// forward loss. Forward-loss parity does not establish parity of the
/// subsequent update or RNG draws.
#[test]
fn a_half_precision_checkpoint_restores_weights_iteration_and_forward_loss() {
    per_case(checkpoint_restores);
}

fn checkpoint_restores(storage: &Storage, optimizer: OptimizerKind, device: Device, master: bool) {
    let Some((model, _)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();
    let tmp = common::scratch("resume");
    let root = tmp.path();
    let set = resolved_set(&model, device);

    // Long enough that the momenta are no longer their initial zeros.
    const BEFORE: u32 = 3;

    let mut trainer =
        Trainer::new(&model, config(optimizer, device, master)).expect("load trainer");
    if row_for(&mut trainer, &storage.dtype, optimizer, master).is_none() {
        eprintln!("skipping: no row for this combination");
        return;
    }
    trainer
        .declare_trainable_set(&set)
        .expect("the selected projections");
    let mut tokens = trainer.tokenize_text(&TEXT.repeat(8)).expect("tokenize");
    tokens.truncate(ONE_ROW_TOKENS);
    // Each `train_tokens` call is one run of its own, so the checkpoint's
    // progress has to be the one the trainer actually holds, not a count of
    // the calls.
    let mut step = 0;
    for _ in 0..BEFORE {
        step = trainer
            .train_tokens(&tokens)
            .expect("a training step")
            .global_step;
    }
    // The loss of the step *after* the checkpoint, from the uninterrupted run.
    let marked = trainer.marked_trainable_set().expect("the marked set");
    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let stored: Vec<Vec<u8>> = (0..sizes.len())
        .map(|i| parameter_bytes(&mut trainer, i, sizes[i]))
        .collect();

    let state = root.join("step-000000000001.state");
    trainer
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("checkpoint a half-precision base run");
    let next_loss = trainer
        .train_tokens(&tokens)
        .expect("the step after the checkpoint")
        .train_loss;
    drop(trainer);

    let record = Checkpoint::read(&state).expect("read the checkpoint");
    let bundle = record.manifest.trainable.as_ref().expect("a base bundle");
    // A half-precision run that published F32 values would restore a
    // *different* model: every weight moved to the nearest F32, not where the
    // run left it.
    assert!(
        bundle
            .tensors
            .iter()
            .all(|tensor| tensor.dtype == storage.dtype.name()),
        "the bundle widened the values it was given"
    );
    let saved_iter = record.optimizer.iter;
    assert!(saved_iter > 1, "the counter never advanced: {saved_iter}");

    let mut resumed =
        Trainer::new(&model, config(optimizer, device, master)).expect("load trainer");
    resumed
        .declare_trainable_set(&set)
        .expect("the same selection");
    let expected = compatibility_for(&mut resumed, &model, optimizer, device, master);
    resumed
        .load_checkpoint(&state, &expected)
        .expect("restore a half-precision base checkpoint");

    // The weights came back bit-for-bit, at their storage precision.
    for (index, entry) in marked.entries.iter().enumerate() {
        assert_eq!(
            parameter_bytes(&mut resumed, index, sizes[index]),
            stored[index],
            "{} did not come back as it was stored",
            entry.name
        );
    }

    // And so did the counter the rounding stream is seeded by, read back
    // through a checkpoint taken from the *restored* trainer: the live value,
    // not the one the file was written with.
    let echo = root.join("echo.state");
    resumed
        .save_checkpoint(&echo, &metadata(&model, step))
        .expect("checkpoint the restored trainer");
    let echoed = Checkpoint::read(&echo).expect("read the echo");
    assert_eq!(
        echoed.optimizer.iter, saved_iter,
        "the optimizer iteration - and with it the seed of the rounding stream - \
         did not survive the restore"
    );

    // The forward reads the restored weights; it does not exercise the
    // rounding of the update that follows it.
    let resumed_loss = resumed
        .train_tokens(&tokens)
        .expect("the first step after the restore")
        .train_loss;
    assert_eq!(
        resumed_loss, next_loss,
        "the restored run did not reproduce the step it was interrupted before"
    );

    // No new checkpoint field was needed for any of this; the format version
    // is unchanged.
    assert_eq!(record.manifest.format_version, checkpoint::FORMAT_VERSION);

    // And the other path cannot pick this state up. A master-copy payload
    // restored into a run that keeps none would drop the copy and continue
    // from the rounded store, which is a precision downgrade in the middle of
    // a run and nothing downstream would say so; the reverse would leave the
    // master holding the store's own values while the run believes it is
    // accumulating. Either way the slot table is the run's, so the layout
    // version moved with it and the refusal comes by name.
    let mut crossed =
        Trainer::new(&model, config(optimizer, device, !master)).expect("load trainer");
    crossed
        .declare_trainable_set(&set)
        .expect("the same selection");
    let crossed_expected = compatibility_for(&mut crossed, &model, optimizer, device, !master);
    let error = crossed
        .load_checkpoint(&state, &crossed_expected)
        .expect_err("the other update path must not adopt this state");
    let message = error.to_string();
    assert!(message.contains("layout version"), "{message}");
}

/// An interrupted run and an uninterrupted one land on the same weights, to
/// the bit: `n` steps, checkpoint, fresh trainer, `m` steps must equal `n + m`
/// steps in one process.
///
/// The case the resume test above deliberately stops short of, and the one the
/// `partial` case in `tests/base_training_checkpoint.rs` cannot see because it compares
/// scores after zero further steps. What it caught: the gradient accumulators
/// are live state no checkpoint holds, and `ggml_opt_alloc` was failing to
/// clear them between accumulation windows, so an uninterrupted run fed every
/// step the sum of every window before it while a restored one started from
/// zero. The two agreed on the restored weights and on the next forward loss -
/// only the update after them differed, which is why nothing shorter than this
/// saw it.
///
/// On the F32 fixture, and on each half-precision fixture with a master copy.
/// The finding is about what the optimizer carries between steps rather than
/// about storage precision, and both of those runs remove stochastic rounding
/// from the comparison: F32 never rounds, and a master-copy run takes its step
/// in F32 and casts once. The in-place half-precision path is deliberately
/// absent - there the rounding stream is seeded by the iteration counter, so
/// the equality is a statement about that seed and not about continuity.
#[test]
fn an_interrupted_run_lands_bit_for_bit_where_an_uninterrupted_one_does() {
    per_device(|device| {
        eprintln!("--- F32, no master copy ---");
        interrupted_run_continuity(f32_fixture!(), None, device, false);
        for storage in storages() {
            let Some((model, _)) = storage.pair() else {
                continue;
            };
            eprintln!("--- {} with a master copy ---", storage.dtype);
            interrupted_run_continuity(model, Some(&storage.dtype), device, true);
        }
    });
}

fn interrupted_run_continuity(
    model: PathBuf,
    dtype: Option<&TensorDtype>,
    device: Device,
    master: bool,
) {
    let _guard = common::serialize_models();
    let tmp = common::scratch("continuity");
    let root = tmp.path();
    let set = resolved_set(&model, device);

    // Both halves are longer than one step: with `n_batch / n_ubatch` micro
    // batches per step, a single step on each side would accumulate one window
    // and never compare a second one against what the first left behind.
    const BEFORE: u32 = 3;
    const AFTER: u32 = 3;

    let row = |trainer: &mut Trainer| -> Vec<i32> {
        let mut tokens = trainer.tokenize_text(&TEXT.repeat(8)).expect("tokenize");
        tokens.truncate(ONE_ROW_TOKENS);
        tokens
    };
    let weights = |trainer: &mut Trainer| -> Vec<Vec<u8>> {
        let marked = trainer.marked_trainable_set().expect("the marked set");
        marked
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| parameter_bytes(trainer, index, entry.n_bytes))
            .collect()
    };

    // The reference: every step in one process.
    let mut straight =
        Trainer::new(&model, config(OptimizerKind::AdamW, device, master)).expect("load trainer");
    if let Some(dtype) = dtype
        && row_for(&mut straight, dtype, OptimizerKind::AdamW, master).is_none()
    {
        eprintln!("skipping: no row for this combination");
        return;
    }
    straight
        .declare_trainable_set(&set)
        .expect("the selected projections");
    let tokens = row(&mut straight);
    for _ in 0..BEFORE + AFTER {
        straight.train_tokens(&tokens).expect("a training step");
    }
    let reference = weights(&mut straight);
    drop(straight);

    // The same run, interrupted after `BEFORE`.
    let mut first =
        Trainer::new(&model, config(OptimizerKind::AdamW, device, master)).expect("load trainer");
    first
        .declare_trainable_set(&set)
        .expect("the same selection");
    let mut step = 0;
    for _ in 0..BEFORE {
        step = first
            .train_tokens(&tokens)
            .expect("a training step")
            .global_step;
    }
    let state = root.join("interrupted.state");
    first
        .save_checkpoint(&state, &metadata(&model, step))
        .expect("checkpoint the interrupted run");
    drop(first);

    let mut resumed =
        Trainer::new(&model, config(OptimizerKind::AdamW, device, master)).expect("load trainer");
    resumed
        .declare_trainable_set(&set)
        .expect("the same selection");
    let expected = compatibility_for(&mut resumed, &model, OptimizerKind::AdamW, device, master);
    resumed
        .load_checkpoint(&state, &expected)
        .expect("restore the checkpoint");
    for _ in 0..AFTER {
        resumed.train_tokens(&tokens).expect("a training step");
    }
    let continued = weights(&mut resumed);

    let marked = resumed.marked_trainable_set().expect("the marked set");
    assert_eq!(continued.len(), reference.len());
    for (index, entry) in marked.entries.iter().enumerate() {
        let differing = reference[index]
            .iter()
            .zip(&continued[index])
            .filter(|(left, right)| left != right)
            .count();
        assert_eq!(
            differing,
            0,
            "{} differs in {differing} of {} bytes between the interrupted run \
             and the uninterrupted one",
            entry.name,
            reference[index].len()
        );
    }
}
