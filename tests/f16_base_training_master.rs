//! The master copy: a master-copy run's store is its own F32 master rounded
//! once, bit for bit, and a master copy of every parameter fits the static
//! context the allocator sized for it.

mod common;

use common::f16_base_training::*;

use retrograd::checkpoint::{self, Checkpoint};
use retrograd::{
    Device, OptimizerKind, ProbeInputs, TrainConfig, TrainablePolicy, TrainableRunConfig,
    TrainableSelector, Trainer, probe_op, resolve_base, tensor_inventory,
};

/// `values` rounded once onto `storage`'s grid, through the same reference row
/// conversion the cast lane compares a device against. One rounding oracle for
/// the file, and it is the runtime's own.
fn rounded_to_store(storage: &Storage, values: &[f32]) -> Vec<f32> {
    let ne = [values.len() as i64, 1, 1, 1];
    let both = probe_op(
        storage.cast_probe(),
        false,
        ProbeInputs::pair(ne, values, ne, values),
        [0.0, 0.0],
        2 * values.len(),
    )
    .expect("round a vector onto the store's grid");
    both[values.len()..].to_vec()
}

/// A master-copy run's store *is* its master copy, rounded once.
///
/// The assertion is an equality and not a tolerance band, because that
/// equality is what a master copy means: the update accumulates in F32 and the
/// store is written by a single round-to-nearest cast of the result, so the
/// parameter is a function of the master and of nothing else. Nothing here is
/// compared against a second run, so nothing here has to allow for one.
///
/// It is also what checks the second half of the two-node step: the cast has
/// to land in the *model's* buffer, and a run whose `ggml_cpy` wrote a graph
/// copy would leave the store where the previous step left it while the master
/// moved on. The master is read back out of a checkpoint, which is the same
/// enumeration a resume reads, so the slot being checkpointable at all is
/// checked here too.
///
/// CPU only: it compares a run against itself rather than a backend against a
/// backend, and the device lanes are the rows in the table.
#[test]
fn the_store_of_a_master_copy_run_is_its_master_rounded_once() {
    for storage in storages() {
        for optimizer in optimizers() {
            eprintln!("--- {} under {optimizer} ---", storage.dtype);
            the_store_follows_the_master(&storage, optimizer);
        }
    }
}

fn the_store_follows_the_master(storage: &Storage, optimizer: OptimizerKind) {
    let Some((model, _)) = storage.pair() else {
        return;
    };
    let device = Device::Cpu;
    let _guard = common::serialize_models();
    let tmp = common::scratch("master");
    let root = tmp.path();

    let mut trainer =
        Trainer::new(&model, config(optimizer, device, true)).expect("load the stored trainer");
    if row_for(&mut trainer, &storage.dtype, optimizer, true).is_none() {
        eprintln!("skipping: no master row for this combination here");
        return;
    }
    trainer
        .declare_trainable_set(&resolved_set(&model, device))
        .expect("the selected projections");
    trainer
        .prepare_optimizer()
        .expect("a half-precision base set with a master copy is marked");
    // The report says which path ran, so a lane that silently measured the
    // in-place one cannot pass.
    assert_eq!(report_line(&mut trainer, "base_master_copy"), "f32");

    let marked = trainer.marked_trainable_set().expect("the marked set");
    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let before: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, &storage.dtype, sizes[index]))
        .collect();
    assert_eq!(train_one_row(&mut trainer), 1);
    let stored: Vec<Vec<f32>> = (0..sizes.len())
        .map(|index| parameter_values(&mut trainer, index, &storage.dtype, sizes[index]))
        .collect();

    // The master copies, read where a resume would read them.
    let state = root.join("after.state");
    trainer
        .save_checkpoint(&state, &metadata(&model, 1))
        .expect("checkpoint a master-copy run");
    let record = Checkpoint::read(&state).expect("read the checkpoint");
    let payload =
        std::fs::read(state.join(checkpoint::OPTIMIZER_STATE_FILE)).expect("the state payload");

    let mut moved = 0_usize;
    for (index, entry) in marked.entries.iter().enumerate() {
        let slot = record
            .optimizer
            .slots
            .iter()
            .find(|slot| slot.owner == entry.name && slot.slot == retrograd::MASTER_SLOT)
            .unwrap_or_else(|| panic!("{} has no master copy in the checkpoint", entry.name));
        assert_eq!(slot.dtype, "f32", "{}", entry.name);
        assert_eq!(
            slot.n_bytes,
            entry.n_elements * 4,
            "{} keeps one F32 per element",
            entry.name
        );
        let start = usize::try_from(slot.offset).expect("a host-sized offset");
        let end = start + usize::try_from(slot.n_bytes).expect("a host-sized slot");
        let master = read_f32(&payload[start..end]);
        let expected = rounded_to_store(storage, &master);

        let differing: Vec<usize> = (0..expected.len())
            .filter(|&i| stored[index][i].to_bits() != expected[i].to_bits())
            .collect();
        assert!(
            differing.is_empty(),
            "{}: {} of {} stored elements are not this run's own master copy rounded once \
             into the {} store (first at {}: {:e} against {:e}, master {:e})",
            entry.name,
            differing.len(),
            expected.len(),
            storage.dtype,
            differing[0],
            stored[index][differing[0]],
            expected[differing[0]],
            master[differing[0]],
        );
        // And the master is not the store widened: it carries values the store
        // cannot hold, which is the entire reason it exists.
        assert!(
            master
                .iter()
                .zip(&expected)
                .any(|(held, rounded)| held != rounded),
            "{}: every master value is exactly on the {} grid, so the copy is carrying \
             nothing the store could not",
            entry.name,
            storage.dtype
        );
        moved += before[index]
            .iter()
            .zip(&stored[index])
            .filter(|(a, b)| a != b)
            .count();
    }
    // An equality nothing moved would be an equality between two copies of the
    // starting weights.
    assert!(
        moved > 0,
        "{}: the step landed back on every weight it started from",
        storage.dtype
    );
    eprintln!(
        "{} under {optimizer}: {moved} stored element(s) moved, every one of them onto the \
         grid point its own F32 master rounds to",
        storage.dtype
    );
}

/// A whole model's worth of master copies fits in the context the allocator
/// sized for them.
///
/// The master slot is one tensor per half-precision parameter that no
/// optimizer's slot table declares, so the loop that sizes `ctx_static` has to
/// count it separately from the tables. It did not: a run that marks a handful
/// of parameters still fit, because the shared-slot headroom the same context
/// reserves (four slots per optimizer, sixteen tensors) absorbed the
/// shortfall, and every lane above marks eight. A 319-tensor full-finetuning
/// run does not - `ggml_new_tensor` returns null inside `ggml_opt_slot_alloc`
/// and ggml aborts the process rather than refusing.
///
/// The smallest set that outruns that headroom is the whole fixture, which is
/// why this case marks `full` where the rest of the file marks two
/// projections. One step is enough: the abort is in the allocator, before any
/// arithmetic.
#[test]
fn a_master_copy_of_every_parameter_fits_the_context_the_allocator_sized() {
    for storage in storages() {
        for optimizer in optimizers() {
            eprintln!("--- {} under {optimizer}, whole model ---", storage.dtype);
            whole_model_master_copy(&storage, optimizer);
        }
    }
}

fn whole_model_master_copy(storage: &Storage, optimizer: OptimizerKind) {
    let Some((model, _)) = storage.pair() else {
        return;
    };
    let device = Device::Cpu;
    let _guard = common::serialize_models();

    let inventory = tensor_inventory(&model, device).expect("read the tensor inventory");
    let set = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .expect("the fixture is unquantized, so every eligible tensor resolves");
    let half = set
        .base_entries()
        .filter(|entry| entry.dtype == storage.dtype)
        .count();
    // The headroom that hid this: four shared slots per optimizer, four
    // optimizers. A fixture that stopped outrunning it would make this case
    // pass for a reason that has nothing to do with the fix.
    assert!(
        half > 16,
        "{half} half-precision parameter(s) fit inside the shared-slot headroom, so this          case no longer reaches the sizing it exists to check"
    );

    let mut trainer = Trainer::new(
        &model,
        TrainConfig {
            trainable: TrainableRunConfig {
                policy: TrainablePolicy::Full,
                selector: TrainableSelector::default(),
                optimizer,
            },
            ..config(optimizer, device, true)
        },
    )
    .expect("load trainer");
    if row_for(&mut trainer, &storage.dtype, optimizer, true).is_none() {
        eprintln!("skipping: no master row for this combination here");
        return;
    }
    trainer
        .declare_trainable_set(&set)
        .expect("every eligible tensor");
    trainer
        .prepare_optimizer()
        .expect("a master copy per parameter is allocated, not aborted on");
    assert_eq!(report_line(&mut trainer, "base_master_copy"), "f32");
    assert_eq!(train_one_row(&mut trainer), 1);
    eprintln!(
        "{} under {optimizer}: {} parameter(s), {half} of them with a master copy",
        storage.dtype,
        set.base_entries().count()
    );
}

