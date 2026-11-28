//! Admission: which (storage, optimizer, backend, update path) combinations
//! a half-precision base set is admitted on - each fixture pair asserted as
//! one model at two storage precisions, the dtype screen against the declared
//! table, the table against the running backend and its own probe, the
//! preflight's refusal of a rate under the store's grid, a marked set that
//! carries a gradient and moves, and the F32-only optimizer's refusal by
//! name.

mod common;

use common::f16_base_training::*;

use retrograd::{
    BASE_DTYPE_TABLE, MIN_BASE_STEP_ULPS, Device, OptimizerKind, TensorDtype, TrainConfig, Trainer,
    base_dtype_admits, base_dtype_capability, tensor_inventory,
};

/// Each fixture pair is a control, asserted rather than assumed: same names,
/// same shapes, same *numbers*, different storage.
#[test]
fn each_fixture_pair_is_one_model_at_two_storage_precisions() {
    for storage in storages() {
        let Some((model, control)) = storage.pair() else {
            continue;
        };
        let left = tensor_inventory(&control, Device::Cpu).expect("read the control inventory");
        let right = tensor_inventory(&model, Device::Cpu).expect("read the stored inventory");
        assert_eq!(left.architecture, right.architecture);
        assert_eq!(left.n_layer, right.n_layer);
        assert_eq!(left.tensors.len(), right.tensors.len());

        let mut matrices = 0_usize;
        let mut vectors = 0_usize;
        for (a, b) in left.tensors.iter().zip(&right.tensors) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.ne, b.ne, "{}", a.name);
            assert_eq!(a.n_elements, b.n_elements, "{}", a.name);
            assert_eq!(a.dtype, TensorDtype::F32, "{}", a.name);
            if a.ne[1] > 1 {
                assert_eq!(b.dtype, storage.dtype, "{}", b.name);
                assert_eq!(b.n_bytes, a.n_bytes / 2, "{}", b.name);
                matrices += 1;
            } else {
                // Vectors stay F32 in both, as a real half-precision GGUF does,
                // which makes each fixture the mixed case: one run marks both
                // precisions.
                assert_eq!(b.dtype, TensorDtype::F32, "{}", b.name);
                vectors += 1;
            }
        }
        assert!(matrices > 0 && vectors > 0, "{matrices} / {vectors}");
    }
}

/// The dtype screen, and the terms it does *not* answer alone.
#[test]
fn the_dtype_screen_is_a_screen_and_the_row_is_the_admission() {
    assert!(TensorDtype::F32.is_trainable_base());
    assert!(TensorDtype::F16.is_trainable_base());
    assert!(TensorDtype::BF16.is_trainable_base());
    assert!(!TensorDtype::from_ggml_name("Q4_K").is_trainable_base());

    // Passing the screen is not admission: the optimizer and the backend are
    // asked separately and either can refuse.
    assert!(!base_dtype_admits(
        &TensorDtype::F16,
        OptimizerKind::Muon,
        "CPU",
        false
    ));
    assert!(!base_dtype_admits(
        &TensorDtype::F16,
        OptimizerKind::AdamW,
        "a-backend-no-lane-has-run",
        false
    ));
    // Nor does the master path admit what the in-place one does: the two are
    // measured separately, and a backend that carries one may carry neither
    // the other's kernel nor the other's evidence.
    assert!(!base_dtype_admits(
        &TensorDtype::F16,
        OptimizerKind::AdamW,
        "a-backend-no-lane-has-run",
        true
    ));
    assert!(!BASE_DTYPE_TABLE.is_empty(), "the widening has no row");
}

/// The declared table and the running backend agree on the marking in both
/// directions: a row means it succeeds, no row means it is refused by name. Only the backend this process runs on can be asked, which
/// is also why a row is written per measured backend.
#[test]
fn the_row_and_the_running_backend_agree_on_whether_a_storage_is_admitted() {
    per_case(table_agrees_with_backend);
}

fn table_agrees_with_backend(
    storage: &Storage,
    optimizer: OptimizerKind,
    device: Device,
    master: bool,
) {
    let Some((model, _)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();

    let set = resolved_set(&model, device);
    let mut trainer =
        Trainer::new(&model, config(optimizer, device, master)).expect("load trainer");
    let registry = backend_registry(&mut trainer);
    let tabled = base_dtype_capability(&storage.dtype, optimizer, &registry, master).is_some();
    // The device's own probe, which is neither the table nor the refusal. It
    // answers for the *in-place* step, so it is only the second opinion on the
    // in-place path; with a master copy the step that runs is the F32 one and
    // the store is written by a cast, which is why a backend can be admitted
    // there while this probe says no.
    //
    // A row needs the probe, but the probe does not make a row: it asks about
    // the update alone, and a backend can carry the update kernel while its
    // backward cannot run a weight of that dtype through OUT_PROD.
    let probed = device_probe_admits(&mut trainer, &storage.dtype, optimizer);
    if !master {
        assert!(
            !tabled || probed,
            "{registry}: the table admits {} under {optimizer} and the device's probe \
             refuses it",
            storage.dtype
        );
    }

    trainer
        .declare_trainable_set(&set)
        .expect("the selected projections");
    let named = storage.dtype.name().to_ascii_lowercase();
    match trainer.prepare_optimizer() {
        Ok(()) => assert!(
            tabled,
            "{registry} marked a {} base set under {optimizer} that no row admits",
            storage.dtype
        ),
        Err(error) => {
            assert!(
                !tabled,
                "{registry} refused a combination it has a row for: {error}"
            );
            let message = error.to_string();
            // The refusal names all three coordinates, because all three are
            // what a reader has to change.
            assert!(message.contains(&named), "{message}");
            assert!(message.contains(optimizer.as_str()), "{message}");
            assert!(message.contains(&registry), "{message}");
        }
    }
}

/// The row admits the store; whether this rate can move it is a separate
/// check, and it is refused when the step is far under one ulp - unless the
/// run keeps a master copy, where there is no in-place store for the grid to
/// be a floor on.
#[test]
fn a_rate_under_the_grid_of_a_half_precision_store_is_refused() {
    per_case(rate_under_the_grid);
}

/// A rate under every grid this build stores a weight on.
const RATE_UNDER_EVERY_GRID: f32 = 1.0e-12;

fn rate_under_the_grid(storage: &Storage, optimizer: OptimizerKind, device: Device, master: bool) {
    let Some((model, control)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();

    let tiny = |optimizer, device, master| TrainConfig {
        learning_rate: RATE_UNDER_EVERY_GRID,
        ..config(optimizer, device, master)
    };
    let set = resolved_set(&model, device);
    let mut trainer = Trainer::new(&model, tiny(optimizer, device, master)).expect("load trainer");
    if row_for(&mut trainer, &storage.dtype, optimizer, master).is_none() {
        eprintln!("skipping: no row admits this combination here");
        return;
    }
    trainer
        .declare_trainable_set(&set)
        .expect("the selected projections");
    match trainer.prepare_optimizer() {
        // SGD's step is `alpha * |gradient|`, which no preflight knows, so it
        // is not graded against the grid. Nor is anything on the master path:
        // the sum is formed in F32 and the store is written by one cast, so
        // the grid stopped being the floor on the rate - which is the whole
        // point of keeping the copy.
        Ok(()) => assert!(
            optimizer == OptimizerKind::Sgd || master,
            "{optimizer} steps about alpha per element and an in-place {} store cannot \
             carry {RATE_UNDER_EVERY_GRID}",
            storage.dtype
        ),
        Err(error) => {
            assert!(
                !master,
                "a master copy accumulates in F32, so no rate is below its grid: {error}"
            );
            assert_eq!(
                optimizer,
                OptimizerKind::AdamW,
                "{optimizer}'s step is not sized by alpha alone: {error}"
            );
            let message = error.to_string();
            // The store, the unit, and the knob.
            let named = storage.dtype.name().to_ascii_lowercase();
            assert!(message.contains(&named), "{message}");
            assert!(message.contains("ulp"), "{message}");
            assert!(message.contains("training.lr"), "{message}");
            // The run's own step, in the same unit, is on the report, and
            // beside it whether that unit bounds anything.
            let measured = report_line(&mut trainer, "base_step_ulps")
                .parse::<f32>()
                .expect("the report carries this run's step in ulps");
            assert!(measured < MIN_BASE_STEP_ULPS, "{measured} ulp");
            assert_eq!(report_line(&mut trainer, "base_master_copy"), "off");
        }
    }

    // The same rate on the F32 control: the refusal is about the storage, not
    // the rate alone.
    let control_set = resolved_set(&control, device);
    let mut control_trainer =
        Trainer::new(&control, tiny(optimizer, device, false)).expect("load the control");
    control_trainer
        .declare_trainable_set(&control_set)
        .expect("the selected projections");
    control_trainer
        .prepare_optimizer()
        .expect("an F32 store carries any rate this trainer accepts");
    assert_eq!(report_line(&mut control_trainer, "base_step_ulps"), "n/a");
}

/// A half-precision base tensor is marked, carries an F32 gradient, and moves.
#[test]
fn a_half_precision_base_tensor_is_marked_and_the_update_moves_it() {
    per_case(marked_and_moved);
}

fn marked_and_moved(storage: &Storage, optimizer: OptimizerKind, device: Device, master: bool) {
    let Some((model, _)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();

    let set = resolved_set(&model, device);
    let mut trainer =
        Trainer::new(&model, config(optimizer, device, master)).expect("load trainer");
    let Some(_row) = row_for(&mut trainer, &storage.dtype, optimizer, master) else {
        eprintln!(
            "skipping: no BASE_DTYPE_TABLE row for {}/{optimizer} on {}",
            storage.dtype,
            backend_registry(&mut trainer)
        );
        return;
    };
    // The declared table and the live device agree - on the in-place path,
    // which is the one this probe answers for.
    assert!(
        master || device_probe_admits(&mut trainer, &storage.dtype, optimizer),
        "the row claims {} under {optimizer} and the device's own probe declines it",
        storage.dtype
    );

    trainer
        .declare_trainable_set(&set)
        .expect("the selected projections");
    trainer
        .prepare_optimizer()
        .expect("a half-precision base set is marked");

    let marked = trainer.marked_trainable_set().expect("the marked set");
    assert_eq!(
        marked.entries.len(),
        set.entries.len(),
        "the declared set and the marked set are the same set"
    );
    let stored_entries = marked
        .entries
        .iter()
        .filter(|entry| entry.dtype == storage.dtype)
        .count();
    assert_eq!(
        stored_entries,
        marked.entries.len(),
        "the selection was supposed to be matrices only"
    );

    let sizes: Vec<u64> = marked.entries.iter().map(|entry| entry.n_bytes).collect();
    let before: Vec<Vec<f32>> = (0..sizes.len())
        .map(|i| parameter_values(&mut trainer, i, &storage.dtype, sizes[i]))
        .collect();
    assert_eq!(train_one_row(&mut trainer), 1);
    let after: Vec<Vec<f32>> = (0..sizes.len())
        .map(|i| parameter_values(&mut trainer, i, &storage.dtype, sizes[i]))
        .collect();

    let mut moved = 0_usize;
    for (index, entry) in marked.entries.iter().enumerate() {
        let gradient = parameter_gradient(&mut trainer, index);
        assert_eq!(gradient.len(), before[index].len(), "{}", entry.name);
        assert!(
            gradient.iter().all(|value| value.is_finite()),
            "{} has a non-finite gradient",
            entry.name
        );
        assert!(
            gradient.iter().any(|value| *value != 0.0),
            "{} was marked and got no gradient",
            entry.name
        );
        assert!(
            after[index].iter().all(|value| value.is_finite()),
            "{} left the representable range",
            entry.name
        );
        moved += before[index]
            .iter()
            .zip(&after[index])
            .filter(|(a, b)| a != b)
            .count();
    }
    assert!(moved > 0, "no stored element changed in the step");
}

/// Muon's update step is F32-only, so a set assigned to it is refused by
/// name before a graph is built. The assignment is named per parameter,
/// which overrides Muon's AdamW fallback; the refusal says the step is
/// F32-only rather than naming an empty list of backends.
#[test]
fn an_f32_only_optimizer_refuses_a_half_precision_base_set() {
    for storage in storages() {
        for device in devices() {
            eprintln!("--- {} under muon on device {device:?} ---", storage.dtype);
            refused_by_muon(&storage, device);
        }
    }
}

fn refused_by_muon(storage: &Storage, device: Device) {
    let Some((model, _)) = storage.pair() else {
        return;
    };
    let _guard = common::serialize_models();

    assert!(
        !OptimizerKind::Muon.supports_dtype(&storage.dtype),
        "muon grew a half-precision store; this case needs another optimizer"
    );
    let set = resolved_set(&model, device);
    let mut trainer =
        Trainer::new(&model, config(OptimizerKind::Muon, device, false)).expect("load trainer");
    trainer
        .declare_trainable_set(&set)
        .expect("the same selection resolves whatever the optimizer");
    let assignment: Vec<(String, OptimizerKind)> = set
        .base_entries()
        .map(|entry| (entry.name.clone(), OptimizerKind::Muon))
        .collect();
    assert!(!assignment.is_empty());
    trainer
        .set_optimizer_assignment(&assignment)
        .expect("muon is named for every selected parameter");
    let error = trainer
        .prepare_optimizer()
        .expect_err("muon cannot write a half-precision parameter");
    let message = error.to_string();
    assert!(message.contains("muon"), "{message}");
    // `ggml_type_name`'s spelling, which is what the runtime quotes.
    assert!(
        message.contains(&storage.dtype.name().to_ascii_lowercase()),
        "{message}"
    );
    assert!(message.contains("F32 only"), "{message}");
    // The refusal is the dtype one, not the marked-set check's "declared but not
    // marked".
    assert!(
        !message.contains("marked"),
        "the refusal arrived after the marking: {message}"
    );
    // It names the backend, because the answer is per backend.
    let registry = backend_registry(&mut trainer);
    assert!(message.contains(&registry), "{message}");
}

