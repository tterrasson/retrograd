use super::muon::MUON_MAX_NS_STEPS;
use super::*;
use crate::trainable::TensorDtype;

fn entry(name: &str, role: TensorRole, ne: [i64; 4]) -> TrainableEntry {
    let n_elements = ne.iter().product::<i64>() as u64;
    TrainableEntry {
        name: name.to_string(),
        role,
        ne,
        dtype: TensorDtype::F32,
        n_elements,
        n_bytes: n_elements * 4,
        storage_id: 0,
    }
}

fn set(entries: Vec<TrainableEntry>) -> TrainableSet {
    TrainableSet {
        entries,
        ..Default::default()
    }
}

#[test]
fn the_default_optimizer_is_adamw() {
    assert_eq!(OptimizerKind::default(), OptimizerKind::AdamW);
}

#[test]
fn the_wire_value_round_trips_for_what_the_runtime_can_build() {
    for kind in ALL {
        let variant = kind
            .gefen_layout()
            .map(|layout| layout.variant.as_ffi())
            .unwrap_or(0);
        assert_eq!(
            OptimizerKind::from_ffi(kind.as_ffi(), variant).unwrap(),
            kind
        );
    }
    // The name alone does not say which slot table was allocated, so the
    // variant travels beside it rather than being guessed.
    assert_eq!(
        OptimizerKind::from_ffi(3, 1).unwrap(),
        OptimizerKind::Gefen(GefenLayout {
            variant: GefenVariant::QuantizedM,
            ..GefenLayout::default()
        })
    );
    assert!(OptimizerKind::from_ffi(3, 9).is_err());
    assert!(OptimizerKind::from_ffi(7, 0).is_err());
}

/// The planner has no resolved entry to hand `state_bytes`, so it goes
/// through this - and the two must agree, or a budget and a report
/// describing the same run disagree by the whole optimizer.
#[test]
fn the_adapter_formula_agrees_with_the_resolved_set_it_cannot_build() {
    let factors = set(vec![entry(
        "blk.0.attn_q.weight.lora_a",
        TensorRole::LoraA,
        [1024, 16, 1, 1],
    )]);
    let n = 1024 * 16;
    for kind in [
        OptimizerKind::AdamW,
        OptimizerKind::Sgd,
        OptimizerKind::Muon,
    ] {
        assert_eq!(
            kind.adapter_state_bytes(n),
            kind.state_bytes(&factors),
            "{kind}"
        );
    }
    // And the figure itself: SGD keeps none, which is what the planner was
    // spelling as AdamW's 8N.
    assert_eq!(OptimizerKind::Sgd.adapter_state_bytes(n), 0);
    assert_eq!(OptimizerKind::AdamW.adapter_state_bytes(n), n * 8);
}

#[test]
fn sgd_keeps_no_slot_and_adamw_keeps_two() {
    assert!(OptimizerKind::Sgd.slot_names().is_empty());
    assert_eq!(OptimizerKind::AdamW.slot_names(), ["m", "v"]);
}

/// AdamW's two slots per parameter, declared from the resolved set in the
/// order the state API enumerates them.
#[test]
fn the_declared_table_is_two_f32_slots_per_parameter_under_adamw() {
    let two = set(vec![
        entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
        entry("blk.0.attn_norm.weight", TensorRole::Base, [64, 1, 1, 1]),
    ]);
    let plan = OptimizerKind::AdamW.plan(&two);
    let rows: Vec<(&str, &str, u64)> = plan
        .slot_rows()
        .iter()
        .map(|(owner, slot)| (*owner, slot.slot, slot.n_bytes))
        .collect();
    assert_eq!(
        rows,
        [
            ("blk.0.attn_q.weight", "m", 64 * 64 * 4),
            ("blk.0.attn_q.weight", "v", 64 * 64 * 4),
            ("blk.0.attn_norm.weight", "m", 64 * 4),
            ("blk.0.attn_norm.weight", "v", 64 * 4),
        ]
    );
    assert!(plan.shared.is_empty());
    assert_eq!(plan.state_bytes(), OptimizerKind::AdamW.state_bytes(&two));
    assert!(plan.unwritable().is_empty());
}

/// Every parameter owned, no slot kept.
#[test]
fn an_sgd_plan_owns_every_parameter_and_declares_no_slot() {
    let two = set(vec![
        entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
        entry("blk.0.attn_norm.weight", TensorRole::Base, [64, 1, 1, 1]),
    ]);
    let plan = OptimizerKind::Sgd.plan(&two);
    assert_eq!(plan.parameters.len(), 2);
    assert!(plan.slot_rows().is_empty());
    assert_eq!(plan.state_bytes(), 0);
    assert!(
        plan.parameters
            .iter()
            .all(|parameter| parameter.optimizer == Some(OptimizerKind::Sgd))
    );
}

/// Declared and live tables are compared by identity, never by index.
#[test]
fn a_live_table_that_is_not_the_declared_one_is_refused_by_the_row_that_differs() {
    let one = set(vec![entry(
        "blk.0.attn_q.weight",
        TensorRole::Base,
        [8, 8, 1, 1],
    )]);
    let plan = OptimizerKind::AdamW.plan(&one);
    let live = |rows: &[(&str, &str, u64)]| -> Vec<(String, String, u64)> {
        rows.iter()
            .map(|(owner, slot, bytes)| (owner.to_string(), slot.to_string(), *bytes))
            .collect()
    };
    plan.check_live(&live(&[
        ("blk.0.attn_q.weight", "m", 256),
        ("blk.0.attn_q.weight", "v", 256),
    ]))
    .unwrap();
    // A declared slot the runtime did not allocate.
    let error = plan
        .check_live(&live(&[("blk.0.attn_q.weight", "m", 256)]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("did not allocate"), "{error}");
    // A slot the runtime allocated that this optimizer does not declare.
    let error = plan
        .check_live(&live(&[
            ("blk.0.attn_q.weight", "m", 256),
            ("blk.0.attn_q.weight", "v", 256),
            ("blk.0.attn_q.weight", "momentum", 256),
        ]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not declare"), "{error}");
    // The two orders need not coincide.
    plan.check_live(&live(&[
        ("blk.0.attn_q.weight", "v", 256),
        ("blk.0.attn_q.weight", "m", 256),
    ]))
    .unwrap();
    // The right rows, the wrong width.
    let error = plan
        .check_live(&live(&[
            ("blk.0.attn_q.weight", "m", 256),
            ("blk.0.attn_q.weight", "v", 128),
        ]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("128"), "{error}");
}

/// The shared scope at a length above zero. Only Gefen declares a shared
/// row, so its plan is the fixture.
#[test]
fn a_shared_table_is_compared_by_identity_like_the_parameter_one() {
    let two = set(vec![
        entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
        entry("blk.1.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
    ]);
    let plan = quantized_m().plan(&two);
    // One codebook per owner, not per parameter.
    assert_eq!(plan.shared_rows().len(), 1);
    let live = |rows: &[(&str, &str, u64)]| -> Vec<(String, String, u64)> {
        rows.iter()
            .map(|(owner, slot, bytes)| (owner.to_string(), slot.to_string(), *bytes))
            .collect()
    };
    let codebook_bytes = GEFEN_CODEBOOK_LEVELS * 4;
    plan.check_live_shared(&live(&[("gefen", "codebook", codebook_bytes)]))
        .unwrap();
    let error = plan.check_live_shared(&[]).unwrap_err().to_string();
    assert!(error.contains("did not allocate"), "{error}");
    let error = plan
        .check_live_shared(&live(&[
            ("gefen", "codebook", codebook_bytes),
            ("gefen", "histogram", 64),
        ]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not declare"), "{error}");
    let error = plan
        .check_live_shared(&live(&[("gefen", "codebook", 4)]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("allocated as 4"), "{error}");
    // The owner is part of the key: another optimizer's row is a miss and
    // a surprise, never a match.
    let error = plan
        .check_live_shared(&live(&[("adamw", "codebook", codebook_bytes)]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("did not allocate"), "{error}");
}

/// A mixed run's shared scope: the table can have two owners, so the
/// comparison matches by name, not by position.
#[test]
fn a_shared_row_belongs_to_its_owner_and_not_to_the_chosen_optimizer() {
    // Below `min_numel`, so AdamW takes this one; AdamW declares no shared
    // row, leaving one owner with one.
    let mixed = set(vec![
        entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
        entry("blk.0.attn_norm.weight", TensorRole::Base, [64, 1, 1, 1]),
    ]);
    let plan = quantized_m().plan(&mixed);
    let owners: Vec<&str> = plan
        .parameters
        .iter()
        .filter_map(|parameter| parameter.optimizer.map(OptimizerKind::as_str))
        .collect();
    assert_eq!(owners, ["gefen", "adamw"]);
    let shared: Vec<(&str, &str)> = plan
        .shared_rows()
        .iter()
        .map(|(owner, slot)| (*owner, slot.slot))
        .collect();
    assert_eq!(shared, [("gefen", "codebook")]);
    // The shared bytes are in the total once, not once per parameter.
    let per_parameter: u64 = plan
        .parameters
        .iter()
        .flat_map(|parameter| parameter.slots.iter())
        .map(|slot| slot.n_bytes)
        .sum();
    assert_eq!(
        plan.state_bytes(),
        per_parameter + GEFEN_CODEBOOK_LEVELS * 4
    );
}

/// Under Muon an F16 factor falls back to an optimizer that writes F16;
/// a dtype nothing writes is refused by name rather than substituted.
#[test]
fn the_dtype_predicate_refuses_under_a_chosen_optimizer_and_falls_back_under_a_mixed_one() {
    let mut factor = entry(
        "blk.0.attn_q.weight.lora_a",
        TensorRole::LoraA,
        [1024, 16, 1, 1],
    );
    factor.dtype = TensorDtype::F16;

    assert_eq!(
        OptimizerKind::AdamW.assign(&factor),
        Some(OptimizerKind::AdamW)
    );
    // SGD writes F16, so it assigns and needs no fallback.
    assert_eq!(OptimizerKind::Sgd.assign(&factor), Some(OptimizerKind::Sgd));
    assert_eq!(OptimizerKind::Sgd.fallback(), None);
    // Muon falls back; AdamW writes F16.
    assert_eq!(
        OptimizerKind::Muon.assign(&factor),
        Some(OptimizerKind::AdamW)
    );

    // A dtype nothing writes is recorded by name, not substituted.
    let mut quantized = entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]);
    quantized.dtype = TensorDtype::Other("Q4_K".to_string());
    assert_eq!(OptimizerKind::AdamW.assign(&quantized), None);
    let plan = OptimizerKind::AdamW.plan(&set(vec![quantized]));
    assert_eq!(plan.unwritable(), ["blk.0.attn_q.weight"]);
}

/// Gefen's rows are declared per block, its codebook once per owner.
#[test]
fn gefens_rows_are_declared_per_block_and_its_codebook_once_per_owner() {
    // 4096 elements at the default block size: four blocks.
    let one = set(vec![entry(
        "blk.0.attn_q.weight",
        TensorRole::Base,
        [64, 64, 1, 1],
    )]);
    let plan = quantized_m().plan(&one);
    let rows: Vec<(&str, u64)> = plan
        .slot_rows()
        .iter()
        .map(|(_, slot)| (slot.slot, slot.n_bytes))
        .collect();
    let blocks = 4096u64.div_ceil(GEFEN_DEFAULT_BLOCK_SIZE);
    assert_eq!(
        rows,
        [
            ("indices", 4096),
            ("scales", blocks * 4),
            ("second_moments", blocks * 4),
        ]
    );
    assert_eq!(plan.shared.len(), 1);
    assert_eq!(plan.shared[0].slot, "codebook");
    assert_eq!(plan.shared[0].n_bytes, GEFEN_CODEBOOK_LEVELS * 4);
    // A partial trailing block is a block: 4097 elements is five, not four.
    let odd = set(vec![entry(
        "blk.0.ssm_a",
        TensorRole::Base,
        [4097, 1, 1, 1],
    )]);
    let plan = quantized_m().plan(&odd);
    assert_eq!(plan.slot_rows()[1].1.n_elements, 5);
}

#[test]
fn state_bytes_follow_the_published_table() {
    let one = set(vec![entry(
        "blk.0.attn_q.weight",
        TensorRole::Base,
        [64, 64, 1, 1],
    )]);
    let n = 64 * 64;
    assert_eq!(OptimizerKind::AdamW.state_bytes(&one), n * 8);
    assert_eq!(OptimizerKind::Sgd.state_bytes(&one), 0);
    assert_eq!(OptimizerKind::Muon.state_bytes(&one), n * 4);
}

#[test]
fn muon_excludes_by_role_and_falls_back_to_adamw_rather_than_skipping() {
    let mixed = set(vec![
        entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
        entry("blk.0.attn_norm.weight", TensorRole::Base, [64, 1, 1, 1]),
        entry("blk.0.attn_q.bias", TensorRole::Base, [64, 1, 1, 1]),
        entry("output.weight", TensorRole::Base, [64, 32, 1, 1]),
        entry(
            "blk.0.attn_q.weight.lora_a",
            TensorRole::LoraA,
            [64, 8, 1, 1],
        ),
    ]);
    // 4 bytes per element only on the hidden matrix; 8 everywhere else.
    let expected = 64 * 64 * 4 + 64 * 8 + 64 * 8 + 64 * 32 * 8 + 64 * 8 * 8;
    assert_eq!(OptimizerKind::Muon.state_bytes(&mixed), expected);
    // Worth saying out loud: on a LoRA-only set Muon costs exactly AdamW.
    let lora_only = set(vec![entry(
        "blk.0.attn_q.weight.lora_a",
        TensorRole::LoraA,
        [1024, 16, 1, 1],
    )]);
    assert_eq!(
        OptimizerKind::Muon.state_bytes(&lora_only),
        OptimizerKind::AdamW.state_bytes(&lora_only)
    );
}

#[test]
fn a_rank_16_lora_factor_is_above_the_gefen_fallback_threshold() {
    // The plan's own correction: 16 x 1024 is 16384, not "below 4096".
    let factor = entry("a.lora_a", TensorRole::LoraA, [1024, 16, 1, 1]);
    assert!(shared_v().is_eligible(&factor));
}

/// Gefen under each of its two variants, spelled once.
fn shared_v() -> OptimizerKind {
    OptimizerKind::Gefen(GefenLayout::default())
}

fn quantized_m() -> OptimizerKind {
    OptimizerKind::Gefen(GefenLayout {
        variant: GefenVariant::QuantizedM,
        ..GefenLayout::default()
    })
}

const ALL: [OptimizerKind; 5] = [
    OptimizerKind::AdamW,
    OptimizerKind::Sgd,
    OptimizerKind::Muon,
    OptimizerKind::Gefen(GefenLayout {
        variant: GefenVariant::SharedV,
        block_size: GEFEN_DEFAULT_BLOCK_SIZE,
        min_numel: GEFEN_DEFAULT_MIN_NUMEL,
    }),
    OptimizerKind::Gefen(GefenLayout {
        variant: GefenVariant::QuantizedM,
        block_size: GEFEN_DEFAULT_BLOCK_SIZE,
        min_numel: GEFEN_DEFAULT_MIN_NUMEL,
    }),
];

/// Every layout declares the three scalars a run configures, so the
/// schedule and the gradient-norm ceiling stay per-run rather than
/// per-owner in a mixed run.
#[test]
fn every_layout_declares_the_three_scalars_a_run_configures() {
    for kind in ALL {
        let vector = kind.declared_hyperparameters();
        for name in ["learning_rate", "weight_decay", "max_grad_norm"] {
            assert!(
                matches!(vector.get(name), Some(HyperparameterValue::Scalar(_))),
                "{kind} declares no scalar '{name}'"
            );
        }
    }
}

#[test]
fn gefens_two_variants_are_two_layouts_under_one_name() {
    for kind in ALL {
        // One layout each except Gefen's two, which is the whole point of
        // the variant: the same name over two slot tables.
        let expected = match kind.gefen_layout().map(|layout| layout.variant) {
            Some(GefenVariant::QuantizedM) => 2,
            _ => 1,
        };
        assert_eq!(kind.descriptor().layout_version, expected, "{kind}");
    }
    assert_eq!(shared_v().descriptor().id, quantized_m().descriptor().id);
    // And the two Gefen descriptors differ in more than their version.
    assert_ne!(
        shared_v().descriptor().slots,
        quantized_m().descriptor().slots
    );
    assert!(shared_v().descriptor().shared_slots.is_empty());
}

#[test]
fn a_value_outside_its_bound_is_refused_by_name() {
    let mut adamw = OptimizerKind::AdamW.declared_hyperparameters();
    let refused = adamw.set_scalar("beta1", 1.5).expect_err("out of range");
    assert!(refused.to_string().contains("beta1"), "{refused}");
    assert!(adamw.set_scalar("eps", 0.0).is_err());
    assert!(adamw.set_scalar("learning_rate", f32::NAN).is_err());
    assert!(adamw.set_scalar("weight_decay", 0.0).is_ok());

    let mut gefen = quantized_m().declared_hyperparameters();
    assert!(
        gefen
            .set("block_size", HyperparameterValue::Structural(1000))
            .is_err(),
        "a block size that is not a power of two was accepted"
    );
    assert!(
        gefen
            .set("block_size", HyperparameterValue::Structural(512))
            .is_ok()
    );
    let mut muon = OptimizerKind::Muon.declared_hyperparameters();
    assert!(
        muon.set("ns_steps", HyperparameterValue::Structural(0))
            .is_err()
    );
    assert!(
        muon.set(
            "ns_steps",
            HyperparameterValue::Structural(MUON_MAX_NS_STEPS)
        )
        .is_ok()
    );
    let refused = muon
        .set(
            "ns_steps",
            HyperparameterValue::Structural(MUON_MAX_NS_STEPS + 1),
        )
        .expect_err("above the ceiling");
    assert!(
        refused.to_string().contains("between 1 and 32"),
        "{refused}"
    );
}

/// An EMA coefficient of exactly one is refused: its bias correction is
/// `1/(1 - 1^t)`, and Muon's momentum would never leave zero. The kernels
/// assert `wd <= 1`, so a weight decay above one is refused before them.
#[test]
fn an_ema_coefficient_of_one_and_a_decay_above_one_are_refused() {
    for kind in [OptimizerKind::AdamW, shared_v(), quantized_m()] {
        let mut vector = kind.declared_hyperparameters();
        for beta in ["beta1", "beta2"] {
            let refused = vector.set_scalar(beta, 1.0).expect_err("beta of one");
            assert!(refused.to_string().contains("below one"), "{refused}");
            assert!(vector.set_scalar(beta, 0.0).is_ok());
            assert!(vector.set_scalar(beta, 0.999_999).is_ok());
        }
    }
    let mut muon = OptimizerKind::Muon.declared_hyperparameters();
    assert!(muon.set_scalar("momentum", 1.0).is_err());
    assert!(muon.set_scalar("momentum", 0.0).is_ok());
    for kind in [
        OptimizerKind::AdamW,
        OptimizerKind::Sgd,
        OptimizerKind::Muon,
        shared_v(),
    ] {
        let mut vector = kind.declared_hyperparameters();
        assert!(vector.set_scalar("weight_decay", 1.0).is_ok());
        assert!(vector.set_scalar("weight_decay", 1.5).is_err(), "{kind}");
    }
}

#[test]
fn a_knob_the_layout_does_not_declare_is_refused() {
    let mut sgd = OptimizerKind::Sgd.declared_hyperparameters();
    let refused = sgd.set_scalar("beta1", 0.9).expect_err("sgd has no beta1");
    assert!(refused.to_string().contains("beta1"), "{refused}");
    // A value of the wrong shape is refused too.
    let mut gefen = quantized_m().declared_hyperparameters();
    let refused = gefen
        .set("block_size", HyperparameterValue::Scalar(1024.0))
        .expect_err("a structural knob is not a float");
    assert!(refused.to_string().contains("block_size"), "{refused}");
}

/// The rendering is stable and in declaration order.
#[test]
fn the_vector_renders_in_declaration_order() {
    let mut adamw = OptimizerKind::AdamW.declared_hyperparameters();
    adamw.set_scalar("learning_rate", 2.0e-4).unwrap();
    adamw.set_scalar("weight_decay", 0.01).unwrap();
    assert_eq!(
        adamw.lines(),
        vec![
            "learning_rate=0.0002",
            "beta1=0.9",
            "beta2=0.999",
            "eps=1e-8",
            "weight_decay=0.01",
            "max_grad_norm=1.0",
        ]
    );
    // Setting twice replaces rather than appends.
    adamw.set_scalar("weight_decay", 0.02).unwrap();
    assert_eq!(adamw.lines().len(), 6);
    assert_eq!(
        adamw.get("weight_decay"),
        Some(HyperparameterValue::Scalar(0.02))
    );
}

/// In a mixed run each parameter carries the layout of its own optimizer.
#[test]
fn a_planned_parameter_carries_the_layout_of_its_owner() {
    let mixed = set(vec![
        entry("blk.0.attn_q.weight", TensorRole::Base, [64, 64, 1, 1]),
        entry("blk.0.attn_norm.weight", TensorRole::Base, [64, 1, 1, 1]),
    ]);
    let plan = OptimizerKind::Muon.plan(&mixed);
    assert_eq!(plan.parameters[0].optimizer, Some(OptimizerKind::Muon));
    assert_eq!(plan.parameters[1].optimizer, Some(OptimizerKind::AdamW));
    for parameter in &plan.parameters {
        assert_eq!(
            parameter.layout_version(),
            parameter.optimizer.map(OptimizerKind::layout_version)
        );
    }
    // A parameter nothing can write has no layout.
    let unwritable = TrainableEntry {
        dtype: TensorDtype::Other("Q4_K".to_string()),
        ..entry("blk.0.ffn_up.weight", TensorRole::Base, [64, 64, 1, 1])
    };
    let plan = OptimizerKind::Sgd.plan(&set(vec![unwritable]));
    assert_eq!(plan.parameters[0].layout_version(), None);
}

#[test]
fn names_round_trip_through_their_document_spelling() {
    for kind in [
        OptimizerKind::AdamW,
        OptimizerKind::Sgd,
        OptimizerKind::Muon,
        shared_v(),
    ] {
        assert_eq!(OptimizerKind::parse(kind.as_str()).unwrap(), kind);
    }
    // "gefen" alone is the variant available first; the other is a key.
    assert_eq!(OptimizerKind::parse("gefen").unwrap(), shared_v());
    for variant in [GefenVariant::SharedV, GefenVariant::QuantizedM] {
        assert_eq!(GefenVariant::parse(variant.as_str()).unwrap(), variant);
    }
    assert!(GefenVariant::parse("learned").is_err());
    assert!(OptimizerKind::parse("lion").is_err());
}
