//! Unit tests for the resolved trainable set.

use super::*;

fn tensor(name: &str, ne: [i64; 4], dtype: TensorDtype, offset: u64) -> TensorDesc {
    let n_elements = ne.iter().product::<i64>() as u64;
    let element_bytes = match dtype {
        TensorDtype::F32 => 4,
        TensorDtype::F16 | TensorDtype::BF16 => 2,
        TensorDtype::Other(_) => 1,
    };
    TensorDesc {
        name: name.to_string(),
        ne,
        dtype,
        n_elements,
        n_bytes: n_elements * element_bytes,
        storage_id: offset,
    }
}

/// Two blocks of a plausible transformer, with a norm, a bias and an
/// untied head. Offsets are distinct, as a real GGUF's are.
fn inventory() -> TensorInventory {
    let mut tensors = vec![
        tensor("token_embd.weight", [8, 32, 1, 1], TensorDtype::F16, 100),
        tensor("rope_freqs.weight", [4, 1, 1, 1], TensorDtype::F32, 200),
    ];
    let mut offset = 300;
    for layer in 0..2 {
        for stem in ["attn_q", "attn_v", "ffn_up", "ffn_down"] {
            tensors.push(tensor(
                &format!("blk.{layer}.{stem}.weight"),
                [8, 8, 1, 1],
                TensorDtype::F32,
                offset,
            ));
            offset += 100;
        }
        tensors.push(tensor(
            &format!("blk.{layer}.attn_norm.weight"),
            [8, 1, 1, 1],
            TensorDtype::F32,
            offset,
        ));
        offset += 100;
        tensors.push(tensor(
            &format!("blk.{layer}.attn_q.bias"),
            [8, 1, 1, 1],
            TensorDtype::F32,
            offset,
        ));
        offset += 100;
    }
    tensors.push(tensor(
        OUTPUT_NORM,
        [8, 1, 1, 1],
        TensorDtype::F32,
        offset + 100,
    ));
    // A real hybrid carries this one (lfm2 does); it is a norm and it is in
    // no block, which is exactly the case the rule above exists for.
    tensors.push(tensor(
        "token_embd_norm.weight",
        [8, 1, 1, 1],
        TensorDtype::F32,
        offset + 150,
    ));
    tensors.push(tensor(
        OUTPUT_HEAD,
        [8, 32, 1, 1],
        TensorDtype::F32,
        offset + 200,
    ));
    tensors.push(tensor(
        OUTPUT_HEAD_BIAS,
        [32, 1, 1, 1],
        TensorDtype::F32,
        offset + 250,
    ));
    TensorInventory::new("llama", false, tensors)
}

fn names(set: &TrainableSet) -> Vec<&str> {
    set.entries.iter().map(|e| e.name.as_str()).collect()
}

#[test]
fn the_layer_count_comes_from_the_blocks_actually_present() {
    assert_eq!(inventory().n_layer, 2);
}

#[test]
fn lora_resolves_to_no_base_tensor() {
    let set = resolve_base(
        &inventory(),
        TrainablePolicy::Lora,
        &TrainableSelector::default(),
    )
    .expect("lora resolves");
    assert!(set.is_empty());
    assert!(set.exclusions.is_empty());
}

#[test]
fn full_takes_every_supported_tensor_and_names_what_it_left_out() {
    let set = resolve_base(
        &inventory(),
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .expect("full resolves");
    // The two always-frozen tensors are excluded, and visibly so.
    assert_eq!(
        set.exclusions
            .iter()
            .map(|e| e.name.as_str())
            .collect::<Vec<_>>(),
        ["token_embd.weight", "rope_freqs.weight"]
    );
    assert!(!names(&set).contains(&"token_embd.weight"));
    assert!(!names(&set).contains(&"rope_freqs.weight"));
    assert!(names(&set).contains(&OUTPUT_HEAD));
    // Layer-major: blk.0 before blk.1, model-wide tensors last.
    assert_eq!(names(&set)[0], "blk.0.attn_norm.weight");
    assert_eq!(names(&set).last(), Some(&"token_embd_norm.weight"));
}

#[test]
fn full_refuses_a_quantized_model_rather_than_silently_training_its_norms() {
    let mut inventory = inventory();
    for tensor in &mut inventory.tensors {
        if tensor.name.ends_with("attn_q.weight") {
            tensor.dtype = TensorDtype::Other("Q4_K".into());
        }
    }
    let error = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .expect_err("a quantized weight is not trainable");
    assert!(error.is_user_error());
    let message = error.to_string();
    assert!(message.contains("Q4_K"), "{message}");
    assert!(message.contains("blk.0.attn_q.weight"), "{message}");
}

#[test]
fn partial_validates_the_selected_tensors_not_the_dominant_dtype() {
    // A Q4 model whose norms are still F32: norms-only must resolve.
    let mut inventory = inventory();
    for tensor in &mut inventory.tensors {
        if tensor.name.ends_with(".weight") && !tensor.is_norm() {
            tensor.dtype = TensorDtype::Other("Q4_K".into());
        }
    }
    let selector = TrainableSelector {
        norms: true,
        ..Default::default()
    };
    let set = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect("F32 norms of a quantized model are trainable");
    assert_eq!(
        names(&set),
        [
            "blk.0.attn_norm.weight",
            "blk.1.attn_norm.weight",
            OUTPUT_NORM,
            "token_embd_norm.weight",
        ]
    );
}

#[test]
fn the_layer_range_is_inclusive_and_bounds_checked() {
    let selector = TrainableSelector {
        layers: LayerRange::Inclusive { first: 1, last: 1 },
        modules: vec!["attn".into()],
        ..Default::default()
    };
    let set = resolve_base(&inventory(), TrainablePolicy::Partial, &selector)
        .expect("one layer resolves");
    assert_eq!(names(&set), ["blk.1.attn_q.weight", "blk.1.attn_v.weight"]);

    let out_of_range = TrainableSelector {
        layers: LayerRange::Inclusive { first: 0, last: 7 },
        modules: vec!["attn".into()],
        ..Default::default()
    };
    let error = resolve_base(&inventory(), TrainablePolicy::Partial, &out_of_range)
        .expect_err("layer 7 does not exist");
    assert!(error.to_string().contains("the last index is 1"));
}

#[test]
fn last_k_clamps_instead_of_underflowing() {
    assert_eq!(LayerRange::Last(9).resolve(2).unwrap(), vec![0, 1]);
    assert_eq!(LayerRange::Last(1).resolve(2).unwrap(), vec![1]);
}

#[test]
fn the_global_norm_follows_norms_and_ignores_the_block_range() {
    let selector = TrainableSelector {
        layers: LayerRange::Last(1),
        norms: true,
        ..Default::default()
    };
    let set = resolve_base(&inventory(), TrainablePolicy::Partial, &selector).unwrap();
    assert_eq!(
        names(&set),
        [
            "blk.1.attn_norm.weight",
            OUTPUT_NORM,
            "token_embd_norm.weight"
        ]
    );
}

#[test]
fn biases_are_their_own_family_and_resolve_real_tensor_names() {
    let selector = TrainableSelector {
        biases: true,
        ..Default::default()
    };
    let set = resolve_base(&inventory(), TrainablePolicy::Partial, &selector).unwrap();
    assert_eq!(names(&set), ["blk.0.attn_q.bias", "blk.1.attn_q.bias"]);
}

#[test]
fn a_module_stem_that_matches_nothing_is_a_typo_rather_than_a_smaller_set() {
    let selector = TrainableSelector {
        modules: vec!["attn".into(), "attn_nope".into()],
        ..Default::default()
    };
    let error = resolve_base(&inventory(), TrainablePolicy::Partial, &selector)
        .expect_err("an unmatched stem is refused");
    assert!(error.to_string().contains("attn_nope"), "{error}");
}

#[test]
fn an_empty_partial_selection_is_refused() {
    let error = resolve_base(
        &inventory(),
        TrainablePolicy::Partial,
        &TrainableSelector::default(),
    )
    .expect_err("partial needs an explicit selection");
    assert!(error.to_string().contains("explicit selection"), "{error}");
}

#[test]
fn a_tied_head_stays_frozen_and_asking_for_it_is_an_error() {
    let mut inventory = inventory();
    inventory.tied_embeddings = true;
    let full = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .unwrap();
    assert!(!names(&full).contains(&OUTPUT_HEAD));
    assert!(
        full.exclusions
            .iter()
            .any(|e| e.reason == ExclusionReason::TiedOutputHead)
    );

    let selector = TrainableSelector {
        output_head: true,
        ..Default::default()
    };
    let error = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect_err("an explicit tied head is an error");
    assert!(error.to_string().contains("alias"), "{error}");
}

/// Selecting the head selects its bias, and marks the set as training the
/// loss head (dense loss path).
#[test]
fn the_output_head_selects_its_bias_too_and_marks_the_set_as_training_the_loss_head() {
    let selector = TrainableSelector {
        output_head: true,
        ..Default::default()
    };
    let set = resolve_base(&inventory(), TrainablePolicy::Partial, &selector).unwrap();
    assert_eq!(names(&set), [OUTPUT_HEAD_BIAS, OUTPUT_HEAD]);
    assert!(set.trains_loss_head());

    // A norms-only set leaves the fused path available.
    let norms = resolve_base(
        &inventory(),
        TrainablePolicy::Partial,
        &TrainableSelector {
            norms: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!norms.trains_loss_head());
}

/// A per-block rotary table is frozen like the model-wide one.
#[test]
fn a_rotary_table_inside_a_block_is_frozen_like_the_model_wide_one() {
    let mut inventory = inventory();
    inventory.tensors.push(tensor(
        "blk.0.rope_freqs.weight",
        [4, 1, 1, 1],
        TensorDtype::F32,
        9_000,
    ));
    let inventory = TensorInventory::new("llama", false, inventory.tensors);
    let full = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .unwrap();
    assert!(!names(&full).contains(&"blk.0.rope_freqs.weight"));
    assert_eq!(
        full.exclusions
            .iter()
            .filter(|e| e.reason == ExclusionReason::RotaryConstant)
            .count(),
        2
    );

    // Naming it explicitly is an error.
    let selector = TrainableSelector {
        modules: vec!["blk.0.rope_freqs.weight".to_string()],
        ..Default::default()
    };
    let error = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect_err("a rotary constant is not a parameter");
    assert!(error.to_string().contains("rotary"), "{error}");
}

#[test]
fn two_names_for_one_allocation_produce_one_update() {
    let mut inventory = inventory();
    let shared = inventory
        .get("blk.0.attn_q.weight")
        .expect("fixture")
        .storage_id;
    // A second listed family (not an unknown one), chosen to sort after
    // `attn_q` so the survivor is the one asserted.
    inventory.tensors.push(tensor(
        "blk.0.ffn_gate.weight",
        [8, 8, 1, 1],
        TensorDtype::F32,
        shared,
    ));
    let set = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .unwrap();
    assert_eq!(
        set.entries
            .iter()
            .filter(|entry| entry.storage_id == shared)
            .count(),
        1
    );
    assert!(set.exclusions.iter().any(|exclusion| matches!(
        &exclusion.reason,
        ExclusionReason::DuplicateStorage { of } if of == "blk.0.attn_q.weight"
    )));
}

#[test]
fn unknown_storage_ids_do_not_make_tensors_aliases() {
    let mut inventory = inventory();
    for tensor in &mut inventory.tensors {
        tensor.storage_id = 0;
    }
    let set = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .unwrap();

    assert_eq!(set.entries.len(), inventory.tensors.len() - 2);
    assert!(names(&set).contains(&OUTPUT_HEAD));
    assert_eq!(set.exclusions.len(), 2);
}

/// An unlisted tensor is left alone and named in the exclusions, not
/// trained just because it is F32 and unfrozen.
#[test]
fn full_leaves_an_unlisted_family_alone_and_says_so() {
    let mut inventory = inventory();
    inventory.tensors.push(tensor(
        "blk.0.quantization_scratch.weight",
        [8, 1, 1, 1],
        TensorDtype::F32,
        999_000,
    ));
    let set = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .expect("the rest of the model still resolves");
    assert!(
        !names(&set).contains(&"blk.0.quantization_scratch.weight"),
        "{:?}",
        names(&set)
    );
    let excluded = set
        .exclusions
        .iter()
        .find(|exclusion| exclusion.name == "blk.0.quantization_scratch.weight")
        .expect("an unlisted tensor is reported, not dropped silently");
    assert_eq!(
        excluded.reason,
        ExclusionReason::UnlistedFamily {
            architecture: "llama".into(),
            family: "quantization_scratch".into(),
        }
    );
}

/// A parameter without a suffix is a listed family, not a wildcard miss.
#[test]
fn a_listed_family_needs_no_weight_suffix_to_be_selected() {
    let mut inventory = inventory();
    inventory.tensors.push(tensor(
        "blk.0.ffn_gate",
        [8, 1, 1, 1],
        TensorDtype::F32,
        888_000,
    ));
    let selector = TrainableSelector {
        modules: vec!["ffn_gate".into()],
        ..Default::default()
    };
    let set = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect("a suffix-less parameter of a listed family resolves");
    assert_eq!(names(&set), vec!["blk.0.ffn_gate"]);
}

#[test]
fn full_refuses_an_architecture_it_has_no_family_list_for() {
    let inventory =
        TensorInventory::new("an-architecture-nobody-tabled", false, inventory().tensors);
    let error = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .expect_err("full has nothing to derive a set from");
    assert!(error.is_user_error(), "{error}");
    let message = error.to_string();
    assert!(
        message.contains("an-architecture-nobody-tabled"),
        "{message}"
    );
    assert!(message.contains("partial"), "{message}");
}

/// `partial` needs no family list, so an untabled architecture is still
/// trainable.
#[test]
fn partial_resolves_on_an_architecture_full_refuses() {
    let inventory =
        TensorInventory::new("an-architecture-nobody-tabled", false, inventory().tensors);
    let selector = TrainableSelector {
        norms: true,
        ..Default::default()
    };
    let set = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect("an explicit selection needs no family list");
    assert!(!set.is_empty());
}

#[test]
fn partial_refuses_a_selected_tensor_of_an_unlisted_family() {
    let mut inventory = inventory();
    inventory.tensors.push(tensor(
        "blk.0.quantization_scratch.weight",
        [8, 1, 1, 1],
        TensorDtype::F32,
        999_000,
    ));
    let selector = TrainableSelector {
        modules: vec!["blk.0.quantization_scratch.weight".into()],
        ..Default::default()
    };
    let error = resolve_base(&inventory, TrainablePolicy::Partial, &selector)
        .expect_err("a listed family is what makes a tensor a parameter");
    let message = error.to_string();
    assert!(message.contains("quantization_scratch"), "{message}");
    // The refusal lists the trainable families, not just the wall.
    assert!(message.contains("attn_q"), "{message}");
}

#[test]
fn a_pattern_is_accepted_alongside_the_aliases() {
    let selector = TrainableSelector {
        modules: vec!["blk.*.ffn_down.weight".into()],
        ..Default::default()
    };
    let set = resolve_base(&inventory(), TrainablePolicy::Partial, &selector).unwrap();
    assert_eq!(
        names(&set),
        ["blk.0.ffn_down.weight", "blk.1.ffn_down.weight"]
    );
}

#[test]
fn explicit_patterns_respect_the_layer_range() {
    let mut selector = TrainableSelector {
        layers: LayerRange::Last(1),
        modules: vec!["blk.*.ffn_down.weight".into()],
        ..Default::default()
    };
    let set = resolve_base(&inventory(), TrainablePolicy::Partial, &selector).unwrap();
    assert_eq!(names(&set), ["blk.1.ffn_down.weight"]);

    selector.modules = vec!["blk.0.ffn_down.weight".into()];
    let error = resolve_base(&inventory(), TrainablePolicy::Partial, &selector).unwrap_err();
    assert!(error.to_string().contains("selects nothing"), "{error}");
}

#[test]
fn aliases_of_frozen_storage_stay_frozen() {
    let mut inventory = inventory();
    for (source, alias) in [
        ("token_embd.weight", "blk.0.embedding_alias.weight"),
        ("rope_freqs.weight", "blk.0.rotary_alias.weight"),
    ] {
        let mut tensor = inventory.get(source).unwrap().clone();
        tensor.name = alias.into();
        inventory.tensors.push(tensor);
    }
    let set = resolve_base(
        &inventory,
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .expect("even an unsupported embedding dtype is excluded through its alias");
    assert!(!names(&set).iter().any(|name| name.contains("alias")));
    for alias in ["blk.0.embedding_alias.weight", "blk.0.rotary_alias.weight"] {
        let selector = TrainableSelector {
            modules: vec![alias.into()],
            ..Default::default()
        };
        let error = resolve_base(&inventory, TrainablePolicy::Partial, &selector).unwrap_err();
        assert!(error.to_string().contains("cannot be trained"), "{error}");
    }
}

#[test]
fn the_manifest_is_stable_and_independent_of_the_update_order() {
    let set = resolve_base(
        &inventory(),
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .unwrap();
    let first = set.manifest_lines();
    let mut reordered = set.clone();
    reordered.entries.reverse();
    assert_eq!(first, reordered.manifest_lines());
    assert!(first[0].contains('\t'));
}

#[test]
fn base_parameter_bytes_are_never_added_on_top_of_the_model_weights() {
    let set = resolve_base(
        &inventory(),
        TrainablePolicy::Full,
        &TrainableSelector::default(),
    )
    .unwrap();
    assert!(set.parameter_bytes() > 0);
    assert_eq!(set.parameter_bytes_on_top(), 0);
    assert_eq!(set.gradient_bytes(), set.n_parameters() * 4);
}

#[test]
fn layer_ranges_parse_the_three_documented_spellings() {
    assert_eq!(LayerRange::parse("all").unwrap(), LayerRange::All);
    assert_eq!(LayerRange::parse(" last:4 ").unwrap(), LayerRange::Last(4));
    assert_eq!(
        LayerRange::parse("12..15").unwrap(),
        LayerRange::Inclusive {
            first: 12,
            last: 15
        }
    );
    assert!(LayerRange::parse("15..12").is_err());
    assert!(LayerRange::parse("last:0").is_err());
    assert!(LayerRange::parse("blk.{12,13}.*").is_err());
}

#[test]
fn a_bound_says_whether_it_was_unreadable_or_merely_too_large() {
    let refusal = |value: &str| LayerRange::parse(value).unwrap_err().to_string();
    assert!(refusal("1..abc").contains("the upper bound is not a number"));
    assert!(refusal("abc..1").contains("the lower bound is not a number"));
    assert!(refusal("last:x").contains("the count is not a number"));
    // Overflow is a different failure than a non-numeric string.
    assert!(refusal("1..4294967296").contains("larger than a block index can be"));
    assert!(refusal("last:99999999999999999999").contains("larger than a block index"));
    // Accepts exactly what `u32::from_str` accepts: leading zeros and a leading sign.
    assert_eq!(
        LayerRange::parse("00..02").unwrap(),
        LayerRange::Inclusive { first: 0, last: 2 }
    );
    assert_eq!(LayerRange::parse("last:+2").unwrap(), LayerRange::Last(2));
    assert_eq!(
        LayerRange::parse("0..4294967295").unwrap(),
        LayerRange::Inclusive {
            first: 0,
            last: 4294967295
        }
    );
}

#[test]
fn policies_round_trip_through_their_document_spelling() {
    for policy in [
        TrainablePolicy::Lora,
        TrainablePolicy::Full,
        TrainablePolicy::Partial,
        TrainablePolicy::Hybrid,
    ] {
        assert_eq!(TrainablePolicy::parse(policy.as_str()).unwrap(), policy);
    }
    assert!(TrainablePolicy::parse("everything").is_err());
    assert!(!TrainablePolicy::Lora.trains_base_weights());
    assert!(TrainablePolicy::Hybrid.trains_base_weights());
}
