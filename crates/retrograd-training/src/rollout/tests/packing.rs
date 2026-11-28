use super::super::packing::*;
use super::super::sampling::*;
use super::super::step::*;
use retrograd_core::{RolloutAdmission, SharedPrefixFanout};

#[test]
fn pack_row_masks_prompt_and_padding() {
    // Sequence: prompt [10, 11], completion [12, 13]; n_ctx 6, pad 99.
    let (tokens, labels, weights) = pack_row(
        &[10, 11, 12, 13],
        &[false, false, true, true],
        &[0.5, -0.25],
        6,
        99,
    )
    .unwrap();
    assert_eq!(tokens, vec![10, 11, 12, 13, 99, 99]);
    // Position 1 predicts token 12, position 2 predicts token 13.
    assert_eq!(labels, vec![-1, 12, 13, -1, -1, -1]);
    assert_eq!(weights, vec![0.0, 0.5, -0.25, 0.0, 0.0, 0.0]);
}

#[test]
fn pack_row_rejects_overflow_and_shape_mismatch() {
    assert!(pack_row(&[1, 2, 3], &[false, true, true], &[1.0, 1.0], 2, 0).is_err());
    assert!(pack_row(&[1, 2, 3], &[false, true, true], &[1.0], 4, 0).is_err());
}

#[test]
fn pack_row_supports_disjoint_policy_segments() {
    let (_, labels, weights) = pack_row(
        &[10, 11, 12, 13, 14, 15],
        &[false, false, true, false, false, true],
        &[0.5, -0.25],
        8,
        99,
    )
    .unwrap();
    assert_eq!(labels, [-1, 12, -1, -1, 15, -1, -1, -1]);
    assert_eq!(weights, [0.0, 0.5, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0]);
}

#[test]
fn reusable_row_clears_only_the_previous_live_ranges() {
    let layout = RowLayout {
        row_width: 8,
        window: 8,
        pad_token: 99,
        batch: 4,
        ubatch: 2,
        n_seq_max: 1,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 2,
    };
    let mut scratch = WeightedStepScratch::new(&layout);
    scratch.begin(1);
    scratch.token_weights.extend([1.0, 2.0, 3.0]);
    scratch
        .pack_row(
            0,
            &Rollout {
                tokens: vec![10, 11, 12, 13, 14],
                train_mask: vec![false, false, true, true, true],
                old_logprobs: Vec::new(),
            },
            &layout,
            3,
        )
        .unwrap();

    scratch.begin(1);
    scratch.token_weights.clear();
    scratch.token_weights.push(4.0);
    scratch
        .pack_row(
            0,
            &Rollout {
                tokens: vec![20, 21, 22],
                train_mask: vec![false, false, true],
                old_logprobs: Vec::new(),
            },
            &layout,
            1,
        )
        .unwrap();

    assert_eq!(scratch.batch.tokens, [20, 21, 22, 99, 99, 99, 99, 99]);
    assert_eq!(scratch.batch.labels, [-1, 22, -1, -1, -1, -1, -1, -1]);
    assert_eq!(
        scratch.batch.weights,
        [0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn multi_row_scratch_isolates_slots_and_survives_resizing() {
    let layout = RowLayout {
        row_width: 4,
        window: 4,
        pad_token: 99,
        batch: 4,
        ubatch: 2,
        n_seq_max: 1,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 1,
    };
    let short = Rollout {
        tokens: vec![20, 21],
        train_mask: vec![false, true],
        old_logprobs: Vec::new(),
    };
    let long = Rollout {
        tokens: vec![10, 11, 12, 13],
        train_mask: vec![false, false, true, true],
        old_logprobs: Vec::new(),
    };
    let mut scratch = WeightedStepScratch::new(&layout);
    scratch.begin(2);
    scratch.token_weights.clear();
    scratch.token_weights.extend([1.0, 1.0]);
    scratch.pack_row(0, &long, &layout, 2).unwrap();
    scratch.token_weights.clear();
    scratch.token_weights.push(1.0);
    scratch.pack_row(1, &short, &layout, 1).unwrap();
    assert_eq!(scratch.batch.n_rows, 2);
    assert_eq!(scratch.batch.tokens, [10, 11, 12, 13, 20, 21, 99, 99]);
    assert_eq!(scratch.batch.labels, [-1, 12, 13, -1, 21, -1, -1, -1]);

    // Shrinking drops the second slot; growing back restores clean rows.
    scratch.begin(1);
    assert_eq!(scratch.batch.tokens.len(), 4);
    scratch.begin(2);
    assert_eq!(scratch.batch.tokens[4..], [99, 99, 99, 99]);
    assert_eq!(scratch.batch.labels[4..], [-1, -1, -1, -1]);
    assert_eq!(scratch.packed_len[1], 0);
}

#[test]
fn chunks_fill_one_accumulation_period_of_real_evals() {
    // Rollout evals: 0 → 2, 1 → 1, 2 → 6 (over budget, own chunk), 3 → 1.
    let evals = vec![2, 1, 6, 1];
    let order = vec![0, 1, 2, 3];
    let chunks = chunk_by_period(&order, &evals, 4);
    assert_eq!(chunks, vec![0..2, 2..3, 3..4]);
    // A single over-budget rollout still trains, alone.
    assert_eq!(chunk_by_period(&[2], &evals, 4), vec![0..1]);
    assert!(chunk_by_period(&[], &evals, 4).is_empty());
}

#[test]
fn shared_prefix_chunks_keep_groups_together_and_split_at_capacity() {
    let rollout = || Rollout {
        tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
        train_mask: vec![false, false, false, false, false, true, true, true],
        old_logprobs: vec![-1.0; 3],
    };
    let rollouts = vec![rollout(), rollout(), rollout(), rollout()];
    let layout = RowLayout {
        row_width: 12,
        window: 12,
        pad_token: 0,
        batch: 12,
        ubatch: 12,
        n_seq_max: 4,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 1,
    };
    // Shared prefix costs four tokens and each member three: two members
    // consume ten real tokens plus two unused-sequence padding slots.
    let chunks =
        grouped_optimizer_chunks(&[2, 0, 3, 1], &[7, 7, 9, 9], &rollouts, &[1; 4], &layout)
            .unwrap();
    assert_eq!(chunks, vec![vec![2, 3], vec![0, 1]]);

    let short = || Rollout {
        tokens: vec![1, 2, 3],
        train_mask: vec![false, false, true],
        old_logprobs: vec![-1.0],
    };
    let short_rollouts = vec![short(), short(), short(), short()];
    let chunks = grouped_optimizer_chunks(
        &[2, 0, 3, 1],
        &[7, 7, 9, 9],
        &short_rollouts,
        &[1; 4],
        &layout,
    )
    .unwrap();
    assert_eq!(chunks, vec![vec![2, 3], vec![0, 1]]);
}

fn packing_layout(width: usize, sequences: usize) -> RowLayout {
    RowLayout {
        row_width: width,
        window: width,
        pad_token: 0,
        batch: width,
        ubatch: width,
        n_seq_max: sequences,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 1,
    }
}

fn packing_rollout(prompt: usize, completion: usize) -> Rollout {
    let mut train_mask = vec![false; prompt];
    train_mask.extend(vec![true; completion]);
    Rollout {
        tokens: vec![1; prompt + completion],
        train_mask,
        old_logprobs: vec![-1.0; completion],
    }
}

fn packing_members(rollouts: &[Rollout]) -> Vec<ChunkMember<'_>> {
    rollouts
        .iter()
        .map(|rollout| ChunkMember {
            group_id: 1,
            rollout,
            advantage: 1.0,
            token_advantages: None,
            reference_logprobs: &[],
        })
        .collect()
}

#[test]
fn packing_reports_exact_width_including_unused_sequence_slots() {
    let rollouts = vec![packing_rollout(250, 15); 8];
    let chunk = packing_members(&rollouts);
    let narrow = packing_layout(256, 8);
    assert_eq!(
        packed_width(&chunk[..2], &narrow).unwrap(),
        Err(PackRefusal::FanoutDoesNotFit {
            required: 285,
            available: 256
        })
    );
    let PackingSelection::Rows { status, reason } = select_packing(&chunk, &narrow, true).unwrap()
    else {
        panic!("long prefix must refuse the narrow geometry");
    };
    assert_eq!(status, "width");
    // Even a singleton needs 249 + 15 + 7 = 271 physical tokens.
    assert!(reason.contains("requires 271 tokens"), "{reason}");
    assert!(reason.contains("training.micro_batch"));
    let wide = packing_layout(512, 8);
    assert_eq!(packed_width(&chunk, &wide).unwrap(), Ok(369));
    let PackingSelection::Packed(ranges) = select_packing(&chunk, &wide, true).unwrap() else {
        panic!("wider geometry should pack all completions");
    };
    assert_eq!(ranges, vec![0..8]);
}

#[test]
fn auto_packing_keeps_short_siblings_packed_beside_a_long_completion() {
    // No uniform fanout >= 2 fits the first member, but [1, 3] does.
    let rollouts = vec![
        packing_rollout(5, 12),
        packing_rollout(5, 3),
        packing_rollout(5, 3),
        packing_rollout(5, 3),
    ];
    let chunk = packing_members(&rollouts);
    let layout = packing_layout(20, 4);
    let PackingSelection::Packed(ranges) = select_packing(&chunk, &layout, true).unwrap() else {
        panic!("the long sibling must not disable packing for the short ones");
    };
    assert_eq!(ranges, vec![0..1, 1..4]);
    let mut scratch = WeightedStepScratch::new(&layout);
    scratch.member_weights = vec![vec![2.0; 12], vec![3.0; 3], vec![4.0; 3], vec![5.0; 3]];
    let mut reduction = 0.0;
    for range in ranges {
        let outcome = scratch
            .pack_sequences(&chunk[range.clone()], range.start, &layout, 21)
            .unwrap();
        assert_eq!(
            outcome,
            if range.start == 0 {
                PackOutcome::Packed {
                    useful_tokens: 16,
                    shared_tokens: 0,
                }
            } else {
                PackOutcome::Packed {
                    useful_tokens: 13,
                    shared_tokens: 4,
                }
            }
        );
        let active = scratch
            .packed_sequence_batch
            .weights
            .iter()
            .filter(|&&w| w != 0.0)
            .count();
        // The transaction's 1/passes and step.rs's compensating passes
        // cancel, leaving the same sum/denominator across unequal passes.
        reduction += scratch.packed_sequence_batch.weights.iter().sum::<f32>() / active as f32;
    }
    assert!((reduction - 60.0 / 21.0).abs() < 1e-6);
}

#[test]
fn forced_packing_reports_width_capability_and_sequence_capacity() {
    let rollouts = vec![packing_rollout(5, 12); 4];
    let chunk = packing_members(&rollouts);
    for requested in [SharedPrefixFanout::Exact(2), SharedPrefixFanout::Max] {
        let mut layout = packing_layout(20, 4);
        layout.shared_prefix_fanout = requested;
        let error = select_packing(&chunk, &layout, true)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("requires"), "{error}");
        assert!(error.contains("available=20"), "{error}");
        assert!(select_packing(&chunk, &layout, false).is_err());
        layout.n_seq_max = 1;
        assert!(select_packing(&chunk, &layout, true).is_err());
    }
}

#[test]
fn max_fanout_is_bounded_by_sequence_slots_but_an_integer_is_not() {
    let rollouts = vec![packing_rollout(5, 3); 4];
    let chunk = packing_members(&rollouts);
    let mut layout = packing_layout(40, 2);
    layout.shared_prefix_fanout = SharedPrefixFanout::Max;
    let PackingSelection::Packed(ranges) = select_packing(&chunk, &layout, true).unwrap() else {
        panic!("max must pack within the available sequence slots");
    };
    assert_eq!(ranges, vec![0..2, 2..4]);
    layout.shared_prefix_fanout = SharedPrefixFanout::Exact(4);
    let error = select_packing(&chunk, &layout, true)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("n_seq_max=2"), "{error}");
}

#[test]
fn packing_fallback_reasons_and_state_changes_are_visible() {
    let rollouts = vec![packing_rollout(5, 3); 2];
    let chunk = packing_members(&rollouts);
    let mut layout = packing_layout(20, 2);
    let mut scratch = WeightedStepScratch::new(&layout);
    for (capability, expected) in [
        (false, "capability"),
        (false, "capability"),
        (true, "packed"),
        (false, "capability"),
    ] {
        let status = match select_packing(&chunk, &layout, capability).unwrap() {
            PackingSelection::Rows { status, .. } => status,
            PackingSelection::Packed(_) => "packed",
        };
        assert_eq!(status, expected);
        scratch.note_packing(status.into(), status.into());
    }
    assert_eq!(scratch.notes, ["capability", "packed", "capability"]);
    layout.shared_prefix_fanout = SharedPrefixFanout::Off;
    assert!(matches!(
        select_packing(&chunk, &layout, true).unwrap(),
        PackingSelection::Rows { status: "off", .. }
    ));
    layout.shared_prefix_fanout = SharedPrefixFanout::Auto;
    assert!(matches!(
        select_packing(&chunk[..1], &layout, true).unwrap(),
        PackingSelection::Rows {
            status: "members",
            ..
        }
    ));
    layout.n_seq_max = 1;
    assert!(matches!(
        select_packing(&chunk, &layout, true).unwrap(),
        PackingSelection::Rows {
            status: "sequences",
            ..
        }
    ));
}

#[test]
fn packed_width_and_packer_agree_for_divergent_and_sparse_trajectories() {
    let mut rollouts = vec![packing_rollout(5, 6); 3];
    rollouts[1].tokens[0] = 7; // Independent prefix inside the same reward group.
    rollouts[2].train_mask[7] = false; // Tool observation between trained segments.
    rollouts[2].train_mask[10] = false; // Trailing observation is not an input.
    let chunk = packing_members(&rollouts);
    let mut layout = packing_layout(40, 4);
    let required = packed_width(&chunk, &layout).unwrap().unwrap();
    assert_eq!(required, 4 * 3 + 6 + 6 + 5 + 1);
    layout.ubatch = required;
    let mut scratch = WeightedStepScratch::new(&layout);
    scratch.member_weights = rollouts
        .iter()
        .map(|r| vec![1.0; r.completion_len()])
        .collect();
    assert_eq!(
        scratch.pack_sequences(&chunk, 0, &layout, 20).unwrap(),
        PackOutcome::Packed {
            useful_tokens: required - 1,
            shared_tokens: 0
        }
    );
    layout.ubatch -= 1;
    assert_eq!(
        scratch.pack_sequences(&chunk, 0, &layout, 20).unwrap(),
        PackOutcome::Refused(PackRefusal::FanoutDoesNotFit {
            required,
            available: required - 1
        })
    );
}

#[test]
fn packed_sequences_share_each_prompt_and_isolate_groups() {
    let a0 = Rollout {
        tokens: vec![1, 2, 3, 4],
        train_mask: vec![false, false, true, true],
        old_logprobs: vec![-1.0; 2],
    };
    let a1 = a0.clone();
    let b0 = Rollout {
        tokens: vec![5, 6, 7],
        train_mask: vec![false, false, true],
        old_logprobs: vec![-1.0],
    };
    let chunk = [
        ChunkMember {
            group_id: 10,
            rollout: &a0,
            advantage: 0.0,
            token_advantages: None,
            reference_logprobs: &[],
        },
        ChunkMember {
            group_id: 10,
            rollout: &a1,
            advantage: 0.0,
            token_advantages: None,
            reference_logprobs: &[],
        },
        ChunkMember {
            group_id: 20,
            rollout: &b0,
            advantage: 0.0,
            token_advantages: None,
            reference_logprobs: &[],
        },
    ];
    let layout = RowLayout {
        row_width: 10,
        window: 10,
        pad_token: 99,
        batch: 10,
        ubatch: 10,
        n_seq_max: 4,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 1,
    };
    let mut scratch = WeightedStepScratch::new(&layout);
    scratch.member_weights = vec![vec![1.0; 2], vec![1.0; 2], vec![1.0]];
    assert!(matches!(
        scratch.pack_sequences(&chunk, 0, &layout, 5).unwrap(),
        PackOutcome::Packed { .. }
    ));
    let batch = &scratch.packed_sequence_batch;

    assert_eq!(batch.tokens, [1, 2, 3, 2, 3, 5, 6, 99, 99, 99]);
    assert_eq!(batch.labels, [-1, 3, 4, 3, 4, -1, 7, -1, -1, -1]);
    assert_eq!(batch.positions, [0, 1, 2, 1, 2, 0, 1, 0, 3, 4]);
    let memberships = batch
        .seq_offsets
        .windows(2)
        .map(|range| batch.seq_ids[range[0]..range[1]].to_vec())
        .collect::<Vec<_>>();
    assert_eq!(
        memberships,
        vec![
            vec![0, 1],
            vec![0],
            vec![0],
            vec![1],
            vec![1],
            vec![2],
            vec![2],
            vec![3],
            vec![0],
            vec![0],
        ]
    );
}

#[test]
fn packed_sequences_stay_continuous_when_the_last_token_is_not_trained() {
    // A multi-turn trajectory ending on an untrained tool observation: the
    // tail padding must continue sequence 0 from the last position it
    // actually owns, not from `tokens.len() - 2`.
    let rollout = Rollout {
        tokens: vec![1, 2, 3, 4, 5],
        train_mask: vec![false, false, true, true, false],
        old_logprobs: vec![-1.0; 2],
    };
    let chunk = [ChunkMember {
        group_id: 1,
        rollout: &rollout,
        advantage: 0.0,
        token_advantages: None,
        reference_logprobs: &[],
    }];
    let layout = RowLayout {
        row_width: 10,
        window: 10,
        pad_token: 99,
        batch: 10,
        ubatch: 10,
        n_seq_max: 2,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 1,
    };
    let mut scratch = WeightedStepScratch::new(&layout);
    scratch.member_weights = vec![vec![1.0; 2]];
    assert!(matches!(
        scratch.pack_sequences(&chunk, 0, &layout, 5).unwrap(),
        PackOutcome::Packed { .. }
    ));
    let batch = &scratch.packed_sequence_batch;

    let mut sequence_zero = batch
        .seq_offsets
        .windows(2)
        .enumerate()
        .filter(|(_, range)| batch.seq_ids[range[0]..range[1]].contains(&0))
        .map(|(token, _)| batch.positions[token])
        .collect::<Vec<_>>();
    sequence_zero.sort_unstable();
    sequence_zero.dedup();
    assert_eq!(
        sequence_zero,
        (0..sequence_zero.len() as i32).collect::<Vec<_>>(),
        "positions {:?}",
        batch.positions
    );
}
