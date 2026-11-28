use super::super::sampling::*;
use retrograd_core::{RolloutAdmission, SharedPrefixFanout};

#[test]
fn sampling_waves_keep_groups_whole_and_cover_every_member() {
    // Capacity is a multiple of the group size: one group per wave.
    assert_eq!(
        continuous_waves(&[2, 2], 2),
        vec![vec![(0, 0), (0, 1)], vec![(1, 0), (1, 1)]]
    );
    // Ragged capacity: the third group would straddle, so it starts a wave of
    // its own instead of paying for its prompt in both.
    let waves = continuous_waves(&[2, 2, 2], 5);
    assert_eq!(
        waves,
        vec![vec![(0, 0), (0, 1), (1, 0), (1, 1)], vec![(2, 0), (2, 1)],]
    );
    // A group wider than the capacity is the one case that splits.
    assert_eq!(
        continuous_waves(&[3], 2),
        vec![vec![(0, 0), (0, 1)], vec![(0, 2)]]
    );
    // Whatever the shape: every member exactly once, in order, and no wave
    // above the capacity.
    for capacity in 1..=9 {
        let sizes = [4, 1, 3, 8];
        let waves = continuous_waves(&sizes, capacity);
        assert!(waves.iter().all(|wave| wave.len() <= capacity));
        let flat = waves.concat();
        let mut expected = Vec::new();
        for (group, &size) in sizes.iter().enumerate() {
            expected.extend((0..size).map(|member| (group, member)));
        }
        let mut sorted = flat.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, expected, "capacity {capacity}");
        // Per group, members stay in increasing order: that is what lets the
        // caller reassemble a split group by pushing in wave order.
        for (group, &size) in sizes.iter().enumerate() {
            let members = flat
                .iter()
                .filter(|(candidate, _)| *candidate == group)
                .map(|(_, member)| *member)
                .collect::<Vec<_>>();
            assert_eq!(
                members,
                (0..size).collect::<Vec<_>>(),
                "capacity {capacity}"
            );
        }
    }
}

#[test]
fn generation_room_refuses_a_prompt_that_fills_the_window() {
    let layout = RowLayout {
        row_width: 32,
        window: 16,
        pad_token: 0,
        batch: 16,
        ubatch: 16,
        n_seq_max: 1,
        shared_prefix_fanout: SharedPrefixFanout::Auto,
        rollout_admission: RolloutAdmission::Lockstep,
        generation_slots: 1,
        generation_batch: 1,
        steps_per_row: 1,
    };
    assert_eq!(generation_room(&layout, 4).unwrap(), 12);
    assert!(generation_room(&layout, 16).is_err());
    assert!(
        generation_room(&layout, 17).is_err(),
        "no wrapping subtraction"
    );
}
