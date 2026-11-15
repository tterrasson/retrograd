//! Which experts to pin in the expert device cache. Pure policy: the scores
//! come from routing counts, the decisions go back to the caller as
//! [`PinChange`]s, and nothing here touches the engine.
//!
//! A pin is a preference the cache may revoke, so a wrong decision costs
//! uploads and never correctness. What the policy guards against is churn:
//! a candidate replaces a pinned expert only when it is clearly hotter
//! ([`should_promote`]), a repin swaps at most [`MAX_SWAPS_PER_REPIN`]
//! experts per group, and a group never holds more pins than its limit.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use super::Bank;

/// Swaps one repin may make in one cache group: a sudden change of load moves
/// the pins over several repins instead of reloading a group at once.
pub const MAX_SWAPS_PER_REPIN: usize = 8;

/// Decoded rows between two repins when the configuration does not say.
/// Routing counts are sampled, so a shorter window mostly measures noise.
pub const DEFAULT_REPIN_EVERY: NonZeroU32 = NonZeroU32::new(1024).unwrap();

/// Decayed routing frequency of one expert: saturating, and halved after
/// each repin so that old load fades.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Heat(u32);

impl Heat {
    pub const fn new(count: u32) -> Self {
        Self(count)
    }

    pub const fn get(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn add(self, count: u32) -> Self {
        Self(self.0.saturating_add(count))
    }

    #[must_use]
    pub const fn decay(self) -> Self {
        Self(self.0 >> 1)
    }
}

/// Whether a candidate scored `hot` should replace a pinned expert scored
/// `cold`: hotter by a quarter plus a constant, so that two experts of equal
/// load never trade places and small sampled counts do not cause swaps.
/// Saturating, so a pin at the top of the range cannot be overtaken.
pub fn should_promote(hot: u64, cold: u64) -> bool {
    hot > cold.saturating_add(cold / 4).saturating_add(4)
}

/// The score a repin ranks experts by: the decayed past plus the counts
/// observed since the last repin, at full weight.
pub fn lfru_score(heat: Heat, window: u32) -> u64 {
    u64::from(heat.get()) + u64::from(window)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scored {
    pub key: ExpertKey,
    pub score: u64,
}

/// Pin `pin`, releasing `unpin` when the group is at its limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swap {
    pub unpin: Option<ExpertKey>,
    pub pin: ExpertKey,
}

/// The swaps of one group: free pins go to the hottest candidates that clear
/// the threshold against nothing, then the hottest candidates replace the
/// coldest pins while [`should_promote`] holds. At most `max_swaps`, and
/// never more than `limit` pins once applied.
pub fn pick_swaps(
    pinned: &[Scored],
    candidates: &[Scored],
    limit: usize,
    max_swaps: usize,
) -> Vec<Swap> {
    let mut hot = candidates.to_vec();
    hot.sort_by(|a, b| b.score.cmp(&a.score).then(a.key.cmp(&b.key)));
    let mut cold = pinned.to_vec();
    cold.sort_by(|a, b| a.score.cmp(&b.score).then(b.key.cmp(&a.key)));
    let mut cold = cold.into_iter();
    let mut free = limit.saturating_sub(pinned.len());
    let mut swaps = Vec::new();
    // The candidates only get colder and the pins only hotter, so the first
    // pair that fails the threshold ends the search.
    for candidate in hot {
        if swaps.len() >= max_swaps {
            break;
        }
        if free > 0 {
            if !should_promote(candidate.score, 0) {
                break;
            }
            free -= 1;
            swaps.push(Swap {
                unpin: None,
                pin: candidate.key,
            });
            continue;
        }
        let Some(victim) = cold.next() else {
            break;
        };
        if !should_promote(candidate.score, victim.score) {
            break;
        }
        swaps.push(Swap {
            unpin: Some(victim.key),
            pin: candidate.key,
        });
    }
    swaps
}

/// One cache group as the engine reports it: the layers sharing its slots,
/// the experts per layer, and how many pins keep its admission guarantee.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinGroup {
    pub layers: Vec<u32>,
    pub n_expert: u32,
    pub pin_limit: usize,
}

/// What to do to one layer: release `unpin`, then pin `pin`, hottest first.
/// `pin` lists every expert of the layer the policy holds pinned, so a pin
/// the cache revoked under load is restored.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinChange {
    pub layer: u32,
    pub unpin: Vec<u32>,
    pub pin: Vec<u32>,
}

struct GroupState {
    layers: Vec<u32>,
    n_expert: u32,
    limit: usize,
    /// `[row * n_expert + expert]`, rows in the order of `layers`.
    heat: Vec<Heat>,
    window: Vec<u32>,
    pinned: Vec<bool>,
}

impl GroupState {
    fn index(&self, row: usize, expert: u32) -> usize {
        // Widening: `expert < n_expert`, and the vectors were sized from both.
        row * self.n_expert as usize + expert as usize
    }

    fn key(&self, index: usize) -> ExpertKey {
        let n = self.n_expert as usize;
        ExpertKey {
            layer: self.layers[index / n],
            // `index % n < n_expert`, which is a u32.
            expert: u32::try_from(index % n).expect("expert index below n_expert"),
        }
    }

    fn score(&self, index: usize) -> u64 {
        lfru_score(self.heat[index], self.window[index])
    }
}

/// The pins of every cache group, driven between decode steps: routing
/// counts go in through [`Self::observe`] and [`Self::seed`], pin changes
/// come out of [`Self::repin`] every `repin_every` decoded rows.
pub struct ExpertPinner {
    groups: Vec<GroupState>,
    /// layer -> (group, row)
    rows: BTreeMap<u32, (usize, usize)>,
    repin_every: u64,
    since_repin: u64,
}

impl ExpertPinner {
    /// Groups without layers, without experts or with no pin to give are
    /// kept out; a layer listed by two groups belongs to the first.
    pub fn new(groups: Vec<PinGroup>, repin_every: NonZeroU32) -> Self {
        let mut rows = BTreeMap::new();
        let mut states = Vec::new();
        for group in groups {
            if group.n_expert == 0 || group.pin_limit == 0 {
                continue;
            }
            let id = states.len();
            let mut layers = Vec::new();
            for layer in group.layers {
                if let std::collections::btree_map::Entry::Vacant(entry) = rows.entry(layer) {
                    entry.insert((id, layers.len()));
                    layers.push(layer);
                }
            }
            if layers.is_empty() {
                continue;
            }
            let n = layers.len() * group.n_expert as usize;
            states.push(GroupState {
                layers,
                n_expert: group.n_expert,
                limit: group.pin_limit,
                heat: vec![Heat::default(); n],
                window: vec![0; n],
                pinned: vec![false; n],
            });
        }
        Self {
            groups: states,
            rows,
            repin_every: u64::from(repin_every.get()),
            since_repin: 0,
        }
    }

    /// Whether any group can hold a pin.
    pub fn is_active(&self) -> bool {
        !self.groups.is_empty()
    }

    /// Calls `f(group, index, count)` once per cached layer of `banks`: every
    /// bank of a layer is indexed by the same IDs, so the first one speaks for
    /// the layer.
    fn each_count(
        &mut self,
        banks: &[Bank],
        counts: &[Vec<u32>],
        mut f: impl FnMut(&mut GroupState, usize, u32),
    ) {
        let mut seen = BTreeSet::new();
        for (bank, counts) in banks.iter().zip(counts) {
            let Some(&(id, row)) = self.rows.get(&bank.layer) else {
                continue;
            };
            if !seen.insert(bank.layer) {
                continue;
            }
            let group = &mut self.groups[id];
            if counts.len() != group.n_expert as usize {
                continue;
            }
            for (expert, &count) in (0..group.n_expert).zip(counts) {
                let index = group.index(row, expert);
                f(group, index, count);
            }
        }
    }

    /// Adds counts observed since the last call to the current window.
    pub fn observe(&mut self, banks: &[Bank], counts: &[Vec<u32>]) {
        self.each_count(banks, counts, |group, index, count| {
            group.window[index] = group.window[index].saturating_add(count);
        });
    }

    /// Adds the persisted history to the heat and pins the hottest experts up
    /// to each group's limit, without the per-repin swap bound: the first
    /// pins of a warm start should not wait for several repins.
    pub fn seed(&mut self, banks: &[Bank], counts: &[Vec<u32>]) -> Vec<PinChange> {
        self.each_count(banks, counts, |group, index, count| {
            group.heat[index] = group.heat[index].add(count);
        });
        self.select(usize::MAX)
    }

    /// Counts `rows` decoded rows; true when a repin is due.
    pub fn advance(&mut self, rows: u64) -> bool {
        self.since_repin = self.since_repin.saturating_add(rows);
        self.since_repin >= self.repin_every
    }

    /// The swaps that pass the hysteresis, then the decay of the heat.
    pub fn repin(&mut self) -> Vec<PinChange> {
        self.since_repin = 0;
        let changes = self.select(MAX_SWAPS_PER_REPIN);
        for group in &mut self.groups {
            for (heat, window) in group.heat.iter_mut().zip(&mut group.window) {
                *heat = heat.add(*window).decay();
                *window = 0;
            }
        }
        changes
    }

    /// The cache could not pin these experts: they are no longer held pinned.
    pub fn rejected(&mut self, layer: u32, experts: &[u32]) {
        let Some(&(id, row)) = self.rows.get(&layer) else {
            return;
        };
        let group = &mut self.groups[id];
        for &expert in experts.iter().filter(|&&expert| expert < group.n_expert) {
            let index = group.index(row, expert);
            group.pinned[index] = false;
        }
    }

    /// The experts held pinned, in key order.
    pub fn pinned(&self) -> Vec<ExpertKey> {
        let mut keys: Vec<ExpertKey> = self
            .groups
            .iter()
            .flat_map(|group| {
                (0..group.pinned.len())
                    .filter(|&index| group.pinned[index])
                    .map(|index| group.key(index))
            })
            .collect();
        keys.sort_unstable();
        keys
    }

    fn select(&mut self, max_swaps: usize) -> Vec<PinChange> {
        let mut changes: BTreeMap<u32, PinChange> = BTreeMap::new();
        for group in &mut self.groups {
            let mut pinned = Vec::new();
            let mut candidates = Vec::new();
            for index in 0..group.pinned.len() {
                let scored = Scored {
                    key: group.key(index),
                    score: group.score(index),
                };
                if group.pinned[index] {
                    pinned.push(scored);
                } else {
                    candidates.push(scored);
                }
            }
            let rows = &self.rows;
            let n_expert = group.n_expert as usize;
            // Widening: rows and experts index vectors sized from both.
            let index_of = |key: ExpertKey| rows[&key.layer].1 * n_expert + key.expert as usize;
            for swap in pick_swaps(&pinned, &candidates, group.limit, max_swaps) {
                if let Some(unpin) = swap.unpin {
                    group.pinned[index_of(unpin)] = false;
                    changes
                        .entry(unpin.layer)
                        .or_insert_with(|| PinChange {
                            layer: unpin.layer,
                            ..PinChange::default()
                        })
                        .unpin
                        .push(unpin.expert);
                }
                group.pinned[index_of(swap.pin)] = true;
            }
            let mut held: Vec<Scored> = (0..group.pinned.len())
                .filter(|&index| group.pinned[index])
                .map(|index| Scored {
                    key: group.key(index),
                    score: group.score(index),
                })
                .collect();
            held.sort_by(|a, b| b.score.cmp(&a.score).then(a.key.cmp(&b.key)));
            for scored in held {
                changes
                    .entry(scored.key.layer)
                    .or_insert_with(|| PinChange {
                        layer: scored.key.layer,
                        ..PinChange::default()
                    })
                    .pin
                    .push(scored.key.expert);
            }
        }
        changes.into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bank(layer: u32, n_expert: usize) -> Bank {
        Bank {
            layer,
            role: "up".into(),
            n_expert,
        }
    }

    fn pinner(limit: usize) -> ExpertPinner {
        ExpertPinner::new(
            vec![PinGroup {
                layers: vec![0, 1],
                n_expert: 4,
                pin_limit: limit,
            }],
            NonZeroU32::new(10).unwrap(),
        )
    }

    fn key(layer: u32, expert: u32) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    #[test]
    fn heat_saturates_and_halves() {
        assert_eq!(Heat::new(u32::MAX).add(1).get(), u32::MAX);
        assert_eq!(Heat::new(9).decay().get(), 4);
        assert_eq!(Heat::new(1).decay().decay().get(), 0);
    }

    #[test]
    fn promotion_needs_a_clear_margin() {
        assert!(!should_promote(4, 0));
        assert!(should_promote(5, 0));
        assert!(!should_promote(129, 100), "100 + 25 + 4 = 129");
        assert!(should_promote(130, 100));
        assert!(!should_promote(100, 100));
        assert!(!should_promote(u64::MAX, u64::MAX));
        assert!(!should_promote(u64::MAX, u64::MAX - 1));
        assert_eq!(
            lfru_score(Heat::new(u32::MAX), u32::MAX),
            2 * u64::from(u32::MAX)
        );
    }

    #[test]
    fn swaps_fill_free_pins_then_replace_clearly_colder_ones() {
        let scored = |layer, expert, score| Scored {
            key: key(layer, expert),
            score,
        };
        let pinned = [scored(0, 0, 100), scored(0, 1, 10)];
        let candidates = [scored(0, 2, 200), scored(0, 3, 12), scored(1, 0, 300)];
        // One free pin goes to the hottest candidate, then 200 replaces 10;
        // 12 does not clear 100.
        assert_eq!(
            pick_swaps(&pinned, &candidates, 3, 8),
            [
                Swap {
                    unpin: None,
                    pin: key(1, 0)
                },
                Swap {
                    unpin: Some(key(0, 1)),
                    pin: key(0, 2)
                },
            ]
        );
        assert_eq!(pick_swaps(&pinned, &candidates, 3, 1).len(), 1);
        assert!(pick_swaps(&pinned, &candidates, 3, 0).is_empty());
        // Counts below the noise floor do not take a free pin.
        assert!(pick_swaps(&[], &[scored(0, 0, 4)], 2, 8).is_empty());
    }

    #[test]
    fn a_saturated_pin_is_not_replaced() {
        let mut pins = pinner(1);
        let banks = [bank(0, 4)];
        pins.seed(&banks, &[vec![u32::MAX, 0, 0, 0]]);
        assert_eq!(pins.pinned(), [key(0, 0)]);
        for _ in 0..4 {
            // The pinned expert keeps its saturated count, a rival climbs to
            // the same saturation: equal scores never swap.
            pins.observe(&banks, &[vec![u32::MAX, u32::MAX, 0, 0]]);
            pins.repin();
            assert_eq!(pins.pinned(), [key(0, 0)]);
        }
    }

    #[test]
    fn alternating_load_within_a_window_does_not_swap() {
        let mut pins = pinner(2);
        let banks = [bank(0, 4), bank(1, 4)];
        let mut swaps = 0;
        let mut previous = Vec::new();
        for round in 0..50_u32 {
            // Experts 0 and 1 of layer 0 alternate every few steps, inside the
            // repin window; expert 2 sees a little noise.
            for step in 0..10 {
                let counts = if step % 2 == 0 {
                    vec![vec![20, 0, round % 3, 0], vec![0; 4]]
                } else {
                    vec![vec![0, 20, 0, 0], vec![0; 4]]
                };
                pins.observe(&banks, &counts);
            }
            let changes = pins.repin();
            swaps += changes
                .iter()
                .map(|change| change.unpin.len())
                .sum::<usize>();
            let now = pins.pinned();
            if round > 0 {
                assert_eq!(now, previous, "round {round}");
            }
            previous = now;
        }
        assert_eq!(swaps, 0);
        assert_eq!(previous, [key(0, 0), key(0, 1)]);
    }

    #[test]
    fn the_limit_holds_under_any_load() {
        let mut pins = ExpertPinner::new(
            vec![
                PinGroup {
                    layers: vec![0, 1],
                    n_expert: 8,
                    pin_limit: 3,
                },
                PinGroup {
                    layers: vec![2],
                    n_expert: 8,
                    pin_limit: 5,
                },
            ],
            NonZeroU32::MIN,
        );
        let banks = [bank(0, 8), bank(1, 8), bank(2, 8)];
        // A deterministic pseudo-random load.
        let mut state = 0x2545_f491_u32;
        for _ in 0..500 {
            let counts: Vec<Vec<u32>> = (0..3)
                .map(|_| {
                    (0..8)
                        .map(|_| {
                            state ^= state << 13;
                            state ^= state >> 17;
                            state ^= state << 5;
                            state % 97
                        })
                        .collect()
                })
                .collect();
            pins.observe(&banks, &counts);
            let changes = pins.repin();
            let pinned = pins.pinned();
            assert!(pinned.iter().filter(|key| key.layer < 2).count() <= 3);
            assert!(pinned.iter().filter(|key| key.layer == 2).count() <= 5);
            for change in &changes {
                assert!(
                    change
                        .unpin
                        .iter()
                        .all(|expert| !change.pin.contains(expert))
                );
            }
            let unpins: usize = changes.iter().map(|change| change.unpin.len()).sum();
            assert!(unpins <= 2 * MAX_SWAPS_PER_REPIN);
        }
    }

    #[test]
    fn pins_follow_heat_across_layers_and_repin_every_counts_rows() {
        let mut pins = pinner(2);
        let banks = [bank(0, 4), bank(0, 4), bank(1, 4)];
        // Two banks of layer 0 report the same IDs: counted once.
        let changes = pins.seed(
            &banks,
            &[vec![0, 0, 50, 0], vec![0, 0, 50, 0], vec![90, 0, 0, 0]],
        );
        assert_eq!(pins.pinned(), [key(0, 2), key(1, 0)]);
        assert_eq!(
            changes,
            [
                PinChange {
                    layer: 0,
                    unpin: vec![],
                    pin: vec![2]
                },
                PinChange {
                    layer: 1,
                    unpin: vec![],
                    pin: vec![0]
                },
            ]
        );
        assert!(!pins.advance(9));
        assert!(pins.advance(1));
        // The load moves to layer 1, expert 3: it replaces the colder pin.
        pins.observe(&banks, &[vec![0; 4], vec![0; 4], vec![0, 0, 0, 400]]);
        let changes = pins.repin();
        assert!(!pins.advance(9), "a repin restarts the row count");
        assert_eq!(pins.pinned(), [key(1, 0), key(1, 3)]);
        assert_eq!(
            changes,
            [
                PinChange {
                    layer: 0,
                    unpin: vec![2],
                    pin: vec![]
                },
                PinChange {
                    layer: 1,
                    unpin: vec![],
                    pin: vec![3, 0]
                },
            ]
        );
        pins.rejected(1, &[3]);
        assert_eq!(pins.pinned(), [key(1, 0)]);
    }

    #[test]
    fn groups_without_pins_are_inactive() {
        let pins = ExpertPinner::new(
            vec![PinGroup {
                layers: vec![0],
                n_expert: 4,
                pin_limit: 0,
            }],
            NonZeroU32::MIN,
        );
        assert!(!pins.is_active());
    }
}
