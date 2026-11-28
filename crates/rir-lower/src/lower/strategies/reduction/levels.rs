//! Reduction dependency levels: a reduction whose input depends on another
//! runs in a later pass. Levels are a graph property, not a hardware one, so
//! both the serial and the lane strategies replay their loops per level.

use std::collections::HashMap;

use rir_core::{Kernel, ValueId};

use super::graph::collect_result_deps;

pub(crate) type Reduces = [(ValueId, rir_core::ReduceOp, ValueId)];

/// Groups kernel reductions by dependency **level**, from lowest to highest.
/// A reduction whose input depends on another runs in a later pass. Both
/// strategies share this grouping because levels are a graph property, not a
/// hardware property.
pub(crate) fn reduce_levels(
    k: &Kernel,
    reduces: &Reduces,
) -> std::collections::BTreeMap<u32, Vec<(ValueId, rir_core::ReduceOp, ValueId)>> {
    let mut levels = std::collections::BTreeMap::new();
    let mut memo = HashMap::new();
    for (rv, rop, rin) in reduces {
        let l = reduce_level(k, reduces, &mut memo, *rv);
        levels
            .entry(l)
            .or_insert_with(Vec::new)
            .push((*rv, *rop, *rin));
    }
    levels
}

/// Reduction level: one plus the maximum level of reductions on which its
/// input depends. SSA form prevents cycles.
pub(crate) fn reduce_level(
    k: &Kernel,
    reduces: &[(ValueId, rir_core::ReduceOp, ValueId)],
    memo: &mut HashMap<ValueId, u32>,
    rv: ValueId,
) -> u32 {
    if let Some(&l) = memo.get(&rv) {
        return l;
    }
    let input = reduces
        .iter()
        .find(|(v, _, _)| *v == rv)
        .map(|(_, _, i)| *i)
        .expect("known reduction");
    let mut deps = Vec::new();
    collect_result_deps(k, input, &mut deps);
    let l = 1 + deps
        .iter()
        .map(|&d| reduce_level(k, reduces, memo, d))
        .max()
        .unwrap_or(0);
    memo.insert(rv, l);
    l
}
