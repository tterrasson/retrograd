//! The value-graph walks the reduction lowering shares: reachability, axis
//! dependence, and the result nodes an expression reads.

use rir_core::{AxisId, Kernel, Op, ValueId};

/// Whether `target` is reachable from `from` in the current pass.
pub(super) fn reaches(k: &Kernel, from: ValueId, target: ValueId) -> bool {
    from == target || any_pass_input(&k.ops()[from.0 as usize], |input| reaches(k, input, target))
}

/// Whether `v` varies with the index of `axis`, including through earlier
/// results. Sharing registers across that axis would otherwise give every
/// point the first point's result.
pub(super) fn depends_on_axis(k: &Kernel, v: ValueId, axis: AxisId) -> bool {
    match &k.ops()[v.0 as usize] {
        Op::Index(index_axis) => *index_axis == axis,
        Op::Reduce { value, .. } | Op::Scan { value, .. } => depends_on_axis(k, *value, axis),
        op => any_pass_input(op, |input| depends_on_axis(k, input, axis)),
    }
}

/// Finds `Reduce`/`Scan` nodes reachable from `v` in the current pass.
pub(super) fn collect_result_deps(k: &Kernel, v: ValueId, out: &mut Vec<ValueId>) {
    let op = &k.ops()[v.0 as usize];
    if matches!(op, Op::Reduce { .. } | Op::Scan { .. }) {
        out.push(v);
    } else {
        any_pass_input(op, |input| {
            collect_result_deps(k, input, out);
            false
        });
    }
}

/// Visits the operands read in this pass, stopping when `visit` returns true.
/// Reduction and scan results are values from earlier passes.
fn any_pass_input(op: &Op, mut visit: impl FnMut(ValueId) -> bool) -> bool {
    match op {
        Op::ConstF32(_) | Op::Param(_) | Op::Index(_) | Op::AxisExtent(_) => false,
        Op::Reduce { .. } | Op::Scan { .. } => false,
        Op::Read { idx, .. } => idx.iter().copied().any(visit),
        Op::Dequant { value, .. }
        | Op::RepeatIndex { index: value, .. }
        | Op::Sqrt(value)
        | Op::Exp(value)
        | Op::Tanh(value)
        | Op::Erf(value) => visit(*value),
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => visit(*a) || visit(*b),
        Op::Cmp { lhs, rhs, .. } => visit(*lhs) || visit(*rhs),
        Op::Select { cond, t, f } => visit(*cond) || visit(*t) || visit(*f),
        Op::Write { .. } => unreachable!("Write is not a value"),
    }
}
