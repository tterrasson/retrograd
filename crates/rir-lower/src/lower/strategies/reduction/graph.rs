//! The value-graph walks the reduction lowering shares: reachability, axis
//! dependence, and the result nodes an expression reads.

use rir_core::{AxisId, Kernel, Op, ValueId};

/// Whether `target` is reachable from `from` in the value graph - "does this
/// expression read that node".
///
/// It stops at `Reduce`/`Scan` for the same reason `collect_result_deps` does:
/// a result node is a value of an *earlier* pass, so what it reads is not read
/// by the expression being lowered here.
pub(crate) fn reaches(k: &Kernel, from: ValueId, target: ValueId) -> bool {
    if from == target {
        return true;
    }
    let any = |vs: &[ValueId]| vs.iter().any(|&v| reaches(k, v, target));
    match &k.ops()[from.0 as usize] {
        Op::ConstF32(_) | Op::Param(_) | Op::Index(_) | Op::AxisExtent(_) => false,
        Op::Reduce { .. } | Op::Scan { .. } => false,
        Op::Read { idx, .. } => any(idx),
        Op::Dequant { value, .. } => reaches(k, *value, target),
        Op::RepeatIndex { index, .. } => reaches(k, *index, target),
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => any(&[*a, *b]),
        Op::Sqrt(a) | Op::Exp(a) | Op::Tanh(a) | Op::Erf(a) => reaches(k, *a, target),
        Op::Cmp { lhs, rhs, .. } => any(&[*lhs, *rhs]),
        Op::Select { cond, t, f } => any(&[*cond, *t, *f]),
        Op::Write { .. } => unreachable!("Write is not a value"),
    }
}

/// Whether `v` depends on the index of `axis`.
pub(crate) fn depends_on_axis(k: &Kernel, v: ValueId, axis: AxisId) -> bool {
    let direct = k.ops().iter().enumerate().any(|(i, op)| {
        matches!(op, Op::Index(a) if *a == axis) && reaches(k, v, ValueId(i as u32))
    });
    if direct {
        return true;
    }
    // `reaches` deliberately stops at earlier reduction results. Those are
    // still column-dependent values: sharing their registers (or expressions
    // using them) would give every column the first column's result.
    let mut results = Vec::new();
    collect_result_deps(k, v, &mut results);
    results
        .into_iter()
        .any(|result| match &k.ops()[result.0 as usize] {
            Op::Reduce { value, .. } | Op::Scan { value, .. } => depends_on_axis(k, *value, axis),
            _ => unreachable!("collect_result_deps returns only result nodes"),
        })
}

/// Finds `Reduce`/`Scan` nodes reachable from `v`, stopping at those nodes.
pub(crate) fn collect_result_deps(k: &Kernel, v: ValueId, out: &mut Vec<ValueId>) {
    match &k.ops()[v.0 as usize] {
        Op::Reduce { .. } | Op::Scan { .. } => out.push(v),
        Op::ConstF32(_) | Op::Param(_) | Op::Index(_) | Op::AxisExtent(_) => {}
        Op::Read { idx, .. } => {
            for &i in idx {
                collect_result_deps(k, i, out);
            }
        }
        Op::Dequant { value, .. } => collect_result_deps(k, *value, out),
        Op::RepeatIndex { index, .. } => collect_result_deps(k, *index, out),
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
            collect_result_deps(k, *a, out);
            collect_result_deps(k, *b, out);
        }
        Op::Sqrt(a) | Op::Exp(a) | Op::Tanh(a) | Op::Erf(a) => collect_result_deps(k, *a, out),
        Op::Cmp { lhs, rhs, .. } => {
            collect_result_deps(k, *lhs, out);
            collect_result_deps(k, *rhs, out);
        }
        Op::Select { cond, t, f } => {
            collect_result_deps(k, *cond, out);
            collect_result_deps(k, *t, out);
            collect_result_deps(k, *f, out);
        }
        Op::Write { .. } => unreachable!("Write is not a value"),
    }
}
