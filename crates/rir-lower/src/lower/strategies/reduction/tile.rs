//! The parallel-space tiles of a reduction and the point machinery the
//! accumulation loops share: the lane/row tiles, the points one subgroup
//! accumulates, and the per-point emission of accumulations.

use std::collections::HashMap;

use rir_core::{AxisId, ValueId};

use crate::loop_ir::*;
use crate::lower::{LowerError, Lowerer};

use super::graph::depends_on_axis;

/// A lane tile: the second parallel axis, of which one workgroup owns `count`
/// consecutive indices from `first` (`Schedule::lane_tile`).
#[derive(Clone, Copy)]
pub(crate) struct LaneTile {
    pub(crate) axis: AxisId,
    pub(crate) first: VarId,
    pub(crate) count: u32,
}

/// A row tile: the first parallel axis, of which each subgroup owns
/// `per_subgroup` consecutive indices and the workgroup `subgroups` times as
/// many, from `first` (`Schedule::row_tile`, `Schedule::subgroups`).
#[derive(Clone, Copy)]
pub(crate) struct RowTile {
    pub(crate) axis: AxisId,
    pub(crate) first: VarId,
    pub(crate) per_subgroup: u32,
    pub(crate) subgroups: u32,
}

/// The points of the parallel space one subgroup accumulates: rows of the
/// first axis by columns of the second, one set of accumulators per point.
///
/// The two axes are not guarded alike, and the difference is the operand each
/// one indexes. A column past the extent would read the other operand past its
/// end, so every column but the first is guarded (`Stmt::InBounds`). A row is
/// read at a register **wrapped** into the axis - a row that exists - so its
/// accumulation needs no guard, and only its write has one.
pub(crate) struct PointTile<'a> {
    /// The first axis, and the register each row's reads are lowered at.
    pub(crate) rows: Option<(AxisId, &'a [VarId])>,
    /// The second axis, and one register per column.
    pub(crate) cols: Option<(AxisId, &'a [VarId])>,
    /// `accs[r][c]` accumulates at row `r`, column `c`.
    pub(crate) accs: &'a [Vec<Vec<Accum>>],
    /// `results[r][c]` is the results environment that point reads.
    pub(crate) results: &'a [Vec<HashMap<ValueId, VarId>>],
}

impl PointTile<'_> {
    pub(super) fn n_rows(&self) -> usize {
        self.accs.len()
    }

    pub(super) fn n_cols(&self) -> usize {
        self.accs[0].len()
    }

    pub(super) fn row_axis(&self) -> Option<AxisId> {
        self.rows.map(|(axis, _)| axis)
    }

    fn col_axis(&self) -> Option<AxisId> {
        self.cols.map(|(axis, _)| axis)
    }

    /// Binds the indices of point `(r, c)` and the results it reads.
    fn bind(&self, lo: &mut Lowerer, r: usize, c: usize) {
        if let Some((axis, regs)) = self.rows {
            lo.axis_vars.insert(axis, regs[r]);
        }
        if let Some((axis, regs)) = self.cols {
            lo.axis_vars.insert(axis, regs[c]);
        }
        lo.results_env = self.results[r][c].clone();
    }
}

/// One accumulator: its register, its operator, the value it accumulates and
/// the reduction it closes.
pub(crate) type Accum = (VarId, rir_core::ReduceOp, ValueId, ValueId);

/// The accumulations of one point, as `emit_points` asks for them: the point's
/// row, its column, and its accumulators.
pub(super) type EmitPoint<'f> =
    dyn FnMut(&mut Lowerer, usize, usize, &[Accum]) -> Result<(), LowerError> + 'f;

/// The accumulations of one level once per point of the tile.
///
/// The first column is lowered unguarded, row after row, and what each row
/// computed is kept for the points that can read it: what depends on neither
/// axis for every point, what depends on the row alone - the decoded weight,
/// the scale of its block - for that row's other columns, and what depends on
/// the column alone - the other operand - for that column's other rows. That
/// is the whole point: one read and one decode per row for the columns, and
/// one read of the other operand per column for the rows. Each further column
/// is guarded (`Stmt::InBounds`), since the last tile of an axis may be partial
/// and its reads must not leave the tensor; the first needs no guard because
/// the grid already returned past the axis, and no row does, because each row
/// reads a register wrapped into the axis.
pub(super) fn emit_points(
    lo: &mut Lowerer,
    tile: &PointTile,
    emit: &mut EmitPoint<'_>,
) -> Result<(), LowerError> {
    let k = lo.k;
    let (row_axis, col_axis) = (tile.row_axis(), tile.col_axis());
    let on = |v: &ValueId, ax: Option<AxisId>| ax.is_some_and(|a| depends_on_axis(k, *v, a));
    let merged = |sets: [&HashMap<ValueId, VarId>; 3]| -> HashMap<ValueId, VarId> {
        sets.into_iter()
            .flat_map(|s| s.iter().map(|(v, r)| (*v, *r)))
            .collect()
    };
    let mut base: HashMap<ValueId, VarId> = lo
        .env
        .iter()
        .filter(|(v, _)| !on(v, row_axis) && !on(v, col_axis))
        .map(|(v, r)| (*v, *r))
        .collect();
    let mut by_row: Vec<HashMap<ValueId, VarId>> = vec![HashMap::new(); tile.n_rows()];

    let mut by_col: HashMap<ValueId, VarId> = HashMap::new();
    for (r, row_env) in by_row.iter_mut().enumerate() {
        lo.env = merged([&base, row_env, &by_col]);
        tile.bind(lo, r, 0);
        emit(lo, r, 0, &tile.accs[r][0])?;
        for (v, reg) in &lo.env {
            match (on(v, row_axis), on(v, col_axis)) {
                (false, false) => {
                    base.insert(*v, *reg);
                }
                (true, false) => {
                    row_env.insert(*v, *reg);
                }
                (false, true) => {
                    by_col.insert(*v, *reg);
                }
                (true, true) => {}
            }
        }
    }
    for c in 1..tile.n_cols() {
        let (axis, regs) = tile
            .cols
            .expect("a tile with several columns has a column axis");
        let outer = lo.take_body();
        let mut by_col: HashMap<ValueId, VarId> = HashMap::new();
        for (r, row_env) in by_row.iter().enumerate() {
            lo.env = merged([&base, row_env, &by_col]);
            tile.bind(lo, r, c);
            emit(lo, r, c, &tile.accs[r][c])?;
            for (v, reg) in &lo.env {
                if on(v, col_axis) && !on(v, row_axis) {
                    by_col.insert(*v, *reg);
                }
            }
        }
        let guarded = lo.take_body();
        lo.body = outer;
        lo.body.push(Stmt::InBounds {
            bounds: vec![(regs[c], axis)],
            body: guarded,
        });
    }
    tile.bind(lo, 0, 0);
    lo.env = base;
    Ok(())
}

/// The accumulations of one level, in the current scope.
pub(crate) fn emit_accums(
    lo: &mut Lowerer,
    accs: &[(VarId, rir_core::ReduceOp, ValueId, ValueId)],
) -> Result<(), LowerError> {
    for (acc, rop, rin, _) in accs {
        let v = lo.lower_value(*rin)?;
        lo.body.push(Stmt::Accum {
            acc: *acc,
            op: *rop,
            value: v,
        });
    }
    Ok(())
}
