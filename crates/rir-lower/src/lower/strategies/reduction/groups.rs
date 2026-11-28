//! The group loop of a segmented accumulation: elements in runs of `run`,
//! with the block scale factored out of the sum when the schedule asks for
//! it, and the staged shared operand read from its tile.

use std::collections::HashMap;

use rir_core::{AxisId, Kernel, Op, ValueId};

use crate::loop_ir::*;
use crate::lower::strategies::stage::{StageB, StagedRead};
use crate::lower::{LowerError, Lowerer, SegmentHeader};

use super::accum::run_reads;
use super::graph::{depends_on_axis, reaches};
use super::tile::{Accum, PointTile, emit_accums, emit_points};

/// An accumulation whose block scale leaves the sum (`Schedule::factor_scales`):
/// the read it multiplies, what multiplies it, and the two partial sums one
/// segment accumulates before the scale is applied once.
#[derive(Clone, Copy)]
struct Factored {
    /// Index of the read among the segment's heads.
    head: usize,
    /// The other factor of the product.
    other: ValueId,
    /// `Σ q · other` over the segment.
    pq: VarId,
    /// `Σ other` over the segment, when the format has an offset to apply;
    /// shared by every row of a column when `other` does not depend on the
    /// row, and accumulated then by the first row alone.
    py: Option<(VarId, bool)>,
}

/// The read and the other factor of an accumulation `acc += dequant(a) · y`,
/// when it has that shape: a sum whose input is a product of one of the
/// segment's quantized reads and a value that does not read it.
fn factorable(k: &Kernel, heads: &[SegmentHeader], acc: &Accum) -> Option<(usize, ValueId)> {
    let (_, op, rin, _) = *acc;
    if op != rir_core::ReduceOp::Sum {
        return None;
    }
    let Op::Mul(x, y) = k.ops()[rin.0 as usize] else {
        return None;
    };
    heads.iter().enumerate().find_map(|(h, head)| {
        let q = head.read.value;
        if x == q && !reaches(k, y, q) {
            Some((h, y))
        } else if y == q && !reaches(k, x, q) {
            Some((h, x))
        } else {
            None
        }
    })
}

/// The element loop of a segment, in groups of `run` elements, for every point
/// of the tile.
///
/// ```text
/// [per point, factored: pq = 0; py = 0]
/// for g in 0..span/run:                         // constant trip count
///   col_c = seg + g·run + c                       for c in 0..run
///   per row: w = payload run of a at inb0+g·run   // one access
///   per column:
///     x_0..x_{run-1} = run of x at col_0          // one access, every row
///     per row: acc += f(w_c, x_c, …)   or   pq += q_c·x_c; py += x_c
/// [per point, factored: acc += s·pq − m·py]
/// ```
///
/// Each accumulator that is not factored still receives its terms in column
/// order, one per element, so its sum is the one the element loop computes;
/// what changes is that a dense operand is read once per run and per column
/// for every row, and the quantized payload once per run and per row when its
/// plan makes the run's bytes consecutive. With `run` one, every operand is
/// read element by element - the strided half of a run lowering, or a tile
/// with no run at all.
///
/// A factored accumulator receives one term per segment instead: the scale
/// and the offset of a block are the same for every element of a segment
/// that stays inside one sub-block, so `Σ (s·q − m)·x` is `s·Σ q·x − m·Σ x`,
/// summed in the segment's order and added once.
#[expect(clippy::too_many_arguments)]
pub(super) fn lower_groups(
    lo: &mut Lowerer,
    heads: &[Vec<SegmentHeader>],
    runs: &[ValueId],
    seg: VarId,
    span: u32,
    run: u32,
    inner_axis: AxisId,
    tile: &PointTile,
    stage: Option<(&StageB, VarId)>,
) -> Result<Vec<Stmt>, LowerError> {
    let k = lo.k;
    let inner_name = k.axes()[inner_axis.0 as usize].name.clone();
    let (n_rows, n_cols) = (tile.n_rows(), tile.n_cols());
    let row_axis = tile.row_axis();
    let moves = |v: ValueId| row_axis.is_some_and(|ax| depends_on_axis(k, v, ax));

    // ---- once per segment: the scale and the offset each factored read
    // shares across the segment, and the partial sums, cleared.
    lo.begin_scope(true);
    let mut affine = Vec::with_capacity(n_rows);
    for row in heads {
        let mut per_head = Vec::with_capacity(row.len());
        for head in row {
            per_head.push(if lo.factor_scales {
                lo.lower_segment_affine(head.read.format, &head.header)?
            } else {
                None
            });
        }
        affine.push(per_head);
    }
    let mut factored: Vec<Vec<Vec<Option<Factored>>>> = vec![vec![Vec::new(); n_cols]; n_rows];
    let mut shared_py: HashMap<(usize, usize), VarId> = HashMap::new();
    for (r, per_row) in factored.iter_mut().enumerate() {
        for (c, per_point) in per_row.iter_mut().enumerate() {
            for (i, acc) in tile.accs[r][c].iter().enumerate() {
                let plan = factorable(k, &heads[r], acc)
                    .and_then(|(h, other)| affine[r][h].map(|aff| (h, other, aff)));
                let Some((head, other, aff)) = plan else {
                    per_point.push(None);
                    continue;
                };
                let pq = lo.new_var("pq", VarKind::F32);
                lo.body.push(Stmt::InitAcc {
                    acc: pq,
                    op: rir_core::ReduceOp::Sum,
                });
                let py = match aff.offset {
                    None => None,
                    Some(_) if !moves(other) => {
                        let owner = !shared_py.contains_key(&(c, i));
                        let py = *shared_py.entry((c, i)).or_insert_with(|| {
                            let py = lo.new_var("py", VarKind::F32);
                            lo.body.push(Stmt::InitAcc {
                                acc: py,
                                op: rir_core::ReduceOp::Sum,
                            });
                            py
                        });
                        Some((py, owner))
                    }
                    Some(_) => {
                        let py = lo.new_var("py", VarKind::F32);
                        lo.body.push(Stmt::InitAcc {
                            acc: py,
                            op: rir_core::ReduceOp::Sum,
                        });
                        Some((py, true))
                    }
                };
                per_point.push(Some(Factored {
                    head,
                    other,
                    pq,
                    py,
                }));
            }
        }
    }
    let mut out = lo.take_body();

    // ---- the group loop.
    let group = lo.new_var(&format!("{inner_name}_g"), VarKind::Idx);
    lo.begin_scope(true);
    let e0 = if run > 1 {
        lo.emit("e0", VarKind::Idx, LExpr::IMulC(group, run))
    } else {
        group
    };
    // The quantized payloads of the whole run in one access each, per row, when
    // the format's plans make the run's bytes consecutive (see
    // `lower_payload_run`); the decoded weights then do not depend on the
    // column and are shared by every column below.
    let mut payloads: Vec<Vec<Option<Vec<VarId>>>> = Vec::with_capacity(n_rows);
    for (r, row) in heads.iter().enumerate() {
        let mut per_head = Vec::with_capacity(row.len());
        for (h, head) in row.iter().enumerate() {
            if r > 0 && !moves(head.read.value) {
                per_head.push(payloads[0][h].clone());
                continue;
            }
            per_head.push(if run > 1 {
                let inb_first = lo.emit("inb0r", VarKind::Idx, LExpr::IAdd(head.inb0, e0));
                lo.lower_payload_run(head.read.arg, head.read.format, &head.base, inb_first, run)?
            } else {
                None
            });
        }
        payloads.push(per_head);
    }
    // Per element: its column, and per row and read its payload term and its
    // decoded weight. A factored accumulation reads the term, any other the
    // weight; the one nobody reads is pruned.
    let mut cols = Vec::with_capacity(run as usize);
    let mut terms: Vec<Vec<Vec<VarId>>> = vec![vec![Vec::new(); heads[0].len()]; n_rows];
    let mut values: Vec<Vec<Vec<VarId>>> = vec![vec![Vec::new(); heads[0].len()]; n_rows];
    for c in 0..run {
        let elem = if c == 0 {
            e0
        } else {
            lo.emit("e", VarKind::Idx, LExpr::IAddC(e0, c))
        };
        cols.push(lo.emit(&inner_name, VarKind::Idx, LExpr::IAdd(seg, elem)));
        for r in 0..n_rows {
            for (h, head) in heads[r].iter().enumerate() {
                if r > 0 && !moves(head.read.value) {
                    let (t, v) = (terms[0][h][c as usize], values[0][h][c as usize]);
                    terms[r][h].push(t);
                    values[r][h].push(v);
                    continue;
                }
                let inb = lo.emit("inb", VarKind::Idx, LExpr::IAdd(head.inb0, elem));
                let q = match &payloads[r][h] {
                    Some(qterms) => qterms[c as usize],
                    None => lo.lower_payload(head.read.arg, head.read.format, &head.base, inb)?,
                };
                let value = lo.lower_scale_apply(
                    head.read.arg,
                    head.read.format,
                    &head.base,
                    &head.header,
                    inb,
                    q,
                )?;
                terms[r][h].push(q);
                values[r][h].push(value);
            }
        }
    }
    // A strided dense operand still shares its scalar reads between rows.
    // Only the access width differs from the unit-stride branch.
    let scalar_reads;
    let cached_reads = if runs.is_empty() {
        scalar_reads = run_reads(k, inner_axis, &tile.accs[0][0]);
        scalar_reads.as_slice()
    } else {
        runs
    };
    let ctx = GroupCtx {
        inner_axis,
        row_axis,
        cols,
        heads,
        terms,
        values,
        runs: cached_reads,
        vector_reads: !runs.is_empty(),
        factored: &factored,
        stage: stage.map(|(st, tour)| StageCtx {
            round: st.round,
            tour,
            reads: st.reads.clone(),
        }),
    };
    let mut loaded: HashMap<(usize, usize, ValueId), Vec<VarId>> = HashMap::new();
    emit_points(lo, tile, &mut |lo, r, c, accs| {
        emit_group_point(lo, &ctx, &mut loaded, r, c, accs)
    })?;
    let body = lo.take_body();
    out.push(Stmt::ForConst {
        var: group,
        count: span / run,
        body,
    });

    // ---- once per segment: the factored sums, scaled and added.
    lo.begin_scope(true);
    for (r, per_row) in factored.iter().enumerate() {
        for (c, per_point) in per_row.iter().enumerate() {
            for (acc, f) in tile.accs[r][c].iter().zip(per_point) {
                let Some(f) = f else { continue };
                let aff = affine[r][f.head].expect("a factored read has an affine header");
                let scaled = lo.emit("t", VarKind::F32, LExpr::Mul(aff.scale, f.pq));
                let term = match (aff.offset, f.py) {
                    (Some(off), Some((py, _))) => {
                        let shift = lo.emit("t", VarKind::F32, LExpr::Mul(off.value, py));
                        let expr = if off.subtract {
                            LExpr::Sub(scaled, shift)
                        } else {
                            LExpr::Add(scaled, shift)
                        };
                        lo.emit("t", VarKind::F32, expr)
                    }
                    _ => scaled,
                };
                lo.body.push(Stmt::Accum {
                    acc: acc.0,
                    op: acc.1,
                    value: term,
                });
            }
        }
    }
    out.extend(lo.take_body());
    Ok(out)
}

/// What one group loop resolved before its accumulations: the column of every
/// element, the payload term and the decoded weight of every element per row
/// and read, the dense reads to serve in runs, and the factored accumulations.
struct GroupCtx<'a> {
    inner_axis: AxisId,
    row_axis: Option<AxisId>,
    cols: Vec<VarId>,
    heads: &'a [Vec<SegmentHeader>],
    /// `terms[r][h][c]`: the payload term the scale multiplies.
    terms: Vec<Vec<Vec<VarId>>>,
    /// `values[r][h][c]`: the decoded weight.
    values: Vec<Vec<Vec<VarId>>>,
    runs: &'a [ValueId],
    vector_reads: bool,
    factored: &'a [Vec<Vec<Option<Factored>>>],
    /// The staged shared operand, when `Schedule::stage_b` is on: its reads are
    /// served from the tile instead of the buffer.
    stage: Option<StageCtx>,
}

/// The staged tile as the group loop reads it: the round's width (the tile's
/// row stride), the round loop's variable, and the reads with their arrays.
struct StageCtx {
    round: u32,
    tour: VarId,
    reads: Vec<StagedRead>,
}

impl StageCtx {
    /// The tile array serving `rv`, when the read is staged.
    fn tile_of(&self, rv: ValueId) -> Option<VarId> {
        self.reads.iter().find(|r| r.value == rv).map(|r| r.tile)
    }

    /// Reads `rv` from the staged tile at column `col` of the round `tour`:
    /// the tile's element `(point, col - tour)` is `point · round + col - tour`.
    fn load(
        &self,
        lo: &mut Lowerer,
        rv: ValueId,
        point: usize,
        col: VarId,
    ) -> Result<VarId, LowerError> {
        let tile = self.tile_of(rv).expect("load is called for a staged read");
        let off = lo.emit("boff", VarKind::Idx, LExpr::ISub(col, self.tour));
        let at = lo.emit(
            "bat",
            VarKind::Idx,
            LExpr::IAddC(off, point as u32 * self.round),
        );
        let dst = lo.new_var("t", VarKind::F32);
        lo.body.push(Stmt::LoadShared {
            dst,
            array: tile,
            index: at,
            width: 1,
        });
        Ok(dst)
    }
}

/// One point's accumulations over a group: the runs read at the group's first
/// column - once per column, and per row only when the run reads the row -
/// then the level once per element, each seeing its own column, weight and run
/// element.
///
/// Every value that depends on the reduced axis is dropped from the memo
/// between elements, or element `c` would reuse a register computed at `c - 1`.
fn emit_group_point(
    lo: &mut Lowerer,
    ctx: &GroupCtx,
    loaded: &mut HashMap<(usize, usize, ValueId), Vec<VarId>>,
    r: usize,
    c: usize,
    accs: &[Accum],
) -> Result<(), LowerError> {
    let k = lo.k;
    let inner = ctx.inner_axis;
    let keep = |env: &HashMap<ValueId, VarId>| -> HashMap<ValueId, VarId> {
        env.iter()
            .filter(|(v, _)| !depends_on_axis(k, **v, inner))
            .map(|(v, r)| (*v, *r))
            .collect()
    };
    lo.env = keep(&lo.env);
    lo.axis_vars.insert(inner, ctx.cols[0]);
    let mut run_regs = Vec::with_capacity(ctx.runs.len());
    for &rv in ctx.runs {
        let row_key = if ctx.row_axis.is_some_and(|ax| depends_on_axis(k, rv, ax)) {
            r
        } else {
            0
        };
        if let Some(regs) = loaded.get(&(c, row_key, rv)) {
            run_regs.push(regs.clone());
            continue;
        }
        if !ctx.vector_reads {
            let mut regs = Vec::with_capacity(ctx.cols.len());
            for &col in &ctx.cols {
                lo.env = keep(&lo.env);
                lo.axis_vars.insert(inner, col);
                // A staged read comes from the tile, not from the buffer.
                let reg = match &ctx.stage {
                    Some(st) if st.tile_of(rv).is_some() => st.load(lo, rv, c, col)?,
                    _ => lo.lower_value(rv)?,
                };
                regs.push(reg);
            }
            lo.env = keep(&lo.env);
            loaded.insert((c, row_key, rv), regs.clone());
            run_regs.push(regs);
            continue;
        }
        // A staged read is served from the tile: one shared load per element
        // of the run, at the column the element walks.
        if let Some(st) = &ctx.stage
            && st.tile_of(rv).is_some()
        {
            let mut regs = Vec::with_capacity(ctx.cols.len());
            for &col in &ctx.cols {
                regs.push(st.load(lo, rv, c, col)?);
            }
            loaded.insert((c, row_key, rv), regs.clone());
            run_regs.push(regs);
            continue;
        }
        let Op::Read { tensor, idx } = k.ops()[rv.0 as usize].clone() else {
            unreachable!("run_reads returns reads only");
        };
        let idx_vars = match lo.linear {
            Some(_) => Vec::new(),
            None => lo.lower_idx(&idx)?,
        };
        let dsts: Vec<VarId> = (0..ctx.cols.len())
            .map(|_| lo.new_var("t", VarKind::F32))
            .collect();
        lo.body.push(Stmt::LoadRun {
            dsts: dsts.clone(),
            arg: tensor,
            ty: Lowerer::elem_mem_type(k, tensor)?,
            addr: lo.dense_addr(tensor, &idx_vars),
        });
        loaded.insert((c, row_key, rv), dsts.clone());
        run_regs.push(dsts);
    }
    let base = keep(&lo.env);
    for (e, &col) in ctx.cols.iter().enumerate() {
        lo.env = base.clone();
        lo.axis_vars.insert(inner, col);
        for (h, head) in ctx.heads[r].iter().enumerate() {
            lo.env.insert(head.read.value, ctx.values[r][h][e]);
        }
        for (v, regs) in ctx.runs.iter().zip(&run_regs) {
            lo.env.insert(*v, regs[e]);
        }
        for (acc, f) in accs.iter().zip(&ctx.factored[r][c]) {
            let Some(f) = f else {
                emit_accums(lo, std::slice::from_ref(acc))?;
                continue;
            };
            let other = lo.lower_value(f.other)?;
            let term = lo.emit(
                "t",
                VarKind::F32,
                LExpr::Mul(ctx.terms[r][f.head][e], other),
            );
            lo.body.push(Stmt::Accum {
                acc: f.pq,
                op: rir_core::ReduceOp::Sum,
                value: term,
            });
            if let Some((py, true)) = f.py {
                lo.body.push(Stmt::Accum {
                    acc: py,
                    op: rir_core::ReduceOp::Sum,
                    value: other,
                });
            }
        }
    }
    lo.env = keep(&lo.env);
    Ok(())
}
