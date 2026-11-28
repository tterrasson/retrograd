//! The accumulator loop every reduction strategy replays: the traversal of
//! the reduced axis, the segment split of a quantized read, and the dense
//! reads a run can serve.

use rir_core::{AxisId, Kernel, Op, ValueId};

use crate::loop_ir::*;
use crate::lower::strategies::stage::{StageB, stage_b_tiles};
use crate::lower::{LowerError, Lowerer, QuantRead, SegmentHeader, SegmentPlan};

use super::graph::{depends_on_axis, reaches};
use super::groups::lower_groups;
use super::tile::{Accum, PointTile, emit_accums, emit_points};

/// How the reduced axis is walked by one invocation or one lane.
#[derive(Clone, Copy)]
pub(crate) enum Traversal {
    /// The whole axis, in order (`Serial`).
    Whole,
    /// Interleaved across lanes: lane `l` starts at `l` and steps by `lanes`.
    Lanes { lane: VarId, lanes: u32 },
}

/// Builds the accumulation loop of one reduction level - the traversal, and the
/// segment split when the plan gives one.
///
/// Segmented, the nest is
///
/// ```text
/// for seg = lane·span; seg < n; seg += lanes·span:   // one block header
///   blk, inb0, scale[, dmin, sub-scale]              // read once
///   for e in 0..span:                               // constant trip count
///     col = seg + e; acc += f(dequant(col), …)
/// ```
///
/// and unsegmented it is the loop it has always been. The two halves are the
/// **same** accumulation lowered around a different index register, so neither
/// is a transcription of the other - and the decoder is the same
/// `lower_dequant_header`/`lower_dequant_element` pair a direct read and a
/// staged tile go through, so no format formula is written twice.
///
/// `tile` is the points one subgroup accumulates; `None` is the one point the
/// enclosing scope already binds, accumulated into `accs`.
pub(crate) fn lower_accum_loop(
    lo: &mut Lowerer,
    plan: &SegmentPlan,
    inner_axis: AxisId,
    accs: &[Accum],
    traversal: Traversal,
    tile: Option<&PointTile>,
) -> Result<Vec<Stmt>, LowerError> {
    let single_accs = [vec![accs.to_vec()]];
    let single_results = [vec![lo.results_env.clone()]];
    let single = PointTile {
        rows: None,
        cols: None,
        accs: &single_accs,
        results: &single_results,
    };
    let tile = tile.unwrap_or(&single);

    let inner_name = lo.k.axes()[inner_axis.0 as usize].name.clone();
    // Only the reads *this* level accumulates. A header emitted for a read the
    // level does not use would be one load per segment nobody reads, and the
    // pruning pass of `crate::cse` drops dead computations, not dead accesses.
    let reads: Vec<QuantRead> = plan
        .reads
        .iter()
        .filter(|r| {
            accs.iter()
                .any(|(_, _, rin, _)| reaches(lo.k, *rin, r.value))
        })
        .cloned()
        .collect();
    let run = lo.reduce_run;
    let runs = if run > 1 {
        if plan.span <= 1 || reads.is_empty() {
            return Err(LowerError::ReduceRunUnsupported {
                why: "no segmented quantized read for the run to divide",
            });
        }
        if !plan.span.is_multiple_of(run) {
            return Err(LowerError::ReduceRunUnsupported {
                why: "the run does not divide the segment",
            });
        }
        let runs = run_reads(lo.k, inner_axis, accs);
        if runs.is_empty() {
            return Err(LowerError::ReduceRunUnsupported {
                why: "no dense operand is read along the reduced axis",
            });
        }
        runs
    } else {
        Vec::new()
    };
    if plan.span <= 1 || reads.is_empty() {
        if lo.stage.is_some() {
            return Err(LowerError::StageUnsupported {
                why: "a segmented quantized read is required: the staged tile is one round of \
                      the segment loop",
            });
        }
        let col = lo.new_var(&inner_name, VarKind::Idx);
        lo.axis_vars.insert(inner_axis, col);
        lo.begin_scope(true);
        emit_points(lo, tile, &mut |lo, _, _, accs| emit_accums(lo, accs))?;
        let body = lo.take_body();
        return Ok(vec![match traversal {
            Traversal::Whole => Stmt::For {
                var: col,
                axis: inner_axis,
                reverse: false,
                body,
            },
            Traversal::Lanes { lane, lanes } => Stmt::ForStrided {
                var: col,
                axis: inner_axis,
                start: lane,
                step: lanes,
                body,
            },
        }]);
    }

    let span = plan.span;
    if runs.is_empty() {
        return lower_segments(lo, span, &reads, inner_axis, traversal, tile, &[]);
    }
    // The run half and the element half, into the same accumulators, behind
    // one uniform test on the operands' contiguous stride.
    let unit = lower_segments(lo, span, &reads, inner_axis, traversal, tile, &runs)?;
    let strided = lower_segments(lo, span, &reads, inner_axis, traversal, tile, &[])?;
    let mut args = Vec::new();
    for rv in &runs {
        let Op::Read { tensor, .. } = &lo.k.ops()[rv.0 as usize] else {
            unreachable!("run_reads returns reads only");
        };
        let dense = (*tensor, Lowerer::elem_mem_type(lo.k, *tensor)?);
        if !args.contains(&dense) {
            args.push(dense);
        }
    }
    Ok(vec![Stmt::UnitStride {
        args,
        unit,
        strided,
    }])
}

/// The segment loop of one level: the block headers once per segment and per
/// row of the tile, then the element loop - or, given `runs`, a row tile or a
/// factored scale, the group loop.
fn lower_segments(
    lo: &mut Lowerer,
    span: u32,
    reads: &[QuantRead],
    inner_axis: AxisId,
    traversal: Traversal,
    tile: &PointTile,
    runs: &[ValueId],
) -> Result<Vec<Stmt>, LowerError> {
    let k = lo.k;
    let inner_name = k.axes()[inner_axis.0 as usize].name.clone();
    // The loop's starting index, computed before it: `lane · span`, so a lane's
    // segments are aligned on the span and its blocks are its own.
    let mut out = Vec::new();
    let start = match traversal {
        Traversal::Whole => None,
        Traversal::Lanes { lane, .. } => {
            let v = lo.new_var("seg_start", VarKind::Idx);
            out.push(Stmt::Compute(Inst {
                dst: v,
                expr: LExpr::IMulC(lane, span),
            }));
            Some(v)
        }
    };

    let seg = lo.new_var(&format!("{inner_name}_seg"), VarKind::Idx);
    lo.begin_scope(true);
    // The reduced axis is *not* bound in the segment scope: nothing outside the
    // element loop may read it, and leaving it unbound is what makes an index
    // that depends on it fail loudly instead of silently taking the segment's
    // first element.
    lo.axis_vars.remove(&inner_axis);
    // Under `stage_b` the loop variable is the **round's** base on the reduced
    // axis and the segment loop becomes a round loop around a staged tile: each
    // lane accumulates at `round + lane·span + e`, so the body is built at that
    // register rather than at the loop variable's.
    let stage = lo.stage.clone();
    let seg_body = match (&stage, traversal, start) {
        (Some(_), Traversal::Lanes { .. }, Some(_)) => lo.new_var("seg_lane", VarKind::Idx),
        (Some(_), _, _) => {
            return Err(LowerError::StageUnsupported {
                why: "lane traversal required: one round is split across the workgroup's lanes",
            });
        }
        (None, _, _) => seg,
    };
    // One header per read and per row of the tile - the block of a weight row
    // is its own - except for a read the row does not move, whose header the
    // first row already holds.
    let row_axis = tile.row_axis();
    let moves = |read: &QuantRead| row_axis.is_some_and(|ax| depends_on_axis(k, read.value, ax));
    let mut heads: Vec<Vec<SegmentHeader>> = Vec::with_capacity(tile.n_rows());
    for r in 0..tile.n_rows() {
        if let Some((axis, regs)) = tile.rows {
            lo.env.retain(|v, _| !depends_on_axis(k, *v, axis));
            lo.axis_vars.insert(axis, regs[r]);
        }
        let mut row = Vec::with_capacity(reads.len());
        for (i, read) in reads.iter().enumerate() {
            if r > 0 && !moves(read) {
                row.push(heads[0][i].clone());
                continue;
            }
            let be = read.format.desc().block_elements;
            let block = lo.emit("blk", VarKind::Idx, LExpr::IDivC(seg_body, be));
            let inb0 = lo.emit("inb0", VarKind::Idx, LExpr::IModC(seg_body, be));
            // Slot 0 of the index list is the block, which the header addresses
            // itself; the outer indices are ordinary registers of this scope.
            let mut idx_vars = vec![block];
            for &iv in read.idx.iter().skip(1) {
                idx_vars.push(lo.lower_value(iv)?);
            }
            let (base, header) = lo.lower_dequant_header(
                read.arg,
                &idx_vars,
                block,
                Some((inb0, span)),
                read.format,
            )?;
            row.push(SegmentHeader {
                read: read.clone(),
                base,
                header,
                inb0,
            });
        }
        heads.push(row);
    }
    let mut body = lo.take_body();

    if !runs.is_empty() || tile.rows.is_some() || lo.factor_scales {
        let run = if runs.is_empty() { 1 } else { lo.reduce_run };
        body.extend(lower_groups(
            lo,
            &heads,
            runs,
            seg_body,
            span,
            run,
            inner_axis,
            tile,
            stage.as_ref().map(|st| (st, seg)),
        )?);
        out.push(round_loop(
            lo,
            stage.as_ref(),
            traversal,
            start,
            seg,
            seg_body,
            inner_axis,
            span,
            body,
        )?);
        return Ok(out);
    }

    let elem = lo.new_var(&format!("{inner_name}_e"), VarKind::Idx);
    lo.begin_scope(true);
    let col = lo.emit(&inner_name, VarKind::Idx, LExpr::IAdd(seg_body, elem));
    lo.axis_vars.insert(inner_axis, col);
    for head in &heads[0] {
        let inb = lo.emit("inb", VarKind::Idx, LExpr::IAdd(head.inb0, elem));
        let value = lo.lower_dequant_element(
            head.read.arg,
            head.read.format,
            &head.base,
            &head.header,
            inb,
        )?;
        // Seeding the memo is what makes the rest of the body the *same*
        // expression the unsegmented lowering builds - the same trick the tiled
        // contraction uses for a staged read.
        lo.env.insert(head.read.value, value);
    }
    emit_points(lo, tile, &mut |lo, _, _, accs| emit_accums(lo, accs))?;
    let inner_body = lo.take_body();
    body.push(Stmt::ForConst {
        var: elem,
        count: span,
        body: inner_body,
    });

    out.push(round_loop(
        lo,
        stage.as_ref(),
        traversal,
        start,
        seg,
        seg_body,
        inner_axis,
        span,
        body,
    )?);
    Ok(out)
}

/// The loop over a lane's (or the invocation's) segments, or - under
/// `stage_b` - the loop over the workgroup's **rounds**: the loop variable
/// becomes the round's base on the reduced axis, the shared operand's tile is
/// loaded by the whole workgroup between two barriers, and the body runs per
/// lane at `round + lane·span`, held back by the round's own bound.
#[expect(clippy::too_many_arguments)]
fn round_loop(
    lo: &mut Lowerer,
    stage: Option<&StageB>,
    traversal: Traversal,
    start: Option<VarId>,
    seg: VarId,
    seg_body: VarId,
    inner_axis: AxisId,
    span: u32,
    body: Vec<Stmt>,
) -> Result<Stmt, LowerError> {
    let Some(st) = stage else {
        return Ok(segment_loop(traversal, start, seg, inner_axis, span, body));
    };
    let step = match traversal {
        Traversal::Lanes { lanes, .. } => lanes * span,
        Traversal::Whole => {
            return Err(LowerError::StageUnsupported {
                why: "lane traversal required: one round is split across the workgroup's lanes",
            });
        }
    };
    let tiles = stage_b_tiles(st, lo, inner_axis, seg)?;
    // The per-lane segment base is computed before the round's bound is
    // tested: `round + lane·span` is what the guard compares with the extent,
    // so the compute may not sit inside the guard it feeds.
    let start = start.expect("lane traversal carries a start");
    Ok(Stmt::ForTiled {
        var: seg,
        axis: inner_axis,
        step,
        body: vec![Stmt::StageTiles {
            tiles,
            threads: st.threads,
            body: vec![
                Stmt::Compute(Inst {
                    dst: seg_body,
                    expr: LExpr::IAdd(seg, start),
                }),
                Stmt::InBounds {
                    bounds: vec![(seg_body, inner_axis)],
                    body,
                },
            ],
        }],
    })
}

/// The loop over a lane's (or the invocation's) segments.
fn segment_loop(
    traversal: Traversal,
    start: Option<VarId>,
    seg: VarId,
    inner_axis: AxisId,
    span: u32,
    body: Vec<Stmt>,
) -> Stmt {
    match (traversal, start) {
        // `ForTiled` is the strided-from-zero loop the whole-axis traversal
        // needs, and it is already the one the tiled contraction walks its
        // rounds with: `seg = 0; seg < n; seg += span`.
        (Traversal::Whole, _) => Stmt::ForTiled {
            var: seg,
            axis: inner_axis,
            step: span,
            body,
        },
        (Traversal::Lanes { lanes, .. }, Some(start)) => Stmt::ForStrided {
            var: seg,
            axis: inner_axis,
            start,
            step: lanes * span,
            body,
        },
        (Traversal::Lanes { .. }, None) => unreachable!("lane traversal without a start"),
    }
}

/// The dense reads of a level that a run can serve: an F32 or F16 operand
/// whose first index *is* the reduced axis and whose other indices do not
/// move with it, so element `c` of the run is `c` strides along dimension 0.
///
/// Anything else the level reads along the reduced axis is still read element
/// by element, which is correct and only slower.
pub(super) fn run_reads(k: &Kernel, inner_axis: AxisId, accs: &[Accum]) -> Vec<ValueId> {
    let rins: Vec<ValueId> = accs.iter().map(|&(_, _, rin, _)| rin).collect();
    dense_axis_reads(k, inner_axis, &rins)
}

/// The dense reads reachable from `rins` whose first index is the reduced
/// axis, whatever serves them: a run when the operand is contiguous, the
/// staged tile under `Schedule::stage_b`.
pub(crate) fn dense_axis_reads(k: &Kernel, inner_axis: AxisId, rins: &[ValueId]) -> Vec<ValueId> {
    k.ops()
        .iter()
        .enumerate()
        .filter_map(|(i, op)| {
            let v = ValueId(i as u32);
            let Op::Read { tensor, idx } = op else {
                return None;
            };
            let dense = matches!(
                k.args()[tensor.0 as usize].ty.dtype,
                rir_core::DType::F32 | rir_core::DType::F16
            );
            let first_is_axis = idx
                .first()
                .is_some_and(|i| matches!(k.ops()[i.0 as usize], Op::Index(a) if a == inner_axis));
            let rest_fixed = idx
                .iter()
                .skip(1)
                .all(|i| !depends_on_axis(k, *i, inner_axis));
            let read_here = rins.iter().any(|rin| reaches(k, *rin, v));
            (dense && first_is_axis && rest_fixed && read_here).then_some(v)
        })
        .collect()
}
