//! The lane strategy: one accumulator per point of the lane/row tile per
//! dependency level, closed by the collectives of the chosen reduction
//! topology, with the writes of the parallel axes on lane zero.

use std::collections::HashMap;

use rir_core::ValueId;

use crate::loop_ir::*;
use crate::lower::strategies::stage::{StageB, StagedRead};
use crate::lower::{Analysis, LowerError, Lowerer, lower_writes, plan_segments};
use crate::schedule::{ReductionStrategy, SUBGROUP_LANES};

use super::accum::{Traversal, dense_axis_reads, lower_accum_loop};
use super::graph::depends_on_axis;
use super::levels::reduce_levels;
use super::tile::{Accum, LaneTile, PointTile, RowTile};

pub(crate) fn lower_lanes(
    lo: &mut Lowerer,
    a: &Analysis,
    lanes: u32,
    strategy: ReductionStrategy,
    tile: Option<LaneTile>,
    rows: Option<RowTile>,
) -> Result<Vec<Stmt>, LowerError> {
    // The hierarchical tree's second parameter, decided once here rather than at
    // every use: `SUBGROUP_LANES` is the width the whole crate already assumes
    // for a lane collective, and `lower` has checked the lane count against it
    // before this function is reached.
    let subgroup = (strategy == ReductionStrategy::HierarchicalTree).then_some(SUBGROUP_LANES);
    let mut lane_body = Vec::new();
    let inner_axis = a.inner_axis.expect("lanes: inner axis required");
    let inner_name = lo.k.axes()[inner_axis.0 as usize].name.clone();
    let lane_var = lo.new_var("lane", VarKind::Idx);

    // Under a lane tile, one index register per tiled index - the first is the
    // grid's own - and one results environment per index, which the levels
    // below fill and the writes read.
    let tile_idx: Vec<VarId> = match tile {
        None => Vec::new(),
        Some(t) => {
            let mut idx = vec![t.first];
            for r in 1..t.count {
                let v = lo.new_var(
                    &format!("{}{r}", lo.k.axes()[t.axis.0 as usize].name),
                    VarKind::Idx,
                );
                lane_body.push(Stmt::Compute(Inst {
                    dst: v,
                    expr: LExpr::IAddC(t.first, r),
                }));
                idx.push(v);
            }
            idx
        }
    };

    // Under a row tile, the subgroup's index when the workgroup holds several,
    // then one register per row the subgroup owns and the one its reads use:
    // the same index wrapped into the axis, so a row past the extent reads a
    // row that exists and only its write is held back. The grid's own index
    // is in range by construction and is read as it is.
    let sg_var = rows
        .filter(|t| t.subgroups > 1)
        .map(|_| lo.new_var("sg", VarKind::Idx));
    let mut row_idx: Vec<VarId> = Vec::new();
    let mut row_reads: Vec<VarId> = Vec::new();
    if let Some(t) = rows {
        let axis_name = lo.k.axes()[t.axis.0 as usize].name.clone();
        let first = match sg_var {
            Some(sg) => {
                let off = lo.new_var(&format!("{axis_name}_sg"), VarKind::Idx);
                lane_body.push(Stmt::Compute(Inst {
                    dst: off,
                    expr: LExpr::IMulC(sg, t.per_subgroup),
                }));
                let first = lo.new_var(&format!("{axis_name}_first"), VarKind::Idx);
                lane_body.push(Stmt::Compute(Inst {
                    dst: first,
                    expr: LExpr::IAdd(t.first, off),
                }));
                first
            }
            None => t.first,
        };
        for r in 0..t.per_subgroup {
            let idx = if r == 0 {
                first
            } else {
                let v = lo.new_var(&format!("{axis_name}{r}"), VarKind::Idx);
                lane_body.push(Stmt::Compute(Inst {
                    dst: v,
                    expr: LExpr::IAddC(first, r),
                }));
                v
            };
            let read = if sg_var.is_none() && r == 0 {
                idx
            } else {
                let v = lo.new_var(&format!("{axis_name}_rd"), VarKind::Idx);
                lane_body.push(Stmt::Compute(Inst {
                    dst: v,
                    expr: LExpr::IModAxis {
                        var: idx,
                        axis: t.axis,
                    },
                }));
                v
            };
            row_idx.push(idx);
            row_reads.push(read);
        }
    }
    // Whether the write of row `r` needs its bound: every row but the grid's
    // own index.
    let row_guarded = |r: usize| rows.is_some() && (sg_var.is_some() || r > 0);
    let n_rows = row_idx.len().max(1);
    let n_cols = tile_idx.len().max(1);
    let mut results: Vec<Vec<HashMap<ValueId, VarId>>> =
        vec![vec![lo.results_env.clone(); n_cols]; n_rows];

    if !a.reduces.is_empty() {
        let plan = plan_segments(lo.k, inner_axis, lo.segment)?;
        // A quantized read whose position moves with the tiled axis would have
        // its block header decoded once, at the first index, and reused at the
        // others. Nothing tiled reads one; refusing it is what keeps that true.
        // The row tile decodes one header per row, so it has no such rule.
        if let Some(t) = tile
            && plan
                .reads
                .iter()
                .any(|r| depends_on_axis(lo.k, r.value, t.axis))
        {
            return Err(LowerError::LaneTileUnsupported {
                why: "a quantized read depends on the tiled axis",
            });
        }
        // The staged shared operand: one tile of `lane_tile` columns by
        // `lanes · span` reduced elements per round, loaded once by the whole
        // workgroup and read by every subgroup for its own rows. One array per
        // dense read along the reduced axis, declared in `LoopKernel::shared`.
        if lo.stage_b {
            let Some(t) = tile else {
                return Err(LowerError::StageUnsupported {
                    why: "a lane tile is required: the staged tile is one column per tile index",
                });
            };
            let rins: Vec<ValueId> = a.reduces.iter().map(|&(_, _, rin)| rin).collect();
            // A tile is shared by every row and subgroup in the workgroup.
            // Row-dependent reads must keep their per-row global loads: using
            // a row register in the cooperative loader would mix different
            // rows in one shared array.
            let reads: Vec<_> = dense_axis_reads(lo.k, inner_axis, &rins)
                .into_iter()
                .filter(|&rv| rows.is_none_or(|r| !depends_on_axis(lo.k, rv, r.axis)))
                .collect();
            if reads.is_empty() {
                return Err(LowerError::StageUnsupported {
                    why: "no row-independent dense operand is read along the reduced axis: nothing to stage",
                });
            }
            let threads = lanes * rows.map_or(1, |t| t.subgroups);
            let mut staged = Vec::with_capacity(reads.len());
            for rv in reads {
                let tile_var = lo.new_var("tile_b", VarKind::Idx);
                lo.shared.push((tile_var, lanes * plan.span * t.count));
                staged.push(StagedRead {
                    value: rv,
                    tile: tile_var,
                });
            }
            lo.stage = Some(StageB {
                threads,
                round: lanes * plan.span,
                cols: t.count,
                cols_first: t.first,
                col_axis: t.axis,
                reads: staged,
            });
        }
        // Use the same dependency **levels** as the sequential path. Each
        // level is a strided loop followed by its collectives; because
        // `subgroupAdd` broadcasts, the next level sees each result in every
        // lane.
        for group in reduce_levels(lo.k, &a.reduces).values() {
            // The first point's accumulators, then every other point's, row by
            // row - the order the registers have always been numbered in.
            let mut accs: Vec<Vec<Vec<Accum>>> = vec![vec![Vec::new(); n_cols]; n_rows];
            for (r, per_row) in accs.iter_mut().enumerate() {
                for (c, per_point) in per_row.iter_mut().enumerate() {
                    for (rv, rop, rin) in group {
                        let name = match (r, c, rows) {
                            (0, 0, _) => format!("acc{}", rv.0),
                            (_, _, None) => format!("acc{}_{c}", rv.0),
                            (_, _, Some(_)) => format!("acc{}_{r}_{c}", rv.0),
                        };
                        let acc = lo.new_var(&name, VarKind::F32);
                        lane_body.push(Stmt::InitAcc { acc, op: *rop });
                        per_point.push((acc, *rop, *rin, *rv));
                    }
                }
            }
            let points = PointTile {
                rows: rows.map(|t| (t.axis, row_reads.as_slice())),
                cols: tile.map(|t| (t.axis, tile_idx.as_slice())),
                accs: &accs,
                results: &results,
            };

            // Results from earlier levels are visible. Referring to a level
            // not yet computed yields `NestedReduce` through an environment
            // lookup miss.
            lane_body.extend(lower_accum_loop(
                lo,
                &plan,
                inner_axis,
                &accs[0][0],
                Traversal::Lanes {
                    lane: lane_var,
                    lanes,
                },
                Some(&points),
            )?);

            // The collectives of one level, together. `SubgroupTree` reduces
            // through a subgroup instruction and has no barrier to share, so it
            // keeps one statement per accumulator; `SharedTree` expands a tree
            // in shared memory, and grouping is what makes its levels - and its
            // barriers - serve every accumulator at once.
            let mut reds = Vec::new();
            for r in 0..n_rows {
                for c in 0..n_cols {
                    for (acc, rop, _, rv) in &accs[r][c] {
                        let red = lo.new_var(&format!("red{}", rv.0), VarKind::F32);
                        match strategy {
                            ReductionStrategy::SubgroupTree => lane_body.push(Stmt::LaneReduce {
                                op: *rop,
                                src: *acc,
                                dst: red,
                            }),
                            ReductionStrategy::SharedTree | ReductionStrategy::HierarchicalTree => {
                                // One array per accumulator, even grouped: what
                                // the group shares is the barriers, not the
                                // storage.
                                //
                                // Its length is the lane count for the flat
                                // tree, whose first level reads every lane's
                                // slot, and the *subgroup count* for the
                                // hierarchical one, which never stores more
                                // than one total per subgroup. 256 lanes are
                                // 1 KiB of threadgroup storage per accumulator
                                // against 32 bytes.
                                lo.shared.push((red, subgroup.map_or(lanes, |w| lanes / w)));
                                reds.push(GroupRed {
                                    op: *rop,
                                    src: *acc,
                                    dst: red,
                                })
                            }
                            _ => unreachable!("lower_lanes is called only for a lane strategy"),
                        }
                        results[r][c].insert(*rv, red);
                    }
                }
            }
            if n_rows * n_cols == 1 {
                lo.results_env = results[0][0].clone();
            }
            if !reds.is_empty() {
                lane_body.push(Stmt::WorkgroupReduce {
                    reds,
                    lanes,
                    subgroup,
                });
            }
        }
    }

    if !a.row_writes.is_empty() {
        lo.axis_vars.remove(&inner_axis);
        let stmts = if n_rows * n_cols == 1 {
            lower_writes(lo, &a.row_writes)?
        } else {
            // One write per point, each reading its own results, and every
            // point but the grid's own guarded on the axes it moved along.
            let mut stmts = Vec::new();
            for r in 0..n_rows {
                for c in 0..n_cols {
                    let mut bounds = Vec::new();
                    if let Some(t) = rows {
                        lo.axis_vars.insert(t.axis, row_idx[r]);
                        if row_guarded(r) {
                            bounds.push((row_idx[r], t.axis));
                        }
                    }
                    if let Some(t) = tile {
                        lo.axis_vars.insert(t.axis, tile_idx[c]);
                        if c > 0 {
                            bounds.push((tile_idx[c], t.axis));
                        }
                    }
                    lo.results_env = results[r][c].clone();
                    let writes = lower_writes(lo, &a.row_writes)?;
                    if bounds.is_empty() {
                        stmts.extend(writes);
                    } else {
                        stmts.push(Stmt::InBounds {
                            bounds,
                            body: writes,
                        });
                    }
                }
            }
            stmts
        };
        lane_body.push(Stmt::LaneZero {
            lane: lane_var,
            body: stmts,
        });
    }

    if !a.inner_writes.is_empty() {
        let col_var = lo.new_var(&inner_name, VarKind::Idx);
        lo.axis_vars.insert(inner_axis, col_var);
        let phase2 = lower_writes(lo, &a.inner_writes)?;
        lane_body.push(Stmt::ForStrided {
            var: col_var,
            axis: inner_axis,
            start: lane_var,
            step: lanes,
            body: phase2,
        });
    }

    let lane = Stmt::ParallelLane {
        var: lane_var,
        lanes,
        body: lane_body,
    };
    Ok(vec![match (sg_var, rows) {
        (Some(var), Some(t)) => Stmt::ParallelSubgroup {
            var,
            count: t.subgroups,
            body: vec![lane],
        },
        _ => lane,
    }])
}
