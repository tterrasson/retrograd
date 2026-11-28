//! Reductions: the accumulator loop shared by every strategy, the
//! dependency levels it is replayed for, and the lane strategy.
//!
//! One responsibility per file: `graph` walks the value graph (`reaches`,
//! `depends_on_axis`, `collect_result_deps`), `levels` groups the reductions
//! by dependency level, `tile` is the parallel-space point machinery the
//! loops share, `accum` builds the accumulation loop of one level, `groups`
//! its segmented group loop (runs and factored scales), and `lanes` the lane
//! strategy that replays them per level and closes them with collectives.

mod accum;
mod graph;
mod groups;
mod lanes;
mod levels;
mod tile;

pub(crate) use accum::{Traversal, lower_accum_loop};
pub(crate) use lanes::lower_lanes;
pub(crate) use levels::reduce_levels;
pub(crate) use tile::{LaneTile, RowTile};
