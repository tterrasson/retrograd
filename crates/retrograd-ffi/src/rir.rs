use super::*;
use std::ffi::{c_char, c_int};

unsafe extern "C" {
    /// Fills a snapshot of the process-wide RIR dispatch counters. `struct_size`
    /// must be set by the caller.
    pub fn retro_rir_counters_get(out: *mut RetroRirCounters) -> c_int;

    /// One line per compiled RIR variant and per natively-locked op; same
    /// two-call buffer contract as [`retro_backend_list`].
    pub fn retro_rir_variant_report(
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// The per-`(ggml_op, backend)` census of the graphs computed so far, plus
    /// the per-chain `census-pattern` rows that rank fusion candidates. Empty
    /// unless `RETRO_RIR_CENSUS=1` was set before the first graph. Same
    /// two-call buffer contract as [`retro_backend_list`].
    pub fn retro_rir_census_report(
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Runs the registry's selection rule on synthetic tables. Returns 0 when
    /// every case held, otherwise a bitmask of the failing ones. Needs no
    /// device, so it belongs to the model-free lane.
    pub fn retro_rir_selection_selftest() -> u32;
}
