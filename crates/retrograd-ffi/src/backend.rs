use super::*;
use std::ffi::{c_char, c_int};

unsafe extern "C" {
    pub fn retro_backend_list(
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_gpu_runtime_probe() -> c_int;

    pub fn retro_device_memory(out_free: *mut usize, out_total: *mut usize) -> c_int;

    pub fn retro_transfer_probe(
        bytes: usize,
        iterations: u32,
        out_rates: *mut RetroTransferRates,
    ) -> c_int;
}
