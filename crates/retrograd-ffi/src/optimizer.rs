use std::ffi::{c_int, c_void};

unsafe extern "C" {
    pub fn retro_optimizer_slot_initial_bytes(
        dtype: i32,
        init: i32,
        code: u8,
        n_elements: u64,
        out_bytes: *mut c_void,
        n_bytes: usize,
    ) -> c_int;
}
