use std::ffi::{c_float, c_int};

unsafe extern "C" {
    pub fn retro_dequant_types(out_types: *mut i32, cap: usize) -> usize;

    pub fn retro_ggml_type_name(ty: i32) -> *const std::os::raw::c_char;

    /// `blck_size`/`type_size` of a ggml type, the two numbers the RIR quant
    /// table restates.
    pub fn retro_quant_traits(
        ty: i32,
        out_block_elements: *mut i64,
        out_block_bytes: *mut usize,
    ) -> c_int;

    /// Quantizes with ggml's reference quantizer and decodes with ggml's own
    /// `to_float`, returning both the bytes and the decoded values.
    pub fn retro_quant_roundtrip(
        ty: i32,
        n: i64,
        src: *const c_float,
        out_bytes: *mut u8,
        out_bytes_cap: usize,
        out_dequant: *mut c_float,
    ) -> c_int;
}
