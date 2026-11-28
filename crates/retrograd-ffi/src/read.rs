use super::*;
use std::ffi::{c_char, c_int};

unsafe extern "C" {
    pub fn retro_read_model_info(
        model_path: *const c_char,
        device: i32,
        out_info: *mut RetroModelInfo,
    ) -> c_int;

    pub fn retro_read_tensor_inventory(
        model_path: *const c_char,
        out_version: *mut u32,
        out_tensors: *mut RetroTensorDesc,
        n_max: usize,
        out_count: *mut usize,
    ) -> c_int;

    pub fn retro_read_expert_banks(
        model_path: *const c_char,
        out_flags: *mut u32,
        out_banks: *mut RetroExpertBankDesc,
        n_max: usize,
        out_count: *mut usize,
    ) -> c_int;

    /// What a model declares about its decision head, as a JSON object; see
    /// the C header for the fields. Opens the model mapped, with no context.
    pub fn retro_read_decision_info(
        model_path: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;
}
