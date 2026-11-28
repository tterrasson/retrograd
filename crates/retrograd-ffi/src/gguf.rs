use std::ffi::{c_char, c_int};

unsafe extern "C" {
    /// Copies a GGUF with metadata entries set, replaced or removed (a JSON
    /// object by key, null removing), its tensors byte for byte.
    pub fn retro_gguf_rewrite_metadata(
        src_path: *const c_char,
        dst_path: *const c_char,
        entries_json: *const c_char,
    ) -> c_int;

    /// The metadata entries of a GGUF under a key prefix, as a JSON object of
    /// the texts llama.cpp prints.
    pub fn retro_gguf_read_metadata(
        path: *const c_char,
        prefix: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;
}
