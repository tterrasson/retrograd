use super::*;
use std::ffi::c_int;

unsafe extern "C" {
    /// The policy in force, and whether it can still be changed. `struct_size`
    /// must be set by the caller.
    pub fn retro_runtime_config_effective(
        out: *mut RetroRuntimeConfig,
        out_latched: *mut bool,
    ) -> c_int;

    /// Applies the policy without creating a trainer. Idempotent for the value
    /// already in force, an error for a different one once it has been read.
    pub fn retro_runtime_config_apply(config: *const RetroRuntimeConfig) -> c_int;
}
