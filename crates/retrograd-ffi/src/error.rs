use std::ffi::{CStr, c_char};

unsafe extern "C" {
    pub fn retro_last_error() -> *const c_char;
}

pub fn last_error() -> String {
    unsafe {
        let ptr = retro_last_error();
        if ptr.is_null() {
            return "unknown runtime error".to_string();
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}
