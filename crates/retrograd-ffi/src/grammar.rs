use super::*;
use std::ffi::c_char;

unsafe extern "C" {
    /// Mirror of `retro_grammar_from_json_schema`; NULL on failure with
    /// `retro_last_error()` set.
    pub fn retro_grammar_from_json_schema(json_schema: *const c_char) -> *mut RetroGrammar;

    /// Mirror of `retro_grammar_from_gbnf`; NULL on failure with
    /// `retro_last_error()` set.
    pub fn retro_grammar_from_gbnf(gbnf: *const c_char) -> *mut RetroGrammar;

    /// Mirror of `retro_grammar_json_object` (the built-in any-JSON grammar).
    pub fn retro_grammar_json_object() -> *mut RetroGrammar;

    /// Mirror of `retro_grammar_gbnf`; owned by the handle, NUL-terminated.
    pub fn retro_grammar_gbnf(grammar: *const RetroGrammar) -> *const c_char;

    /// Mirror of `retro_grammar_free`.
    pub fn retro_grammar_free(grammar: *mut RetroGrammar);
}
