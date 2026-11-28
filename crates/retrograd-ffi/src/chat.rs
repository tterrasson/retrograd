use std::ffi::{c_char, c_int};

unsafe extern "C" {
    /// Model-free counterparts of the model-backed chat functions, using a
    /// template supplied as Jinja source. Neither opens a model.
    pub fn retro_chat_template_render(
        template_src: *const c_char,
        messages_json: *const c_char,
        tools_json: *const c_char,
        variables_json: *const c_char,
        add_assistant: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_chat_template_tool_call_parser(
        template_src: *const c_char,
        tools_json: *const c_char,
        variables_json: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Takes no trainer: the serialized parser is self-sufficient, so this runs
    /// on the rollout thread while the trainer generates.
    pub fn retro_chat_parse_assistant(
        parser_blob: *const c_char,
        n_parser_blob: usize,
        text: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Same document as [`retro_chat_parse_assistant`], read with
    /// `is_partial=true`: what the parser recognized of a turn still being
    /// generated. `content` is the committed prefix so far and a call's
    /// `arguments` may be an incomplete string.
    pub fn retro_chat_parse_assistant_partial(
        parser_blob: *const c_char,
        n_parser_blob: usize,
        text: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_template_render_context(
        template_src: *const c_char,
        context_json: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;
}
