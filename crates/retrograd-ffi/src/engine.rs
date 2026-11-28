use super::*;
use std::ffi::{c_char, c_float, c_int};

unsafe extern "C" {
    pub fn retro_engine_new(
        model_path: *const c_char,
        config: *const RetroEngineConfig,
    ) -> *mut RetroEngine;

    pub fn retro_engine_new_checked(
        model_path: *const c_char,
        config: *const RetroEngineConfig,
        out_invalid_placement: *mut bool,
    ) -> *mut RetroEngine;

    pub fn retro_engine_free(engine: *mut RetroEngine);

    pub fn retro_engine_generate_batch(
        engine: *mut RetroEngine,
        prompt_tokens: *const i32,
        n_prompt: usize,
        sampling: *const RetroSamplingParams,
        n_sequences: usize,
        out_tokens: *mut i32,
        out_logprobs: *mut c_float,
        n_out_max: usize,
        out_n_tokens: *mut usize,
        out_forced: *mut u8,
    ) -> c_int;

    pub fn retro_engine_generate_continuous_batch(
        engine: *mut RetroEngine,
        sequences: *const RetroGenerationSequence,
        n_sequences: usize,
        out_tokens: *mut i32,
        out_logprobs: *mut c_float,
        n_out_max: usize,
        out_n_tokens: *mut usize,
        out_forced: *mut u8,
    ) -> c_int;

    pub fn retro_engine_tokenize_text(
        engine: *mut RetroEngine,
        text: *const c_char,
        tokens: *mut i32,
        n_tokens_max: usize,
        out_n_tokens: *mut usize,
    ) -> c_int;

    pub fn retro_engine_tokenize_fragment(
        engine: *mut RetroEngine,
        text: *const c_char,
        tokens: *mut i32,
        n_tokens_max: usize,
        out_n_tokens: *mut usize,
    ) -> c_int;

    pub fn retro_engine_eos_token(engine: *mut RetroEngine, out_token: *mut i32) -> c_int;

    pub fn retro_engine_vocab_size(engine: *mut RetroEngine, out_n_vocab: *mut u32) -> c_int;

    pub fn retro_engine_is_eog_token(
        engine: *mut RetroEngine,
        token: i32,
        out_is_eog: *mut bool,
    ) -> c_int;

    pub fn retro_engine_context_size(engine: *mut RetroEngine, out_n_ctx: *mut u32) -> c_int;

    pub fn retro_engine_detokenize(
        engine: *mut RetroEngine,
        tokens: *const i32,
        n_tokens: usize,
        unparse_special: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_engine_load_lora(engine: *mut RetroEngine, adapter_path: *const c_char) -> c_int;

    pub fn retro_engine_set_lora_enabled(engine: *mut RetroEngine, enabled: bool) -> c_int;

    /// Mirror of `retro_engine_load_lora_named`: register an adapter under
    /// `name` beside the others, without applying it.
    pub fn retro_engine_load_lora_named(
        engine: *mut RetroEngine,
        name: *const c_char,
        adapter_path: *const c_char,
    ) -> c_int;

    /// Mirror of `retro_engine_activate_lora`: apply the adapter registered
    /// under `name` (null/empty = base model); clears KV and bumps the weights
    /// version.
    pub fn retro_engine_activate_lora(engine: *mut RetroEngine, name: *const c_char) -> c_int;

    /// Mirror of `retro_engine_adapter_load`: load a LoRA checkpoint of the
    /// base model as a per-row adapter under a fresh id, never reused.
    pub fn retro_engine_adapter_load(
        engine: *mut RetroEngine,
        adapter_path: *const c_char,
        scale: c_float,
        out_id: *mut i32,
    ) -> c_int;

    /// Mirror of `retro_engine_adapter_unload`.
    pub fn retro_engine_adapter_unload(engine: *mut RetroEngine, id: i32) -> c_int;

    /// Mirror of `retro_engine_adapter_rows_info`.
    pub fn retro_engine_adapter_rows_info(
        engine: *mut RetroEngine,
        out_info: *mut RetroAdapterRowsInfo,
    ) -> c_int;

    /// Mirror of `retro_engine_graphs_reused`.
    pub fn retro_engine_graphs_reused(engine: *mut RetroEngine, out_n_reused: *mut u64) -> c_int;

    /// Mirror of `retro_engine_active_adapter`: writes the active adapter's
    /// name (empty = base), two-call sized-string contract.
    pub fn retro_engine_active_adapter(
        engine: *mut RetroEngine,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_engine_set_chat_template_variables(
        engine: *mut RetroEngine,
        variables_json: *const c_char,
    ) -> c_int;

    pub fn retro_engine_set_reasoning_budget(engine: *mut RetroEngine, budget: i32) -> c_int;

    /// Mirror of `retro_engine_format_chat`: render messages through the
    /// GGUF's chat template, same contract as `retro_trainer_format_chat`.
    #[allow(clippy::too_many_arguments)]
    pub fn retro_engine_format_chat(
        engine: *mut RetroEngine,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n_messages: usize,
        add_assistant: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Mirror of `retro_engine_format_chat_messages`, the JSON-messages
    /// counterpart of `retro_trainer_format_chat_messages`.
    #[allow(clippy::too_many_arguments)]
    pub fn retro_engine_format_chat_messages(
        engine: *mut RetroEngine,
        messages_json: *const c_char,
        tools_json: *const c_char,
        add_assistant: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Mirror of `retro_engine_chat_template_supports_tools`.
    pub fn retro_engine_chat_template_supports_tools(
        engine: *mut RetroEngine,
        out_supports: *mut bool,
    ) -> c_int;

    /// Mirror of `retro_engine_tool_call_parser`; returns
    /// `RETRO_CHAT_PARSER_UNAVAILABLE` when the template yields no parser.
    #[allow(clippy::too_many_arguments)]
    pub fn retro_engine_tool_call_parser(
        engine: *mut RetroEngine,
        tools_json: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_engine_memory_report(
        engine: *mut RetroEngine,
        out_report: *mut RetroMemoryReport,
    ) -> c_int;

    pub fn retro_engine_generation_stats(
        engine: *mut RetroEngine,
        out_stats: *mut RetroGenerationStats,
    ) -> c_int;

    pub fn retro_engine_step(
        engine: *mut RetroEngine,
        rows: *const RetroStepRow,
        n_rows: usize,
        out_rows: *mut RetroStepOutRow,
        out_top_ids: *mut i32,
        out_top_logprobs: *mut c_float,
        n_top_stride: usize,
    ) -> c_int;

    /// Mirror of `retro_engine_step_v2`: the v2 step entry point over
    /// `RetroStepRowV2` / `RetroStepOutRowV2` (extended sampling).
    #[allow(clippy::too_many_arguments)]
    pub fn retro_engine_step_v2(
        engine: *mut RetroEngine,
        rows: *const RetroStepRowV2,
        n_rows: usize,
        out_rows: *mut RetroStepOutRowV2,
        out_top_ids: *mut i32,
        out_top_logprobs: *mut c_float,
        n_top_stride: usize,
    ) -> c_int;

    /// Mirror of `retro_engine_tool_call_grammar`; returns
    /// `RETRO_TOOL_GRAMMAR_UNAVAILABLE` when the template cannot express the
    /// mode.
    #[allow(clippy::too_many_arguments)]
    pub fn retro_engine_tool_call_grammar(
        engine: *mut RetroEngine,
        tools_json: *const c_char,
        mode: i32,
        forced_name: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_engine_seq_rm(engine: *mut RetroEngine, slot: i32, p0: i32, p1: i32) -> c_int;

    pub fn retro_engine_seq_cp(
        engine: *mut RetroEngine,
        src: i32,
        dst: i32,
        p0: i32,
        p1: i32,
    ) -> c_int;

    pub fn retro_engine_seq_save(
        engine: *mut RetroEngine,
        slot: i32,
        flags: u32,
        buffer: *mut u8,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_engine_seq_load(
        engine: *mut RetroEngine,
        slot: i32,
        flags: u32,
        buffer: *const u8,
        n_bytes: usize,
        out_n_read: *mut usize,
    ) -> c_int;

    pub fn retro_engine_seq_pos(
        engine: *mut RetroEngine,
        slot: i32,
        out_pos_min: *mut i32,
        out_pos_max: *mut i32,
    ) -> c_int;

    pub fn retro_engine_memory(engine: *mut RetroEngine, out: *mut RetroEngineMemoryInfo) -> c_int;

    pub fn retro_engine_request_free(engine: *mut RetroEngine, request: i32) -> c_int;

    /// Mirror of `retro_engine_kv_unified`: whether the engine context's KV
    /// pool is unified (any-range seq_cp is metadata-only) or partitioned.
    pub fn retro_engine_kv_unified(engine: *mut RetroEngine, out_unified: *mut bool) -> c_int;

    pub fn retro_engine_expert_banks(
        engine: *mut RetroEngine,
        out_banks: *mut RetroExpertBankDesc,
        n_max: usize,
        out_count: *mut usize,
    ) -> c_int;

    pub fn retro_engine_expert_stats(
        engine: *mut RetroEngine,
        out_stats: *mut RetroExpertCacheStats,
    ) -> c_int;

    /// Mirror of `retro_engine_weights_version`: generation of the weights the
    /// resident KV was computed under.
    pub fn retro_engine_weights_version(engine: *mut RetroEngine, out_version: *mut u64) -> c_int;

    pub fn retro_engine_expert_route_enable(engine: *mut RetroEngine, sample_every: u32) -> c_int;

    pub fn retro_engine_expert_route_counts(
        engine: *mut RetroEngine,
        layer: u32,
        out: *mut u32,
        n_expert: usize,
    ) -> c_int;

    pub fn retro_engine_expert_route_paths(engine: *mut RetroEngine, out: *mut u64) -> c_int;

    pub fn retro_engine_expert_route_reset(engine: *mut RetroEngine) -> c_int;

    /// Mirrors of the expert paging advice of `retro_lora_train.h`.
    pub fn retro_engine_expert_advise(engine: *mut RetroEngine, enable: c_int) -> c_int;

    pub fn retro_engine_expert_advise_stats(
        engine: *mut RetroEngine,
        out_stats: *mut RetroExpertAdviseStats,
    ) -> c_int;

    /// Mirrors of the revocable pin calls of `retro_lora_train.h`.
    pub fn retro_engine_expert_cache_layer_group(
        engine: *mut RetroEngine,
        layer: u32,
        out_group: *mut i32,
    ) -> c_int;

    pub fn retro_engine_expert_pin(
        engine: *mut RetroEngine,
        layer: u32,
        experts: *const i32,
        n: usize,
        out_count: *mut usize,
    ) -> c_int;

    pub fn retro_engine_expert_unpin(
        engine: *mut RetroEngine,
        layer: u32,
        experts: *const i32,
        n: usize,
        out_count: *mut usize,
    ) -> c_int;

    pub fn retro_engine_expert_prewarm(
        engine: *mut RetroEngine,
        layer: u32,
        experts: *const i32,
        n: usize,
        out_count: *mut usize,
    ) -> c_int;

    /// Mirror of `retro_engine_model_fingerprint`.
    pub fn retro_engine_model_fingerprint(
        engine: *mut RetroEngine,
        out_fingerprint: *mut u64,
    ) -> c_int;

    /// Mirror of `retro_engine_is_hybrid`.
    pub fn retro_engine_is_hybrid(engine: *mut RetroEngine, out_is_hybrid: *mut bool) -> c_int;

    /// Mirror of `retro_engine_pooling_type`: the model's declared pooling
    /// (`llama_pooling_type`: 0 = none, 1 = mean, 2 = cls, 3 = last, 4 = rank).
    pub fn retro_engine_pooling_type(engine: *mut RetroEngine, out_pooling: *mut i32) -> c_int;

    /// Mirror of `retro_engine_embed`: the pooled embedding of one token
    /// sequence, or `RETRO_EMBED_NO_POOLING` when the model declares no pooling.
    /// With a null `out_features`, only `out_n_embd` is filled (size query).
    pub fn retro_engine_embed(
        engine: *mut RetroEngine,
        tokens: *const i32,
        n_tokens: usize,
        out_features: *mut f32,
        n_embd_max: usize,
        out_n_embd: *mut usize,
    ) -> c_int;

    pub fn retro_engine_decision_info(
        engine: *mut RetroEngine,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Renders `tokenizer.chat_template.<name>` over a JSON object that is the
    /// template's whole input.
    pub fn retro_engine_render_named_template(
        engine: *mut RetroEngine,
        name: *const c_char,
        context_json: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Renders `source` in place of the model's template `name`; a null source
    /// goes back to the model's.
    pub fn retro_engine_set_named_template(
        engine: *mut RetroEngine,
        name: *const c_char,
        source: *const c_char,
    ) -> c_int;

    pub fn retro_engine_tokenize(
        engine: *mut RetroEngine,
        text: *const c_char,
        add_special: bool,
        parse_special: bool,
        tokens: *mut i32,
        n_tokens_max: usize,
        out_n_tokens: *mut usize,
    ) -> c_int;

    pub fn retro_engine_token_piece(
        engine: *mut RetroEngine,
        token: i32,
        special: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Evaluates decision prompts, their scores in order (see
    /// `RetroDecisionPrompt`), at most `n_pack_max` (0 counts as 1) per
    /// decode.
    pub fn retro_engine_decide(
        engine: *mut RetroEngine,
        readout: i32,
        prompts: *const RetroDecisionPrompt,
        n_prompts: usize,
        n_pack_max: usize,
        out_scores: *mut f32,
        n_scores_max: usize,
    ) -> c_int;
}
