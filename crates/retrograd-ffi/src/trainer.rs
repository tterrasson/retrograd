use super::*;
use std::ffi::{c_char, c_float, c_int, c_void};

unsafe extern "C" {
    pub fn retro_trainer_new(
        model_path: *const c_char,
        train_config: *const RetroTrainConfig,
    ) -> *mut RetroTrainer;

    pub fn retro_trainer_create_lora(
        trainer: *mut RetroTrainer,
        lora_config: *const RetroLoraConfig,
    ) -> c_int;

    pub fn retro_trainer_load_lora(
        trainer: *mut RetroTrainer,
        adapter_path: *const c_char,
    ) -> c_int;

    pub fn retro_trainer_set_trainable_base(
        trainer: *mut RetroTrainer,
        names: *const *const c_char,
        n_names: usize,
    ) -> c_int;

    pub fn retro_trainer_set_optimizer_assignment(
        trainer: *mut RetroTrainer,
        names: *const *const c_char,
        optimizers: *const i32,
        n_rows: usize,
    ) -> c_int;

    pub fn retro_trainer_tokenize_text(
        trainer: *mut RetroTrainer,
        text: *const c_char,
        tokens: *mut i32,
        n_tokens_max: usize,
        out_n_tokens: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_tokenize_with(
        trainer: *mut RetroTrainer,
        text: *const c_char,
        add_special: bool,
        parse_special: bool,
        tokens: *mut i32,
        n_tokens_max: usize,
        out_n_tokens: *mut usize,
    ) -> i32;

    pub fn retro_trainer_tokenize_fragment(
        trainer: *mut RetroTrainer,
        text: *const c_char,
        tokens: *mut i32,
        n_tokens_max: usize,
        out_n_tokens: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_eos_token(trainer: *mut RetroTrainer, out_token: *mut i32) -> c_int;

    pub fn retro_trainer_vocab_size(trainer: *mut RetroTrainer, out_n_vocab: *mut u32) -> c_int;

    pub fn retro_trainer_is_eog_token(
        trainer: *mut RetroTrainer,
        token: i32,
        out_is_eog: *mut bool,
    ) -> c_int;

    pub fn retro_trainer_context_size(trainer: *mut RetroTrainer, out_n_ctx: *mut u32) -> c_int;

    pub fn retro_trainer_format_chat(
        trainer: *mut RetroTrainer,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n_messages: usize,
        add_assistant: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_format_chat_messages(
        trainer: *mut RetroTrainer,
        messages_json: *const c_char,
        tools_json: *const c_char,
        add_assistant: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// Extra variables every later render hands to the chat template, as a JSON object.
    pub fn retro_trainer_set_chat_template_variables(
        trainer: *mut RetroTrainer,
        variables_json: *const c_char,
    ) -> c_int;

    pub fn retro_trainer_set_reasoning_budget(trainer: *mut RetroTrainer, budget: i32) -> c_int;

    pub fn retro_trainer_chat_template_supports_tools(
        trainer: *mut RetroTrainer,
        out_supports: *mut bool,
    ) -> c_int;

    pub fn retro_trainer_tool_call_parser(
        trainer: *mut RetroTrainer,
        tools_json: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_describe_lora(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_backend_report(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_capability_report(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_model_capabilities(
        trainer: *mut RetroTrainer,
        out_capabilities: *mut RetroModelCapabilities,
    ) -> c_int;

    pub fn retro_trainer_lora_candidate_targets(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_train_preflight(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_preflight_summary(
        trainer: *mut RetroTrainer,
        out_summary: *mut RetroPreflightSummary,
    ) -> c_int;

    pub fn retro_trainer_train_tokens(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        out_metrics: *mut RetroTrainMetrics,
    ) -> c_int;

    pub fn retro_trainer_train_sft(
        trainer: *mut RetroTrainer,
        train: *const RetroSftDataset,
        eval: *const RetroSftDataset,
        out_metrics: *mut RetroTrainMetrics,
        progress_callback: Option<RetroTrainProgressCallback>,
        progress_user_data: *mut c_void,
    ) -> c_int;

    pub fn retro_trainer_eval_sft(
        trainer: *mut RetroTrainer,
        data: *const RetroSftDataset,
        out_metrics: *mut RetroEvalMetrics,
    ) -> c_int;

    pub fn retro_trainer_generate_batch(
        trainer: *mut RetroTrainer,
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

    pub fn retro_trainer_generate_continuous_batch(
        trainer: *mut RetroTrainer,
        sequences: *const RetroGenerationSequence,
        n_sequences: usize,
        out_tokens: *mut i32,
        out_logprobs: *mut c_float,
        n_out_max: usize,
        out_n_tokens: *mut usize,
        out_forced: *mut u8,
    ) -> c_int;

    /// Mirror of `retro_trainer_generate_continuous_batch_v2`: v2 rows with
    /// extended sampling (grammar included), sampled by the CPU oracle.
    pub fn retro_trainer_generate_continuous_batch_v2(
        trainer: *mut RetroTrainer,
        sequences: *const RetroGenerationSequenceV2,
        n_sequences: usize,
        out_tokens: *mut i32,
        out_logprobs: *mut c_float,
        n_out_max: usize,
        out_n_tokens: *mut usize,
        out_forced: *mut u8,
    ) -> c_int;

    pub fn retro_trainer_generation_step(
        trainer: *mut RetroTrainer,
        rows: *const RetroStepRow,
        n_rows: usize,
        out_rows: *mut RetroStepOutRow,
        out_top_ids: *mut i32,
        out_top_logprobs: *mut c_float,
        n_top_stride: usize,
    ) -> c_int;

    pub fn retro_trainer_generation_seq_rm(
        trainer: *mut RetroTrainer,
        slot: i32,
        p0: i32,
        p1: i32,
    ) -> c_int;

    pub fn retro_trainer_generation_seq_cp(
        trainer: *mut RetroTrainer,
        src: i32,
        dst: i32,
        p0: i32,
        p1: i32,
    ) -> c_int;

    pub fn retro_trainer_generation_seq_save(
        trainer: *mut RetroTrainer,
        slot: i32,
        flags: u32,
        buffer: *mut u8,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_generation_seq_load(
        trainer: *mut RetroTrainer,
        slot: i32,
        flags: u32,
        buffer: *const u8,
        n_bytes: usize,
        out_n_read: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_generation_seq_pos(
        trainer: *mut RetroTrainer,
        slot: i32,
        out_pos_min: *mut i32,
        out_pos_max: *mut i32,
    ) -> c_int;

    pub fn retro_trainer_generation_memory(
        trainer: *mut RetroTrainer,
        out: *mut RetroEngineMemoryInfo,
    ) -> c_int;

    pub fn retro_trainer_generation_request_free(trainer: *mut RetroTrainer, request: i32)
    -> c_int;

    /// Mirror of `retro_trainer_generation_kv_unified`.
    pub fn retro_trainer_generation_kv_unified(
        trainer: *mut RetroTrainer,
        out_unified: *mut bool,
    ) -> c_int;

    /// Mirror of `retro_trainer_generation_weights_version`: bumped by every
    /// `forget_generation_kv` (optimizer step, import, adapter change).
    pub fn retro_trainer_generation_weights_version(
        trainer: *mut RetroTrainer,
        out_version: *mut u64,
    ) -> c_int;

    /// Mirror of `retro_trainer_model_fingerprint`.
    pub fn retro_trainer_model_fingerprint(
        trainer: *mut RetroTrainer,
        out_fingerprint: *mut u64,
    ) -> c_int;

    /// Mirror of `retro_trainer_is_hybrid`.
    pub fn retro_trainer_is_hybrid(trainer: *mut RetroTrainer, out_is_hybrid: *mut bool) -> c_int;

    pub fn retro_trainer_score_tokens(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        out_logprobs: *mut c_float,
    ) -> c_int;

    pub fn retro_trainer_score_token_suffix(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        n_prompt: usize,
        out_logprobs: *mut c_float,
    ) -> c_int;

    pub fn retro_trainer_top_logprobs_suffix(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        n_prompt: usize,
        k: usize,
        out_ids: *mut i32,
        out_logprobs: *mut c_float,
        n_out_max: usize,
    ) -> c_int;

    pub fn retro_trainer_score_token_suffix_batch(
        trainer: *mut RetroTrainer,
        sequences: *const RetroTokenSuffixSequence,
        n_sequences: usize,
        out_logprobs: *mut c_float,
        out_stride: usize,
        out_n_logprobs: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_set_lora_enabled(trainer: *mut RetroTrainer, enabled: bool) -> c_int;

    pub fn retro_trainer_hidden_size(trainer: *mut RetroTrainer, out_n_embd: *mut u32) -> c_int;

    pub fn retro_trainer_hidden_states(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        out_features: *mut c_float,
        n_features_max: usize,
    ) -> c_int;

    pub fn retro_trainer_score_token_suffix_and_hidden_states(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        n_prompt: usize,
        out_logprobs: *mut c_float,
        out_features: *mut c_float,
        n_features_max: usize,
    ) -> c_int;

    pub fn retro_trainer_detokenize(
        trainer: *mut RetroTrainer,
        tokens: *const i32,
        n_tokens: usize,
        unparse_special: bool,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_train_weighted(
        trainer: *mut RetroTrainer,
        data: *const RetroWeightedDataset,
        scheduler_total_steps: u64,
        out_metrics: *mut RetroTrainMetrics,
        progress_callback: Option<RetroTrainProgressCallback>,
        progress_user_data: *mut c_void,
    ) -> c_int;

    pub fn retro_trainer_train_packed_sequences(
        trainer: *mut RetroTrainer,
        data: *const RetroPackedSequenceBatch,
        scheduler_total_steps: u64,
        accumulation_steps: u32,
        out_metrics: *mut RetroTrainMetrics,
        progress_callback: Option<RetroTrainProgressCallback>,
        progress_user_data: *mut c_void,
    ) -> c_int;

    pub fn retro_trainer_optimizer_timing(
        trainer: *mut RetroTrainer,
        out_timing: *mut RetroOptimizerTiming,
    ) -> c_int;

    pub fn retro_trainer_memory_report(
        trainer: *mut RetroTrainer,
        out_report: *mut RetroMemoryReport,
    ) -> c_int;

    pub fn retro_trainer_optimizer_memory(
        trainer: *mut RetroTrainer,
        out_memory: *mut RetroOptimizerMemory,
    ) -> c_int;

    pub fn retro_trainer_scoring_stats(
        trainer: *mut RetroTrainer,
        out_stats: *mut RetroScoringStats,
    ) -> c_int;

    pub fn retro_trainer_generation_stats(
        trainer: *mut RetroTrainer,
        out_stats: *mut RetroGenerationStats,
    ) -> c_int;

    pub fn retro_trainer_set_max_gpu_duty_cycle(
        trainer: *mut RetroTrainer,
        fraction: c_float,
    ) -> c_int;

    pub fn retro_trainer_duty_cycle_stats(
        trainer: *mut RetroTrainer,
        out_stats: *mut RetroDutyCycleStats,
    ) -> c_int;

    pub fn retro_trainer_advance_scheduler_steps(
        trainer: *mut RetroTrainer,
        steps: u64,
        out_global_step: *mut u64,
    ) -> c_int;

    pub fn retro_trainer_set_learning_rate(trainer: *mut RetroTrainer, learning_rate: f32)
    -> c_int;

    pub fn retro_trainer_save_lora(
        trainer: *mut RetroTrainer,
        adapter_path: *const c_char,
    ) -> c_int;

    pub fn retro_trainer_save_trainable(
        trainer: *mut RetroTrainer,
        trainable_path: *const c_char,
    ) -> c_int;

    pub fn retro_trainer_load_trainable(
        trainer: *mut RetroTrainer,
        trainable_path: *const c_char,
    ) -> c_int;

    pub fn retro_trainer_save_model(trainer: *mut RetroTrainer, model_path: *const c_char)
    -> c_int;

    pub fn retro_trainer_optimizer_state(
        trainer: *mut RetroTrainer,
        out_state: *mut RetroOptimizerState,
    ) -> c_int;

    pub fn retro_trainer_restore_optimizer_state(
        trainer: *mut RetroTrainer,
        state: *const RetroOptimizerState,
    ) -> c_int;

    pub fn retro_trainer_set_resume_point(
        trainer: *mut RetroTrainer,
        completed_epochs: u32,
    ) -> c_int;

    pub fn retro_trainer_prepare_optimizer(trainer: *mut RetroTrainer) -> c_int;

    pub fn retro_trainer_marked_parameter_count(
        trainer: *mut RetroTrainer,
        out_count: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_marked_parameter_info(
        trainer: *mut RetroTrainer,
        index: usize,
        out_tensor: *mut RetroTensorDesc,
    ) -> c_int;

    pub fn retro_trainer_marked_parameter_read(
        trainer: *mut RetroTrainer,
        index: usize,
        offset: u64,
        out_bytes: *mut c_void,
        n_bytes: usize,
    ) -> c_int;

    pub fn retro_trainer_parameter_gradient_info(
        trainer: *mut RetroTrainer,
        index: usize,
        out_tensor: *mut RetroTensorDesc,
    ) -> c_int;

    pub fn retro_trainer_parameter_gradient_read(
        trainer: *mut RetroTrainer,
        index: usize,
        offset: u64,
        out_bytes: *mut c_void,
        n_bytes: usize,
    ) -> c_int;

    pub fn retro_trainer_state_slot_count(
        trainer: *mut RetroTrainer,
        out_parameter_slots: *mut usize,
        out_shared_slots: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_state_slot_info(
        trainer: *mut RetroTrainer,
        scope: i32,
        index: usize,
        out_slot: *mut RetroOptimizerSlot,
    ) -> c_int;

    pub fn retro_trainer_state_slot_read(
        trainer: *mut RetroTrainer,
        scope: i32,
        index: usize,
        offset: u64,
        out_bytes: *mut c_void,
        n_bytes: usize,
    ) -> c_int;

    pub fn retro_trainer_state_slot_write(
        trainer: *mut RetroTrainer,
        scope: i32,
        owner: *const c_char,
        slot: *const c_char,
        offset: u64,
        bytes: *const c_void,
        n_bytes: usize,
    ) -> c_int;

    pub fn retro_trainer_rng_state(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_set_rng_state(trainer: *mut RetroTrainer, state: *const c_char) -> c_int;

    pub fn retro_trainer_model_signature(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_free(trainer: *mut RetroTrainer);

    /// Mirror of `retro_trainer_generation_adapter_snapshot`: copy the
    /// trained adapter into a per-row adapter of the generation context.
    pub fn retro_trainer_generation_adapter_snapshot(
        trainer: *mut RetroTrainer,
        replace: i32,
        scale: c_float,
        out_id: *mut i32,
    ) -> c_int;

    /// Mirror of `retro_trainer_generation_adapter_unload`.
    pub fn retro_trainer_generation_adapter_unload(trainer: *mut RetroTrainer, id: i32) -> c_int;

    /// Mirror of `retro_trainer_get_generation_adapter`.
    pub fn retro_trainer_get_generation_adapter(
        trainer: *mut RetroTrainer,
        out_adapter: *mut i32,
    ) -> c_int;

    /// Mirror of `retro_trainer_set_generation_adapter`.
    pub fn retro_trainer_set_generation_adapter(trainer: *mut RetroTrainer, adapter: i32) -> c_int;

    /// Mirror of `retro_trainer_generation_adapter_rows_info`.
    pub fn retro_trainer_generation_adapter_rows_info(
        trainer: *mut RetroTrainer,
        out_info: *mut RetroAdapterRowsInfo,
    ) -> c_int;

    /// Mirror of `retro_trainer_generation_step_v2`.
    #[allow(clippy::too_many_arguments)]
    pub fn retro_trainer_generation_step_v2(
        trainer: *mut RetroTrainer,
        rows: *const RetroStepRowV2,
        n_rows: usize,
        out_rows: *mut RetroStepOutRowV2,
        out_top_ids: *mut i32,
        out_top_logprobs: *mut c_float,
        n_top_stride: usize,
    ) -> c_int;

    /// Mirror of `retro_trainer_tool_call_grammar`.
    #[allow(clippy::too_many_arguments)]
    pub fn retro_trainer_tool_call_grammar(
        trainer: *mut RetroTrainer,
        tools_json: *const c_char,
        mode: i32,
        forced_name: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    /// `retro_engine_decision_info` for a trainer's model.
    pub fn retro_trainer_decision_info(
        trainer: *mut RetroTrainer,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_render_named_template(
        trainer: *mut RetroTrainer,
        name: *const c_char,
        context_json: *const c_char,
        buffer: *mut c_char,
        n_buffer: usize,
        out_n_bytes: *mut usize,
    ) -> c_int;

    pub fn retro_trainer_set_named_template(
        trainer: *mut RetroTrainer,
        name: *const c_char,
        source: *const c_char,
    ) -> c_int;

    /// `retro_engine_decide` under the trainer's current weights.
    pub fn retro_trainer_decide(
        trainer: *mut RetroTrainer,
        readout: i32,
        prompts: *const RetroDecisionPrompt,
        n_prompts: usize,
        n_pack_max: usize,
        out_scores: *mut f32,
        n_scores_max: usize,
    ) -> c_int;

    /// One physical step of the grouped softmax cross-entropy.
    pub fn retro_trainer_train_grouped(
        trainer: *mut RetroTrainer,
        batch: *const RetroGroupedBatch,
        scheduler_total_steps: u64,
        out_metrics: *mut RetroTrainMetrics,
    ) -> c_int;
}
