use super::*;
use std::ffi::{c_float, c_int};

unsafe extern "C" {
    pub fn retro_probe_op_run(
        op: i32,
        use_gpu: i32,
        ne_src0: *const i64,
        src0: *const c_float,
        ne_src1: *const i64,
        src1: *const c_float,
        ne_src2: *const i64,
        src2: *const c_float,
        param0: c_float,
        param1: c_float,
        dst: *mut c_float,
        dst_len: usize,
    ) -> c_int;

    /// `retro_probe_op_run` with an explicit implementation choice and a report
    /// of what ran. Requesting [`RETRO_KERNEL_IMPL_RIR`] fails rather than
    /// falling back, so a successful RIR test cannot exercise the native kernel.
    pub fn retro_probe_op_run_ex(
        op: i32,
        use_gpu: i32,
        ne_src0: *const i64,
        src0: *const c_float,
        ne_src1: *const i64,
        src1: *const c_float,
        ne_src2: *const i64,
        src2: *const c_float,
        param0: c_float,
        param1: c_float,
        dst: *mut c_float,
        dst_len: usize,
        implementation: i32,
        info: *mut RetroKernelRunInfo,
    ) -> c_int;

    /// Runs both fixed-block Gefen phases over caller-supplied state. Fails
    /// when the selected device declines either phase: they are admitted
    /// together, so a partial answer is never returned.
    pub fn retro_probe_gefen_run(probe: *mut RetroGefenProbe) -> c_int;

    /// The grouped softmax cross-entropy gradient of one F32 tensor of a model
    /// file, analytic against finite differences; see
    /// `RetroGroupedGradientProbe`.
    pub fn retro_probe_grouped_gradient(probe: *mut RetroGroupedGradientProbe) -> c_int;

    /// Whether the device declares both Gefen phases for this variant and block
    /// size. The predicate is the backend's own, so it is the answer a run's
    /// preflight gets.
    pub fn retro_probe_gefen_supported(
        use_gpu: i32,
        variant: i32,
        block_size: i32,
        out_supported: *mut i32,
    ) -> c_int;

    pub fn retro_fused_sparse_ce_probe(
        n_embd: i32,
        n_tokens: i32,
        n_vocab: i32,
        n_topk: i32,
        n_tiles: i32,
        seq_chunk: i32,
        offload_h: i32,
        w_type: i32,
        use_gpu: i32,
        h: *const c_float,
        w: *const c_float,
        targets: *const i32,
        weights: *const c_float,
        bias: *const c_float,
        grad_loss: c_float,
        out_loss_full: *mut c_float,
        out_loss_fused: *mut c_float,
        out_grad_h_full: *mut c_float,
        out_grad_h_fused: *mut c_float,
    ) -> c_int;

    pub fn retro_probe_token_logprob(
        logits: *const c_float,
        n_vocab: usize,
        token: i32,
        vectorized: bool,
        out_logprob: *mut c_float,
    ) -> c_int;

    pub fn retro_probe_duty_cycle(
        fraction: c_float,
        events: *const RetroDutyCycleEvent,
        n_events: usize,
        out_probe: *mut RetroDutyCycleProbe,
    ) -> c_int;

    pub fn retro_probe_expert_route(
        experts_per_layer: *const u32,
        n_layers: usize,
        sample_every: u32,
        events: *const RetroExpertRouteEvent,
        n_events: usize,
        out_probe: *mut RetroExpertRouteProbe,
        out_counts: *mut u32,
        n_counts: usize,
    ) -> c_int;

    pub fn retro_probe_expert_advise(
        base: u64,
        stride: u64,
        used: *const u8,
        n_expert: usize,
        page: u64,
        out_ranges: *mut u64,
        n_max: usize,
        out_count: *mut usize,
    ) -> c_int;
}
