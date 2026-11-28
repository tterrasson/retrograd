// These tests deliberately call the C ABI directly.  The safe `Trainer` API
// has its own tests; this module is the guardrail for the assumptions it makes
// about return values, output buffers, and the layout of the C structs.

use super::*;
use std::ffi::{CStr, CString, c_int};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

fn assert_null_trainer(code: c_int) {
    assert_eq!(code, -1);
    assert_eq!(last_error(), "trainer is null");
}

/// Replays a duty-cycle script on the runtime's fake clock. `script` is
/// `(kind, micros)` pairs; nothing here waits in real time.
fn duty_cycle(fraction: f32, script: &[(i32, u64)]) -> RetroDutyCycleProbe {
    let events: Vec<RetroDutyCycleEvent> = script
        .iter()
        .map(|&(kind, micros)| RetroDutyCycleEvent { kind, micros })
        .collect();
    let mut probe = RetroDutyCycleProbe::default();
    // SAFETY: `events` outlives the synchronous call and `probe` is a valid out-pointer.
    let code =
        unsafe { retro_probe_duty_cycle(fraction, events.as_ptr(), events.len(), &mut probe) };
    assert_eq!(code, 0, "{}", last_error());
    probe
}

const WORK: i32 = RETRO_DUTY_CYCLE_EVENT_WORK;
const IDLE: i32 = RETRO_DUTY_CYCLE_EVENT_IDLE;
const HOST: i32 = RETRO_DUTY_CYCLE_EVENT_HOST;
const RESET: i32 = RETRO_DUTY_CYCLE_EVENT_RESET;

#[test]
fn a_duty_cycle_repays_one_over_fraction_minus_one_per_unit_of_work() {
    // 200 ms of work at 50% earns 200 ms of idle, at 75% earns ~66.7 ms,
    // at 25% earns 600 ms - which exceeds the 100 ms sleep cap, so the
    // repayment is spread over the boundaries that follow.
    for (fraction, expected_idle_micros, boundaries) in [
        (0.5_f32, 200_000_u64, 2_usize),
        (0.75, 66_666, 1),
        (0.25, 600_000, 6),
    ] {
        let mut script = vec![(WORK, 200_000_u64)];
        script.extend(std::iter::repeat_n((IDLE, 0), boundaries));
        let probe = duty_cycle(fraction, &script);
        let idle = probe.stats.idle_seconds;
        assert!(
            (idle - expected_idle_micros as f64 / 1e6).abs() < 2e-6,
            "fraction {fraction}: idle {idle}s, expected {expected_idle_micros}us"
        );
        assert_eq!(probe.stats.compute_seconds, 0.2);
        assert_eq!(probe.stats.requested_fraction, fraction);
        assert!(probe.stats.active);
    }
}

#[test]
fn a_capped_sleep_carries_its_remainder_to_the_next_boundary() {
    // 1 s of work at 25% owes 3 s. No single sleep may exceed 100 ms, so
    // one boundary repays exactly that and the debt survives to the next.
    let one = duty_cycle(0.25, &[(WORK, 1_000_000), (IDLE, 0)]);
    assert_eq!(one.stats.idle_seconds, 0.1);
    assert_eq!(one.sleep_calls, 1);

    let two = duty_cycle(0.25, &[(WORK, 1_000_000), (IDLE, 0), (IDLE, 0)]);
    assert_eq!(two.stats.idle_seconds, 0.2);
    assert_eq!(two.sleep_calls, 2);

    // Thirty boundaries repay the whole 3 s and no more: the debt is
    // repaid, not renewed, so the sleeper stops being called.
    let all = duty_cycle(
        0.25,
        &std::iter::once((WORK, 1_000_000))
            .chain(std::iter::repeat_n((IDLE, 0), 40))
            .collect::<Vec<_>>(),
    );
    assert_eq!(all.stats.idle_seconds, 3.0);
    assert_eq!(all.sleep_calls, 30);
}

#[test]
fn short_debts_coalesce_across_boundaries_instead_of_being_lost() {
    // 1 ms of work at 50% owes 1 ms, below the 2 ms coalescing floor: a
    // sleep that short is host scheduler noise rather than released
    // compute, so the sleeper is not called.
    let single = duty_cycle(0.5, &[(WORK, 1_000), (IDLE, 0)]);
    assert_eq!(single.sleep_calls, 0);
    assert_eq!(single.stats.idle_seconds, 0.0);

    // Carried, not dropped: the second window crosses the floor and both
    // milliseconds are repaid at once. Four windows repay four, in two
    // sleeps of two - the ledger stays exact whatever the slice length.
    let owed: Vec<(usize, f64)> = (1..=4)
        .map(|windows| {
            let script: Vec<(i32, u64)> = std::iter::repeat_n([(WORK, 1_000), (IDLE, 0)], windows)
                .flatten()
                .collect();
            let probe = duty_cycle(0.5, &script);
            (probe.sleep_calls as usize, probe.stats.idle_seconds)
        })
        .collect();
    assert_eq!(owed, vec![(0, 0.0), (1, 0.002), (1, 0.002), (2, 0.004)]);
}

#[test]
fn a_host_gap_shorter_than_the_stale_window_keeps_the_pending_debt() {
    // An ordinary progress row must not be mistaken for a pause.
    let kept = duty_cycle(0.5, &[(WORK, 200_000), (HOST, 499_000), (IDLE, 0)]);
    assert_eq!(kept.stats.idle_seconds, 0.1);

    // At the threshold the debt is discarded: the host blocked for a reason
    // the limiter did not choose, the device was free throughout, and
    // repaying now would idle for compute the neighbour has already had.
    let discarded = duty_cycle(0.5, &[(WORK, 200_000), (HOST, 500_000), (IDLE, 0)]);
    assert_eq!(discarded.stats.idle_seconds, 0.0);
    assert_eq!(discarded.sleep_calls, 0);
    // The compute counter is a lifetime total and survives: it describes
    // the run, not the window that was dropped.
    assert_eq!(discarded.stats.compute_seconds, 0.2);
}

#[test]
fn host_time_between_two_boundaries_is_never_charged_as_gpu_work() {
    // The regression that would over-throttle a fast micro-batch: a Rust
    // progress callback, a reward subprocess or a judge sits between an
    // accounting boundary and the next submission. Leaving the window open
    // across it charges that host time as compute and manufactures debt
    // from it.
    // 100 ms of work, then 400 ms of host time (under the stale window, so
    // the debt survives), then 100 ms more work: compute must be exactly
    // 200 ms and the debt exactly 200 ms, not 600 ms.
    let probe = duty_cycle(
        0.5,
        &[
            (WORK, 100_000),
            (HOST, 400_000),
            (WORK, 100_000),
            (IDLE, 0),
            (IDLE, 0),
            (IDLE, 0),
        ],
    );
    assert_eq!(probe.stats.compute_seconds, 0.2);
    assert_eq!(probe.stats.idle_seconds, 0.2);

    // Same with a debt too small to sleep on at the first boundary: the
    // window still has to reopen, or the host time lands in the next
    // accounted window instead.
    let coalescing = duty_cycle(
        0.5,
        &[
            (WORK, 1_000),
            (IDLE, 0),
            (HOST, 400_000),
            (WORK, 1_000),
            (IDLE, 0),
        ],
    );
    assert_eq!(coalescing.stats.compute_seconds, 0.002);
    assert_eq!(coalescing.stats.idle_seconds, 0.002);
}

#[test]
fn a_later_operation_does_not_repay_an_earlier_one_across_a_long_host_phase() {
    // The GRPO shape: generation leaves debt the optimizer would otherwise
    // inherit across a reward subprocess or a judge. The device was free
    // for that whole phase, so the neighbour has already had the compute
    // and idling for it now would be paying twice.
    // 1 s of work at 25% owes 3 s and one boundary repays 100 ms of it.
    let carried = duty_cycle(0.25, &[(WORK, 1_000_000), (IDLE, 0), (IDLE, 0)]);
    assert_eq!(carried.stats.idle_seconds, 0.2);

    // Insert a 5 s judge between the two boundaries and the second one has
    // nothing left to repay.
    let dropped = duty_cycle(
        0.25,
        &[(WORK, 1_000_000), (IDLE, 0), (HOST, 5_000_000), (IDLE, 0)],
    );
    assert_eq!(dropped.stats.idle_seconds, 0.1);
    assert_eq!(dropped.sleep_calls, 1);
}

#[test]
fn a_reset_discards_the_debt_and_the_window_but_not_the_counters() {
    let probe = duty_cycle(
        0.5,
        &[
            (WORK, 200_000),
            (RESET, 0),
            (IDLE, 0),
            (WORK, 100_000),
            (IDLE, 0),
        ],
    );
    // Only the second window's 100 ms is repaid; the first was reset away.
    assert_eq!(probe.stats.idle_seconds, 0.1);
    assert_eq!(probe.stats.compute_seconds, 0.3);
}

#[test]
fn unaccounted_host_time_separates_the_wall_share_from_the_observed_share() {
    // Two 200 ms windows at 50%, each fully repaid, with 400 ms of
    // CPU-only work in between: 400 ms of compute and 400 ms of idle over
    // a 1.2 s wall clock. `observed` echoes the setting back at 0.5;
    // `wall_share` is the 1/3 that says the run is CPU-bound and that no
    // duty cycle will free the compute its operator hoped to release.
    let probe = duty_cycle(
        0.5,
        &[
            (WORK, 200_000),
            (IDLE, 0),
            (IDLE, 0),
            (HOST, 400_000),
            (WORK, 200_000),
            (IDLE, 0),
            (IDLE, 0),
        ],
    );
    let compute = probe.stats.compute_seconds;
    let observed = compute / (compute + probe.stats.idle_seconds);
    let wall_share = compute / probe.stats.wall_seconds;
    assert!((observed - 0.5).abs() < 1e-9, "observed {observed}");
    assert!(
        wall_share < observed,
        "wall {wall_share} vs observed {observed}"
    );
    assert!(
        (wall_share - 1.0 / 3.0).abs() < 1e-9,
        "wall_share {wall_share}"
    );
}

#[test]
fn nothing_is_reported_before_the_first_accounted_window() {
    let probe = duty_cycle(0.5, &[(IDLE, 0)]);
    assert_eq!(probe.stats.compute_seconds, 0.0);
    assert_eq!(probe.stats.idle_seconds, 0.0);
    assert_eq!(probe.sleep_calls, 0);
}

#[test]
fn a_disabled_limiter_reads_no_clock_and_calls_no_sleeper() {
    // The zero-overhead property at this level. `1.0` is how the C ABI
    // spells "no limit", and a replay of a full script under it must leave
    // the fake clock and the fake sleeper untouched.
    let probe = duty_cycle(
        1.0,
        &[
            (WORK, 200_000),
            (IDLE, 0),
            (HOST, 900_000),
            (WORK, 200_000),
            (RESET, 0),
            (IDLE, 0),
        ],
    );
    assert_eq!(probe.clock_reads, 0);
    assert_eq!(probe.sleep_calls, 0);
    assert_eq!(probe.stats.compute_seconds, 0.0);
    assert_eq!(probe.stats.idle_seconds, 0.0);
    assert_eq!(probe.stats.wall_seconds, 0.0);
    assert_eq!(probe.stats.requested_fraction, 1.0);
    assert!(!probe.stats.active);
}

#[test]
fn an_out_of_range_duty_cycle_is_refused_at_the_c_boundary() {
    // Zero is not a spelling for pause: run control already has one.
    for fraction in [0.0_f32, -0.5, 1.5, f32::NAN, f32::INFINITY] {
        let mut probe = RetroDutyCycleProbe::default();
        // SAFETY: a null event pointer is legal for a zero-length script.
        let code = unsafe { retro_probe_duty_cycle(fraction, ptr::null(), 0, &mut probe) };
        assert_eq!(code, -1, "fraction {fraction} was accepted");
    }
    let mut probe = RetroDutyCycleProbe::default();
    // SAFETY: `probe` is a valid out-pointer; the script is deliberately malformed.
    let unknown = RetroDutyCycleEvent {
        kind: 99,
        micros: 0,
    };
    let code = unsafe { retro_probe_duty_cycle(0.5, &unknown, 1, &mut probe) };
    assert_eq!(code, -1);
    assert!(last_error().contains("event kind"));
}

#[test]
fn every_training_owned_decode_in_the_rollout_goes_through_the_limiter() {
    // A source-level coverage assertion, because a new raw `llama_decode`
    // in the generation core would be a silent hole in the duty cycle
    // rather than a compile error: generation and scoring would keep
    // running unthrottled while the report said the limiter was active.
    // The two lines the helper itself owns are the only exemption; probe,
    // preflight and calibration decodes live in other files and stay
    // unthrottled on purpose. The core lives in retro_gen_core.cpp since the
    // engine extraction; retro_rollout.cpp keeps only wrappers and must
    // hold no decode of its own.
    let core = include_str!("../runtime/src/retro_gen_core.cpp");
    // `llama_process` is the extended-batch spelling of the same decode, so
    // it is scanned too: a raw call of either spelling outside the two
    // limiter helpers would be a silent hole in the duty cycle.
    let raw: Vec<&str> = core
        .lines()
        .filter(|line| {
            (line.contains("llama_decode(") || line.contains("llama_process("))
                && !line.trim_start().starts_with("//")
        })
        .collect();
    assert_eq!(
        raw.len(),
        4,
        "raw decode/process calls outside gen_core::decode / decode_ext: {raw:#?}"
    );
    for line in &raw {
        assert!(
            line.contains("return llama_decode(ctx, batch);")
                || line.contains("const int status = llama_decode(ctx, batch);")
                || line.contains("return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, &batch);")
                || line.contains(
                    "const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, &batch);"
                ),
            "unexpected raw decode: {line}"
        );
    }
    let rollout = include_str!("../runtime/src/retro_rollout.cpp");
    let rollout_raw: Vec<&str> = rollout
        .lines()
        .filter(|line| {
            (line.contains("llama_decode(") || line.contains("llama_process("))
                && !line.trim_start().starts_with("//")
        })
        .collect();
    assert!(
        rollout_raw.is_empty(),
        "retro_rollout.cpp must delegate decodes to gen_core: {rollout_raw:#?}"
    );
}

/// One step of an expert-route script: `(event, layer, ids, n_expert_used,
/// row_stride)`, with `n_tokens` derived from the ids and the stride.
type RouteStep<'a> = (i32, i32, &'a [i32], i64, i64);

/// Replays an expert-route script through the engine's routing counter,
/// without a model; returns the probe and every layer's counts, in order.
fn expert_route(
    experts: &[u32],
    sample_every: u32,
    script: &[RouteStep<'_>],
) -> (RetroExpertRouteProbe, Vec<u32>) {
    let events: Vec<RetroExpertRouteEvent> = script
        .iter()
        .map(
            |&(event, layer, ids, n_expert_used, row_stride)| RetroExpertRouteEvent {
                event,
                layer,
                ids: if ids.is_empty() {
                    ptr::null()
                } else {
                    ids.as_ptr()
                },
                n_expert_used,
                n_tokens: if ids.is_empty() {
                    0
                } else {
                    (i64::try_from(ids.len()).expect("script ids fit in i64") - n_expert_used)
                        / row_stride
                        + 1
                },
                row_stride,
            },
        )
        .collect();
    let mut counts = vec![0_u32; experts.iter().map(|&n| n as usize).sum()];
    let mut probe = RetroExpertRouteProbe::default();
    // SAFETY: `experts`, `events` and the ids they point at outlive the
    // synchronous call; `probe` and `counts` are valid out-buffers of the
    // declared sizes.
    let code = unsafe {
        retro_probe_expert_route(
            experts.as_ptr(),
            experts.len(),
            sample_every,
            events.as_ptr(),
            events.len(),
            &mut probe,
            counts.as_mut_ptr(),
            counts.len(),
        )
    };
    assert_eq!(code, 0, "{}", last_error());
    (probe, counts)
}

const ROUTE_BEGIN: RouteStep<'static> = (RETRO_EXPERT_ROUTE_BEGIN, -1, &[], 0, 0);
const ROUTE_END: RouteStep<'static> = (RETRO_EXPERT_ROUTE_END, -1, &[], 0, 0);

#[test]
fn the_route_counter_samples_one_micro_batch_in_n() {
    let ubatch = [
        ROUTE_BEGIN,
        (RETRO_EXPERT_ROUTE_COPY, 0, &[1, 2][..], 2, 2),
        ROUTE_END,
    ];
    let script: Vec<_> = ubatch
        .iter()
        .copied()
        .cycle()
        .take(5 * ubatch.len())
        .collect();
    let (probe, counts) = expert_route(&[4], 2, &script);
    // Micro-batches 0, 2 and 4 are sampled.
    assert_eq!(probe.sampled, 3);
    assert_eq!(counts, [0, 3, 3, 0]);
    assert_eq!(probe.paths, [0, 3, 0]);
}

#[test]
fn the_route_counter_counts_repeats_across_strided_rows_once_per_layer() {
    // Two tokens of two experts each, rows four ids apart (an argsort view
    // over four experts): the ids past each row are not routed.
    let strided = [3, 3, 9, 9, 0, 3, 9, 9];
    let (probe, counts) = expert_route(
        &[4, 0, 4],
        1,
        &[
            ROUTE_BEGIN,
            (RETRO_EXPERT_ROUTE_SLOTS, 0, &strided[..6], 2, 4),
            // A second delivery of a layer in the same micro-batch is ignored.
            (RETRO_EXPERT_ROUTE_COPY, 0, &[1, 1][..], 2, 2),
            // Layer 1 has no routed banks.
            (RETRO_EXPERT_ROUTE_COPY, 1, &[0, 0][..], 2, 2),
            (RETRO_EXPERT_ROUTE_READBACK, 2, &[2, 1][..], 2, 2),
            ROUTE_END,
        ],
    );
    assert_eq!(counts, [1, 0, 0, 3, 0, 1, 1, 0]);
    assert_eq!(probe.paths, [1, 0, 1]);
}

#[test]
fn the_route_counter_drops_a_micro_batch_that_did_not_end_or_saw_a_bad_id() {
    let (probe, counts) = expert_route(
        &[4],
        1,
        &[
            // Failed micro-batch: no end, its ids go with the next begin.
            ROUTE_BEGIN,
            (RETRO_EXPERT_ROUTE_COPY, 0, &[0, 1][..], 2, 2),
            // An id out of range spoils the whole micro-batch.
            ROUTE_BEGIN,
            (RETRO_EXPERT_ROUTE_COPY, 0, &[2, 4][..], 2, 2),
            ROUTE_END,
            ROUTE_BEGIN,
            (RETRO_EXPERT_ROUTE_READBACK, 0, &[3, 3][..], 2, 2),
            ROUTE_END,
        ],
    );
    assert_eq!(probe.sampled, 3);
    assert_eq!(counts, [0, 0, 0, 2]);
    assert_eq!(probe.paths, [0, 0, 1]);
}

#[test]
fn the_route_probe_refuses_a_zero_period_and_a_mis_sized_buffer() {
    let experts = [4_u32];
    let mut counts = [0_u32; 3];
    let mut probe = RetroExpertRouteProbe::default();
    for (sample_every, n_counts) in [(0, 4), (1, 3)] {
        // SAFETY: the pointers are valid for the sizes passed; the call
        // refuses before reading a counts buffer it was told is too short.
        let code = unsafe {
            retro_probe_expert_route(
                experts.as_ptr(),
                experts.len(),
                sample_every,
                ptr::null(),
                0,
                &mut probe,
                counts.as_mut_ptr(),
                n_counts,
            )
        };
        assert_eq!(code, -1);
        assert!(
            last_error().contains("retro_probe_expert_route"),
            "{}",
            last_error()
        );
    }
}

#[test]
fn the_route_probe_accepts_an_empty_layer_list() {
    let mut probe = RetroExpertRouteProbe::default();
    let events = [RetroExpertRouteEvent {
        event: RETRO_EXPERT_ROUTE_BEGIN,
        layer: -1,
        ids: ptr::null(),
        n_expert_used: 0,
        n_tokens: 0,
        row_stride: 0,
    }];
    // SAFETY: a null layer list with zero layers and a null counts buffer
    // with zero counts describe the same empty model.
    let code = unsafe {
        retro_probe_expert_route(
            ptr::null(),
            0,
            1,
            events.as_ptr(),
            events.len(),
            &mut probe,
            ptr::null_mut(),
            0,
        )
    };
    assert_eq!(code, 0, "{}", last_error());
    assert_eq!(probe.sampled, 1);
    assert_eq!(probe.paths, [0, 0, 0]);
}

/// The (begin, end) ranges the paging advice hints for one bank.
fn expert_advise(base: u64, stride: u64, used: &[u8], page: u64) -> Vec<(u64, u64)> {
    let mut ranges = [0_u64; 2 * 8];
    let mut count = 0_usize;
    // SAFETY: `used` and `ranges` are valid for the lengths passed and
    // outlive the synchronous call.
    let code = unsafe {
        retro_probe_expert_advise(
            base,
            stride,
            used.as_ptr(),
            used.len(),
            page,
            ranges.as_mut_ptr(),
            ranges.len() / 2,
            &mut count,
        )
    };
    assert_eq!(code, 0, "{}", last_error());
    ranges[..2 * count]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[begin, end]| (begin, end))
        .collect()
}

#[test]
fn the_advice_hints_each_run_of_experts_widened_to_pages() {
    // Page-sized experts: each run is exactly its experts.
    assert_eq!(
        expert_advise(0x10000, 0x1000, &[1, 1, 0, 1, 0, 0, 1, 1], 0x1000),
        [(0x10000, 0x12000), (0x13000, 0x14000), (0x16000, 0x18000)]
    );
    // Experts smaller than a page: runs widened onto a shared page merge,
    // runs pages apart do not.
    assert_eq!(
        expert_advise(0x10000, 0x600, &[1, 0, 1, 0, 0, 0, 0, 0], 0x1000),
        [(0x10000, 0x12000)]
    );
    assert_eq!(
        expert_advise(0x10000, 0x600, &[1, 0, 0, 0, 0, 0, 0, 1], 0x1000),
        [(0x10000, 0x11000), (0x12000, 0x13000)]
    );
    // An unaligned base widens outwards on both sides.
    assert_eq!(
        expert_advise(0x10800, 0x1000, &[0, 1, 0, 0], 0x1000),
        [(0x11000, 0x13000)]
    );
    assert!(expert_advise(0x10000, 0x1000, &[0, 0, 0], 0x1000).is_empty());
}

#[test]
fn the_advise_probe_refuses_a_bad_page_and_a_short_buffer() {
    let used = [1_u8, 0, 1];
    let mut ranges = [0_u64; 2];
    let mut count = 0_usize;
    for (page, n_max, expected) in [(0, 1, -1), (0x1800, 1, -1), (0x1000, 1, -2)] {
        // SAFETY: `ranges` holds `n_max` pairs; the other pointers are valid.
        let code = unsafe {
            retro_probe_expert_advise(
                0,
                0x1000,
                used.as_ptr(),
                used.len(),
                page,
                ranges.as_mut_ptr(),
                n_max,
                &mut count,
            )
        };
        assert_eq!(code, expected, "{}", last_error());
    }
    assert_eq!(count, 2, "the count is reported even when it does not fit");
}

#[test]
fn c_struct_layouts_match_the_published_header() {
    // Keep these values in sync with runtime/include/retro_lora_train.h.
    // A layout drift can otherwise turn a valid Rust configuration into
    // unrelated C++ options without a compiler error.
    assert_eq!(size_of::<RetroExpertRouteEvent>(), 40);
    assert_eq!(offset_of!(RetroExpertRouteEvent, ids), 8);
    assert_eq!(offset_of!(RetroExpertRouteEvent, row_stride), 32);
    assert_eq!(size_of::<RetroExpertRouteProbe>(), 32);
    assert_eq!(size_of::<RetroExpertAdviseStats>(), 40);

    assert_eq!(size_of::<RetroLoraConfig>(), 40);
    assert_eq!(align_of::<RetroLoraConfig>(), 8);
    assert_eq!(offset_of!(RetroLoraConfig, target_patterns), 16);
    assert_eq!(offset_of!(RetroLoraConfig, dtype), 32);

    assert_eq!(size_of::<RetroTrainConfig>(), 176);
    assert_eq!(align_of::<RetroTrainConfig>(), 8);
    assert_eq!(offset_of!(RetroTrainConfig, generation_concurrency), 16);
    assert_eq!(offset_of!(RetroTrainConfig, kv_dtype), 24);
    assert_eq!(offset_of!(RetroTrainConfig, learning_rate), 36);
    assert_eq!(offset_of!(RetroTrainConfig, warmup_steps), 56);
    assert_eq!(offset_of!(RetroTrainConfig, device), 68);
    assert_eq!(offset_of!(RetroTrainConfig, chunked_ce_seq_chunk), 80);
    assert_eq!(
        offset_of!(RetroTrainConfig, chunked_ce_offload_logsoftmax),
        84
    );
    assert_eq!(offset_of!(RetroTrainConfig, checkpoint_every_n_layers), 88);
    // checkpoint_dtype lands in what was tail padding, so the struct size is
    // unchanged; the `size_of::<RetroTrainConfig>()` assertion guards this.
    assert_eq!(offset_of!(RetroTrainConfig, checkpoint_dtype), 92);
    // require_gpu_resident opened a new 8-byte tail slot (one bool plus
    // padding), increasing the struct size from 96 to 104 bytes.
    assert_eq!(offset_of!(RetroTrainConfig, require_gpu_resident), 96);
    // generation_batch lands in that slot's remaining padding, so the
    // struct size is unchanged; the size assertion guards this layout.
    assert_eq!(offset_of!(RetroTrainConfig, generation_batch), 100);
    // The slot ending at 104 was already full, so the shuffle pair opens
    // two more: the bool alone in one because the u64 seed behind it forces
    // 8-byte alignment. That is what took the struct from 104 to 120.
    assert_eq!(offset_of!(RetroTrainConfig, shuffle_dataset), 104);
    // `optimizer` costs nothing: the three bytes after that bool were
    // padding the u64 seed forced anyway, so it lands at 108 and
    // `shuffle_seed` does not move. `trainable` did open a new tail slot,
    // which is what took the struct from 120 to 128.
    assert_eq!(offset_of!(RetroTrainConfig, optimizer), 108);
    assert_eq!(offset_of!(RetroTrainConfig, shuffle_seed), 112);
    assert_eq!(offset_of!(RetroTrainConfig, trainable), 120);
    // The optimizer-specific tail. `trainable` left four bytes of padding
    // at 124, which is where the first Muon float lands, so the block below
    // costs what it holds and nothing for alignment until `muon_nesterov`,
    // whose three trailing bytes the next i32 would have forced anyway.
    assert_eq!(offset_of!(RetroTrainConfig, muon_momentum), 124);
    assert_eq!(offset_of!(RetroTrainConfig, muon_ns_steps), 136);
    assert_eq!(offset_of!(RetroTrainConfig, muon_nesterov), 140);
    assert_eq!(offset_of!(RetroTrainConfig, gefen_variant), 144);
    assert_eq!(offset_of!(RetroTrainConfig, gefen_eps), 160);
    // master_weights lands in the tail padding after gefen_eps, so the
    // struct size is unchanged.
    assert_eq!(offset_of!(RetroTrainConfig, master_weights), 164);
    // master_weights filled the slot ending at 168, so generation_kv_dtype
    // opens a new one: the struct goes from 168 to 176, four bytes of it
    // tail padding.
    assert_eq!(offset_of!(RetroTrainConfig, generation_kv_dtype), 168);

    assert_eq!(size_of::<RetroScoringStats>(), 48);
    assert_eq!(align_of::<RetroScoringStats>(), 8);
    assert_eq!(offset_of!(RetroScoringStats, scored_positions), 32);

    assert_eq!(size_of::<RetroGenerationStats>(), 56);
    assert_eq!(align_of::<RetroGenerationStats>(), 8);
    assert_eq!(offset_of!(RetroGenerationStats, prefilled_tokens), 24);
    assert_eq!(offset_of!(RetroGenerationStats, reused_tokens), 32);

    // The engine config is versioned by struct_size, so its layout is part
    // of the ABI like every other caller-filled struct here. `kv_unified`
    // was appended after `verbose` as a u32: callers compiled against the
    // older 40-byte layout pass struct_size 40, the runtime reads only
    // that prefix and keeps the default.
    assert_eq!(size_of::<RetroEngineConfig>(), 64);
    assert_eq!(align_of::<RetroEngineConfig>(), 8);
    assert_eq!(offset_of!(RetroEngineConfig, struct_size), 0);
    assert_eq!(offset_of!(RetroEngineConfig, n_ctx), 4);
    assert_eq!(offset_of!(RetroEngineConfig, n_seq_max), 8);
    assert_eq!(offset_of!(RetroEngineConfig, n_batch), 12);
    assert_eq!(offset_of!(RetroEngineConfig, n_ubatch), 16);
    assert_eq!(offset_of!(RetroEngineConfig, kv_dtype), 20);
    assert_eq!(offset_of!(RetroEngineConfig, flash_attn), 24);
    assert_eq!(offset_of!(RetroEngineConfig, device), 28);
    assert_eq!(offset_of!(RetroEngineConfig, threads), 32);
    assert_eq!(offset_of!(RetroEngineConfig, verbose), 36);
    assert_eq!(offset_of!(RetroEngineConfig, kv_unified), 40);
    assert_eq!(offset_of!(RetroEngineConfig, expert_placement), 44);
    assert_eq!(offset_of!(RetroEngineConfig, expert_host_layers), 48);
    assert_eq!(offset_of!(RetroEngineConfig, expert_device_cache_bytes), 56);

    // The expert bank and cache-stats contracts, pinned like the others.
    assert_eq!(size_of::<RetroExpertBankDesc>(), 272);
    assert_eq!(offset_of!(RetroExpertBankDesc, role), 4);
    assert_eq!(offset_of!(RetroExpertBankDesc, tensor), 24);
    assert_eq!(size_of::<RetroExpertCacheGroup>(), 32);
    assert_eq!(offset_of!(RetroExpertCacheGroup, device_bytes), 16);
    assert_eq!(offset_of!(RetroExpertCacheGroup, n_pinned), 24);
    assert_eq!(offset_of!(RetroExpertCacheGroup, pin_limit), 28);
    assert_eq!(size_of::<RetroExpertCacheStats>(), 624);
    assert_eq!(offset_of!(RetroExpertCacheStats, pin), 72);
    assert_eq!(offset_of!(RetroExpertCacheStats, pin_revoked), 96);
    assert_eq!(offset_of!(RetroExpertCacheStats, n_groups), 104);
    assert_eq!(offset_of!(RetroExpertCacheStats, groups), 112);

    // These introspection structs are caller-allocated C values, so their
    // layout is part of the ABI. The fixed name arrays remain at the end so
    // numeric fields can be added without moving either string.
    assert_eq!(size_of::<RetroModelInfo>(), 232);
    assert_eq!(align_of::<RetroModelInfo>(), 8);
    assert_eq!(offset_of!(RetroModelInfo, n_params), 64);
    assert_eq!(offset_of!(RetroModelInfo, architecture), 99);
    assert_eq!(offset_of!(RetroModelInfo, dominant_weight_type), 163);

    assert_eq!(size_of::<RetroModelCapabilities>(), 8);
    assert_eq!(align_of::<RetroModelCapabilities>(), 4);
    assert_eq!(
        offset_of!(RetroModelCapabilities, shared_prefix_packed_training),
        4
    );

    assert_eq!(size_of::<RetroPreflightSummary>(), 88);
    assert_eq!(align_of::<RetroPreflightSummary>(), 8);
    assert_eq!(
        offset_of!(RetroPreflightSummary, active_device_fallback_nodes),
        8
    );
    assert_eq!(offset_of!(RetroPreflightSummary, graph_fingerprint), 16);

    assert_eq!(size_of::<RetroTransferRates>(), 56);
    assert_eq!(align_of::<RetroTransferRates>(), 8);
    assert_eq!(
        offset_of!(RetroTransferRates, pinned_h2d_bytes_per_second),
        16
    );
    assert_eq!(offset_of!(RetroTransferRates, pinned_is_pageable), 48);

    assert_eq!(size_of::<RetroMemoryReport>(), 216);
    assert_eq!(align_of::<RetroMemoryReport>(), 8);
    assert_eq!(offset_of!(RetroMemoryReport, trainable_parameter_bytes), 48);
    // The three placement booleans fit the padding the single `lora_on_host`
    // once occupied: `device_bytes` is the assertion that pins the layout.
    assert_eq!(
        offset_of!(RetroMemoryReport, trainable_parameters_are_model_subset),
        72
    );
    assert_eq!(offset_of!(RetroMemoryReport, base_trainable_on_host), 74);
    assert_eq!(offset_of!(RetroMemoryReport, device_bytes), 80);
    assert_eq!(offset_of!(RetroMemoryReport, device_memory_samples), 136);
    assert_eq!(offset_of!(RetroMemoryReport, checkpoint_count), 144);
    assert_eq!(
        offset_of!(RetroMemoryReport, checkpoint_total_span_nodes),
        208
    );

    assert_eq!(size_of::<RetroSamplingParams>(), 16);
    assert_eq!(offset_of!(RetroSamplingParams, max_new_tokens), 8);
    assert_eq!(size_of::<RetroSftDataset>(), 32);

    // The step-wise API structs: caller-filled rows are versioned by
    // struct_size like every other caller-filled struct, and the output
    // structs are pinned so the runtime and this crate cannot drift.
    assert_eq!(size_of::<RetroStepRow>(), 64);
    assert_eq!(align_of::<RetroStepRow>(), 8);
    assert_eq!(offset_of!(RetroStepRow, struct_size), 0);
    assert_eq!(offset_of!(RetroStepRow, request), 4);
    assert_eq!(offset_of!(RetroStepRow, slot), 8);
    assert_eq!(offset_of!(RetroStepRow, tokens), 16);
    assert_eq!(offset_of!(RetroStepRow, n), 24);
    assert_eq!(offset_of!(RetroStepRow, pos0), 28);
    assert_eq!(offset_of!(RetroStepRow, sample), 32);
    assert_eq!(offset_of!(RetroStepRow, sampling), 36);
    assert_eq!(offset_of!(RetroStepRow, n_top_logprobs), 52);
    assert_eq!(offset_of!(RetroStepRow, adapter), 56);
    assert_eq!(size_of::<RetroAdapterRowsInfo>(), 32);
    assert_eq!(align_of::<RetroAdapterRowsInfo>(), 8);
    assert_eq!(offset_of!(RetroAdapterRowsInfo, max_rank), 8);
    assert_eq!(offset_of!(RetroAdapterRowsInfo, stacked_bytes), 16);
    assert_eq!(offset_of!(RetroAdapterRowsInfo, unpadded_bytes), 24);
    assert_eq!(size_of::<RetroStepOutRow>(), 20);
    assert_eq!(align_of::<RetroStepOutRow>(), 4);
    assert_eq!(offset_of!(RetroStepOutRow, struct_size), 0);
    assert_eq!(offset_of!(RetroStepOutRow, token), 4);
    assert_eq!(offset_of!(RetroStepOutRow, logprob), 8);
    assert_eq!(offset_of!(RetroStepOutRow, n_top), 12);
    assert_eq!(offset_of!(RetroStepOutRow, forced), 16);
    assert_eq!(offset_of!(RetroStepOutRow, sampled), 17);

    // The v2 step structs, pinned the same way: sizes and offsets computed
    // from the C layout (64-bit, 8-byte pointers).
    assert_eq!(size_of::<RetroSamplingParamsV2>(), 72);
    assert_eq!(align_of::<RetroSamplingParamsV2>(), 8);
    assert_eq!(offset_of!(RetroSamplingParamsV2, struct_size), 0);
    assert_eq!(offset_of!(RetroSamplingParamsV2, temperature), 4);
    assert_eq!(offset_of!(RetroSamplingParamsV2, top_p), 8);
    assert_eq!(offset_of!(RetroSamplingParamsV2, max_new_tokens), 12);
    assert_eq!(offset_of!(RetroSamplingParamsV2, seed), 16);
    assert_eq!(offset_of!(RetroSamplingParamsV2, top_k), 20);
    assert_eq!(offset_of!(RetroSamplingParamsV2, min_p), 24);
    assert_eq!(offset_of!(RetroSamplingParamsV2, repeat_penalty), 28);
    assert_eq!(offset_of!(RetroSamplingParamsV2, frequency_penalty), 32);
    assert_eq!(offset_of!(RetroSamplingParamsV2, presence_penalty), 36);
    assert_eq!(offset_of!(RetroSamplingParamsV2, penalty_window), 40);
    assert_eq!(offset_of!(RetroSamplingParamsV2, n_logit_bias), 44);
    assert_eq!(offset_of!(RetroSamplingParamsV2, logit_bias_ids), 48);
    assert_eq!(offset_of!(RetroSamplingParamsV2, logit_bias_values), 56);
    assert_eq!(offset_of!(RetroSamplingParamsV2, grammar), 64);
    assert_eq!(size_of::<RetroStepRowV2>(), 128);
    assert_eq!(align_of::<RetroStepRowV2>(), 8);
    assert_eq!(offset_of!(RetroStepRowV2, struct_size), 0);
    assert_eq!(offset_of!(RetroStepRowV2, request), 4);
    assert_eq!(offset_of!(RetroStepRowV2, slot), 8);
    assert_eq!(offset_of!(RetroStepRowV2, tokens), 16);
    assert_eq!(offset_of!(RetroStepRowV2, n), 24);
    assert_eq!(offset_of!(RetroStepRowV2, pos0), 28);
    assert_eq!(offset_of!(RetroStepRowV2, sample), 32);
    assert_eq!(offset_of!(RetroStepRowV2, sampling), 40);
    assert_eq!(offset_of!(RetroStepRowV2, n_top_logprobs), 112);
    assert_eq!(offset_of!(RetroStepRowV2, want_logprob), 116);
    assert_eq!(offset_of!(RetroStepRowV2, adapter), 120);
    assert_eq!(size_of::<RetroStepOutRowV2>(), 24);
    assert_eq!(align_of::<RetroStepOutRowV2>(), 4);
    assert_eq!(offset_of!(RetroStepOutRowV2, struct_size), 0);
    assert_eq!(offset_of!(RetroStepOutRowV2, token), 4);
    assert_eq!(offset_of!(RetroStepOutRowV2, logprob), 8);
    assert_eq!(offset_of!(RetroStepOutRowV2, n_top), 12);
    assert_eq!(offset_of!(RetroStepOutRowV2, forced), 16);
    assert_eq!(offset_of!(RetroStepOutRowV2, sampled), 17);
    assert_eq!(offset_of!(RetroStepOutRowV2, sampled_logprob), 20);
    assert_eq!(RETRO_TOOL_GRAMMAR_UNAVAILABLE, -2);
    assert_eq!(size_of::<RetroEngineMemoryInfo>(), 40);
    assert_eq!(align_of::<RetroEngineMemoryInfo>(), 8);
    assert_eq!(offset_of!(RetroEngineMemoryInfo, struct_size), 0);
    assert_eq!(offset_of!(RetroEngineMemoryInfo, n_slots), 4);
    assert_eq!(offset_of!(RetroEngineMemoryInfo, cells_total), 8);
    assert_eq!(offset_of!(RetroEngineMemoryInfo, cells_used), 16);
    assert_eq!(offset_of!(RetroEngineMemoryInfo, kv_bytes), 24);
    assert_eq!(offset_of!(RetroEngineMemoryInfo, recurrent_bytes), 32);
    // `n_topk` is appended, and lands in the tail padding the 40-byte layout
    // already carried, so the struct keeps its size. The offset assertion is
    // what pins that; the size alone would not have noticed the field.
    assert_eq!(size_of::<RetroWeightedDataset>(), 40);
    assert_eq!(offset_of!(RetroWeightedDataset, n_ctx), 32);
    assert_eq!(offset_of!(RetroWeightedDataset, n_topk), 36);
    assert_eq!(size_of::<RetroPackedSequenceBatch>(), 72);
    assert_eq!(offset_of!(RetroPackedSequenceBatch, n_sequences), 64);
    assert_eq!(offset_of!(RetroPackedSequenceBatch, n_topk), 68);

    // The inventory contract. The name array is the first field so its
    // length is what the offsets below pin: a header that widened
    // RETRO_TENSOR_NAME_MAX without this crate following would move every
    // numeric field and be read as garbage shapes, not as a size mismatch.
    assert_eq!(size_of::<RetroTensorDesc>(), 248);
    assert_eq!(align_of::<RetroTensorDesc>(), 8);
    assert_eq!(offset_of!(RetroTensorDesc, ne), 128);
    assert_eq!(offset_of!(RetroTensorDesc, n_elements), 160);
    assert_eq!(offset_of!(RetroTensorDesc, storage_id), 176);
    assert_eq!(offset_of!(RetroTensorDesc, type_name), 184);

    // The optimizer slot contract, pinned the same way and for the same
    // reason: the two name arrays come first, so a header that resized
    // either one without this crate following would move `ne` and be read
    // as a shape rather than as a size mismatch.
    assert_eq!(size_of::<RetroOptimizerSlot>(), 304);
    assert_eq!(align_of::<RetroOptimizerSlot>(), 8);
    assert_eq!(offset_of!(RetroOptimizerSlot, slot), 128);
    assert_eq!(offset_of!(RetroOptimizerSlot, type_name), 192);
    assert_eq!(offset_of!(RetroOptimizerSlot, ne), 256);
    assert_eq!(offset_of!(RetroOptimizerSlot, n_elements), 288);
    assert_eq!(offset_of!(RetroOptimizerSlot, n_bytes), 296);

    // `graph_ready` sits in the padding beside `has_persistent_state` and the three
    // AdamW coefficients are a tail addition, so nothing before them moved:
    // `optimizer` at 12 pins that, and the size catches a header resized on
    // one side.
    assert_eq!(offset_of!(RetroOptimizerState, has_persistent_state), 8);
    assert_eq!(offset_of!(RetroOptimizerState, graph_ready), 9);
    assert_eq!(offset_of!(RetroOptimizerState, optimizer), 12);
    assert_eq!(offset_of!(RetroOptimizerState, last_learning_rate), 48);
    assert_eq!(offset_of!(RetroOptimizerState, adamw_beta1), 52);
    assert_eq!(offset_of!(RetroOptimizerState, adamw_eps), 60);
    // The variant opens a new 8-byte tail slot, and the per-optimizer
    // coefficients fill it and four more.
    assert_eq!(offset_of!(RetroOptimizerState, gefen_variant), 64);
    assert_eq!(offset_of!(RetroOptimizerState, muon_momentum), 68);
    assert_eq!(offset_of!(RetroOptimizerState, muon_nesterov), 84);
    assert_eq!(offset_of!(RetroOptimizerState, gefen_beta1), 88);
    assert_eq!(offset_of!(RetroOptimizerState, gefen_block_size), 100);
    assert_eq!(size_of::<RetroOptimizerState>(), 104);

    assert_eq!(offset_of!(RetroDecisionPrompt, tokens), 0);
    assert_eq!(offset_of!(RetroDecisionPrompt, n_tokens), 8);
    assert_eq!(offset_of!(RetroDecisionPrompt, reads), 16);
    assert_eq!(offset_of!(RetroDecisionPrompt, n_reads), 24);
    assert_eq!(offset_of!(RetroDecisionPrompt, column), 32);
    assert_eq!(offset_of!(RetroDecisionPrompt, pointer), 36);
    assert_eq!(offset_of!(RetroDecisionPrompt, label_groups), 40);
    assert_eq!(offset_of!(RetroDecisionPrompt, n_label_groups), 48);
    assert_eq!(offset_of!(RetroDecisionPrompt, n_scores), 56);
    assert_eq!(size_of::<RetroDecisionPrompt>(), 64);

    assert_eq!(offset_of!(RetroGroupedBatch, tokens), 0);
    assert_eq!(offset_of!(RetroGroupedBatch, positions), 8);
    assert_eq!(offset_of!(RetroGroupedBatch, seq_ids), 16);
    assert_eq!(offset_of!(RetroGroupedBatch, outputs), 24);
    assert_eq!(offset_of!(RetroGroupedBatch, n_tokens), 32);
    assert_eq!(offset_of!(RetroGroupedBatch, n_groups), 40);
    assert_eq!(offset_of!(RetroGroupedBatch, n_opt_max), 44);
    assert_eq!(offset_of!(RetroGroupedBatch, rows), 48);
    assert_eq!(offset_of!(RetroGroupedBatch, columns), 56);
    assert_eq!(offset_of!(RetroGroupedBatch, targets), 64);
    assert_eq!(offset_of!(RetroGroupedBatch, inv_temperature), 72);
    assert_eq!(offset_of!(RetroGroupedBatch, accumulation_steps), 76);
    assert_eq!(offset_of!(RetroGroupedBatch, pointer_rows), 80);
    assert_eq!(size_of::<RetroGroupedBatch>(), 88);
}

#[test]
fn decision_entry_points_refuse_a_null_engine() {
    let mut needed = 0_usize;
    // SAFETY: a null engine is refused before any pointer is read.
    let code =
        unsafe { retro_engine_decision_info(ptr::null_mut(), ptr::null_mut(), 0, &mut needed) };
    assert_eq!((code, last_error().as_str()), (-1, "engine is required"));
    let mut score = 0.0_f32;
    // SAFETY: as above.
    let code = unsafe {
        retro_engine_decide(
            ptr::null_mut(),
            RETRO_DECIDE_MARKER_COLUMN,
            ptr::null(),
            0,
            1,
            &mut score,
            1,
        )
    };
    assert_eq!((code, last_error().as_str()), (-1, "engine is required"));
}

/// A named template is rendered over its context alone, keys in the
/// order given: no messages, no bos/eos token.
#[test]
fn a_template_renders_over_its_context_alone() {
    let source = CString::new(
        "{{ id }}|{% for key, value in state.items() %}{{ key }}={{ value }};{% endfor %}\
         |{{ bos_token is defined }}",
    )
    .unwrap();
    let context = CString::new(r#"{"id": "q", "state": {"z": 1, "a": 2}}"#).unwrap();
    let mut needed = 0_usize;
    // SAFETY: both strings outlive the synchronous calls; the second call
    // gets a buffer of the size the first one reported plus the NUL.
    let code = unsafe {
        retro_template_render_context(
            source.as_ptr(),
            context.as_ptr(),
            ptr::null_mut(),
            0,
            &mut needed,
        )
    };
    assert_eq!(code, 0, "{}", last_error());
    let mut buffer = vec![0_u8; needed + 1];
    let code = unsafe {
        retro_template_render_context(
            source.as_ptr(),
            context.as_ptr(),
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            &mut needed,
        )
    };
    assert_eq!(code, 0, "{}", last_error());
    assert_eq!(
        std::str::from_utf8(&buffer[..needed]).unwrap(),
        "q|z=1;a=2;|False"
    );

    let not_object = CString::new("[1]").unwrap();
    // SAFETY: as above.
    let code = unsafe {
        retro_template_render_context(
            source.as_ptr(),
            not_object.as_ptr(),
            ptr::null_mut(),
            0,
            &mut needed,
        )
    };
    assert_eq!(
        (code, last_error().as_str()),
        (-1, "the template context must be a JSON object")
    );
}

#[test]
fn v2_step_structs_default_to_a_null_grammar_and_zeroed_fields() {
    let sampling = RetroSamplingParamsV2::default();
    assert_eq!(sampling.struct_size, 0);
    assert!(sampling.grammar.is_null());
    assert!(sampling.logit_bias_ids.is_null());
    assert!(sampling.logit_bias_values.is_null());
    let row = RetroStepRowV2::default();
    assert_eq!(row.struct_size, 0);
    assert!(row.tokens.is_null());
    assert!(!row.sample);
    assert_eq!(row.adapter, 0);
    assert!(row.sampling.grammar.is_null());
    let out = RetroStepOutRowV2::default();
    assert_eq!(out.struct_size, 0);
    assert_eq!(out.token, 0);
    assert_eq!(out.sampled, 0);
    assert_eq!(out.sampled_logprob, 0.0);
}

#[test]
fn grammar_from_json_schema_round_trips_and_rejects_invalid_input() {
    let grammar = Grammar::from_json_schema(
        r#"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#,
    )
    .expect("a small object schema converts");
    let gbnf = grammar.gbnf();
    assert!(!gbnf.is_empty());
    assert!(gbnf.contains("root"), "GBNF names its root rule: {gbnf}");

    assert!(Grammar::from_json_schema("not json at all").is_err());
    assert!(Grammar::from_json_schema(r#"{"type":"definitely-not-a-type"}"#).is_err());
    assert!(Grammar::from_gbnf("").is_err());
}

#[test]
fn grammar_from_gbnf_keeps_the_text_and_json_object_is_any_json() {
    let grammar = Grammar::from_gbnf("root ::= \"a\"").expect("non-empty GBNF is accepted");
    assert_eq!(grammar.gbnf(), "root ::= \"a\"");

    let json = Grammar::json_object();
    let gbnf = json.gbnf();
    // The embedded grammars/json.gbnf names its value rule.
    assert!(
        gbnf.contains("root"),
        "any-JSON grammar has a root rule: {gbnf}"
    );
    assert!(
        gbnf.contains("value"),
        "any-JSON grammar has a value rule: {gbnf}"
    );
}

/// `retro_read_tensor_inventory` on its error paths only, for the same
/// reason as the model-info test below: no model is loaded, so its contract
/// belongs in the ABI lane. That contract is the required out-pointers, and
/// a buffer shorter than the count refused rather than truncated.
#[test]
fn tensor_inventory_requires_its_out_pointers() {
    let mut version = 0_u32;
    let mut count = usize::MAX;
    let missing = CString::new("does-not-exist.gguf").expect("path");
    unsafe {
        assert_eq!(
            retro_read_tensor_inventory(ptr::null(), &mut version, ptr::null_mut(), 0, &mut count),
            -1
        );
        assert_eq!(last_error(), "model_path is required");

        assert_eq!(
            retro_read_tensor_inventory(
                missing.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut count
            ),
            -1
        );
        assert_eq!(last_error(), "out_version and out_count are required");

        assert_eq!(
            retro_read_tensor_inventory(
                missing.as_ptr(),
                &mut version,
                ptr::null_mut(),
                0,
                ptr::null_mut()
            ),
            -1
        );
        assert_eq!(last_error(), "out_version and out_count are required");

        // A path that does not resolve fails on the load, after the version
        // has been published: a caller learns the schema it would have got.
        assert_eq!(
            retro_read_tensor_inventory(
                missing.as_ptr(),
                &mut version,
                ptr::null_mut(),
                0,
                &mut count
            ),
            -1
        );
    }
    assert_eq!(version, TENSOR_INVENTORY_VERSION);
    assert_eq!(count, 0);
}

/// `retro_read_model_info` on its error paths only: no model is loaded, so
/// this belongs in the `abi` lane alongside the other contract checks. A
/// blank path and a null out-pointer must both fail with a message rather
/// than write through a null pointer or half-fill the struct.
#[test]
fn model_info_rejects_blank_paths_and_null_outputs() {
    let mut info = RetroModelInfo::default();
    let empty = CString::new("").expect("empty path");
    let missing = CString::new("does-not-exist.gguf").expect("path");
    unsafe {
        assert_eq!(retro_read_model_info(ptr::null(), 0, &mut info), -1);
        assert_eq!(last_error(), "model_path is required");

        assert_eq!(retro_read_model_info(empty.as_ptr(), 0, &mut info), -1);
        assert_eq!(last_error(), "model_path is required");

        assert_eq!(
            retro_read_model_info(missing.as_ptr(), 0, ptr::null_mut()),
            -1
        );
        assert_eq!(last_error(), "out_info is required");
    }
    // A rejected call must not have written anything.
    assert_eq!(info.n_layer, 0);
    assert_eq!(info.architecture[0], 0);
}

#[test]
fn backend_list_obeys_the_two_pass_string_contract() {
    let mut needed = usize::MAX;
    unsafe {
        assert_eq!(retro_backend_list(ptr::null_mut(), 0, &mut needed), 0);
    }
    assert_ne!(needed, usize::MAX);

    let mut too_small = vec![b'x'; needed];
    let mut reported = 0;
    unsafe {
        assert_eq!(
            retro_backend_list(
                too_small.as_mut_ptr().cast(),
                too_small.len(),
                &mut reported
            ),
            -2
        );
    }
    assert_eq!(reported, needed);
    assert!(too_small.iter().all(|&byte| byte == b'x'));
    assert_eq!(last_error(), "output buffer is too small");

    let mut buffer = vec![0_u8; needed + 1];
    unsafe {
        assert_eq!(
            retro_backend_list(buffer.as_mut_ptr().cast(), buffer.len(), &mut reported),
            0
        );
    }
    assert_eq!(reported, needed);
    assert_eq!(buffer[needed], 0);
    assert_eq!(
        CStr::from_bytes_with_nul(&buffer).unwrap().to_bytes().len(),
        needed
    );

    unsafe {
        assert_eq!(retro_backend_list(ptr::null_mut(), 0, ptr::null_mut()), -1);
    }
    assert_eq!(last_error(), "out_n_bytes is required");
}

#[test]
fn gpu_runtime_probe_never_reports_success_without_a_registered_gpu() {
    let has_gpu = unsafe {
        let mut needed = 0;
        if retro_backend_list(ptr::null_mut(), 0, &mut needed) != 0 || needed == 0 {
            false
        } else {
            let mut buffer = vec![0_u8; needed + 1];
            let mut reported = 0;
            retro_backend_list(buffer.as_mut_ptr().cast(), buffer.len(), &mut reported) == 0
                && CStr::from_bytes_with_nul(&buffer)
                    .map(|list| {
                        list.to_string_lossy()
                            .lines()
                            .any(|line| line.starts_with("gpu\t"))
                    })
                    .unwrap_or(false)
        }
    };
    let probe = unsafe { retro_gpu_runtime_probe() };
    if !has_gpu {
        assert_eq!(probe, -1);
    }
}

#[test]
fn null_trainer_is_rejected_consistently_by_export_families() {
    let mut count = 0_usize;
    let mut token = 0_i32;
    let mut width = 0_u32;
    let mut step = 0_u64;
    let mut metrics = RetroTrainMetrics::default();
    let mut eval_metrics = RetroEvalMetrics::default();
    let mut timing = RetroOptimizerTiming::default();
    let mut memory = RetroOptimizerMemory::default();
    let mut scoring = RetroScoringStats::default();
    let mut generation = RetroGenerationStats::default();
    let mut duty_cycle = RetroDutyCycleStats::default();
    let mut state = RetroOptimizerState::default();
    let mut slot = RetroOptimizerSlot::default();
    let mut tensor = RetroTensorDesc::default();
    let mut bytes = 0_usize;
    let text = CString::new("x").unwrap();
    let sampling = RetroSamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        max_new_tokens: 1,
        seed: 0,
    };

    let mut is_eog = false;

    unsafe {
        assert_null_trainer(retro_trainer_load_lora(ptr::null_mut(), text.as_ptr()));
        assert_null_trainer(retro_trainer_vocab_size(ptr::null_mut(), &mut width));
        assert_null_trainer(retro_trainer_is_eog_token(ptr::null_mut(), 0, &mut is_eog));
        assert_null_trainer(retro_trainer_context_size(ptr::null_mut(), &mut width));
        assert_null_trainer(retro_trainer_set_lora_enabled(ptr::null_mut(), false));
        assert_null_trainer(retro_trainer_train_tokens(
            ptr::null_mut(),
            ptr::null(),
            0,
            &mut metrics,
        ));
        assert_null_trainer(retro_trainer_eval_sft(
            ptr::null_mut(),
            ptr::null(),
            &mut eval_metrics,
        ));
        assert_null_trainer(retro_trainer_generate_continuous_batch(
            ptr::null_mut(),
            ptr::null(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut count,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_set_reasoning_budget(ptr::null_mut(), -1));
        assert_null_trainer(retro_trainer_tokenize_text(
            ptr::null_mut(),
            text.as_ptr(),
            ptr::null_mut(),
            0,
            &mut count,
        ));
        assert_null_trainer(retro_trainer_detokenize(
            ptr::null_mut(),
            ptr::null(),
            0,
            false,
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_create_lora(ptr::null_mut(), ptr::null()));
        assert_null_trainer(retro_trainer_format_chat(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            0,
            false,
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_format_chat_messages(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            false,
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        let mut supports = false;
        assert_null_trainer(retro_trainer_chat_template_supports_tools(
            ptr::null_mut(),
            &mut supports,
        ));
        assert_null_trainer(retro_trainer_tool_call_parser(
            ptr::null_mut(),
            ptr::null(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        // retro_chat_parse_assistant takes no trainer, so the null it has
        // to refuse is the parser blob.
        assert_eq!(
            retro_chat_parse_assistant(
                ptr::null(),
                0,
                text.as_ptr(),
                ptr::null_mut(),
                0,
                &mut bytes,
            ),
            -1
        );
        assert_eq!(last_error(), "tool-call parser blob is required");
        // Same refusal on the partial entry point.
        assert_eq!(
            retro_chat_parse_assistant_partial(
                ptr::null(),
                0,
                text.as_ptr(),
                ptr::null_mut(),
                0,
                &mut bytes,
            ),
            -1
        );
        assert_eq!(last_error(), "tool-call parser blob is required");
        assert_null_trainer(retro_trainer_describe_lora(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_generate_batch(
            ptr::null_mut(),
            ptr::null(),
            0,
            &sampling,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut count,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_score_tokens(
            ptr::null_mut(),
            ptr::null(),
            0,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_score_token_suffix(
            ptr::null_mut(),
            ptr::null(),
            0,
            0,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_top_logprobs_suffix(
            ptr::null_mut(),
            ptr::null(),
            0,
            0,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            0,
        ));
        assert_null_trainer(retro_trainer_score_token_suffix_batch(
            ptr::null_mut(),
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
            &mut count,
        ));
        assert_null_trainer(retro_trainer_hidden_states(
            ptr::null_mut(),
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
        ));
        assert_null_trainer(retro_trainer_hidden_size(ptr::null_mut(), &mut width));
        assert_null_trainer(retro_trainer_score_token_suffix_and_hidden_states(
            ptr::null_mut(),
            ptr::null(),
            0,
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            0,
        ));
        assert_null_trainer(retro_trainer_train_sft(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            &mut metrics,
            None,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_train_weighted(
            ptr::null_mut(),
            ptr::null(),
            0,
            &mut metrics,
            None,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_train_packed_sequences(
            ptr::null_mut(),
            ptr::null(),
            0,
            1,
            &mut metrics,
            None,
            ptr::null_mut(),
        ));
        assert_null_trainer(retro_trainer_train_preflight(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_backend_report(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_capability_report(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_lora_candidate_targets(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_optimizer_timing(ptr::null_mut(), &mut timing));
        assert_null_trainer(retro_trainer_optimizer_memory(ptr::null_mut(), &mut memory));
        assert_null_trainer(retro_trainer_scoring_stats(ptr::null_mut(), &mut scoring));
        assert_null_trainer(retro_trainer_set_max_gpu_duty_cycle(ptr::null_mut(), 0.5));
        assert_null_trainer(retro_trainer_duty_cycle_stats(
            ptr::null_mut(),
            &mut duty_cycle,
        ));
        assert_null_trainer(retro_trainer_generation_stats(
            ptr::null_mut(),
            &mut generation,
        ));
        assert_null_trainer(retro_trainer_advance_scheduler_steps(
            ptr::null_mut(),
            0,
            &mut step,
        ));
        assert_null_trainer(retro_trainer_set_learning_rate(ptr::null_mut(), 1.0e-4));
        assert_null_trainer(retro_trainer_save_lora(ptr::null_mut(), text.as_ptr()));
        assert_null_trainer(retro_trainer_optimizer_state(ptr::null_mut(), &mut state));
        assert_null_trainer(retro_trainer_restore_optimizer_state(
            ptr::null_mut(),
            &state,
        ));
        assert_null_trainer(retro_trainer_set_resume_point(ptr::null_mut(), 0));
        assert_null_trainer(retro_trainer_prepare_optimizer(ptr::null_mut()));
        assert_null_trainer(retro_trainer_marked_parameter_count(
            ptr::null_mut(),
            &mut count,
        ));
        assert_null_trainer(retro_trainer_marked_parameter_info(
            ptr::null_mut(),
            0,
            &mut tensor,
        ));
        assert_null_trainer(retro_trainer_marked_parameter_read(
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            0,
        ));
        assert_null_trainer(retro_trainer_parameter_gradient_info(
            ptr::null_mut(),
            0,
            &mut tensor,
        ));
        assert_null_trainer(retro_trainer_parameter_gradient_read(
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            0,
        ));
        assert_null_trainer(retro_trainer_state_slot_count(
            ptr::null_mut(),
            &mut count,
            &mut count,
        ));
        assert_null_trainer(retro_trainer_state_slot_info(
            ptr::null_mut(),
            SLOT_SCOPE_PARAMETER,
            0,
            &mut slot,
        ));
        assert_null_trainer(retro_trainer_state_slot_read(
            ptr::null_mut(),
            SLOT_SCOPE_PARAMETER,
            0,
            0,
            ptr::null_mut(),
            0,
        ));
        assert_null_trainer(retro_trainer_state_slot_write(
            ptr::null_mut(),
            SLOT_SCOPE_SHARED,
            text.as_ptr(),
            text.as_ptr(),
            0,
            ptr::null(),
            0,
        ));
        assert_null_trainer(retro_trainer_save_trainable(ptr::null_mut(), text.as_ptr()));
        assert_null_trainer(retro_trainer_load_trainable(ptr::null_mut(), text.as_ptr()));
        assert_null_trainer(retro_trainer_save_model(ptr::null_mut(), text.as_ptr()));
        assert_null_trainer(retro_trainer_rng_state(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_set_rng_state(ptr::null_mut(), text.as_ptr()));
        assert_null_trainer(retro_trainer_model_signature(
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut bytes,
        ));
        assert_null_trainer(retro_trainer_eos_token(ptr::null_mut(), &mut token));
    }
}

#[test]
fn engine_creation_rejects_a_truncated_config_before_reading_its_fields() {
    let path = CString::new("definitely-not-a-model.gguf").unwrap();
    let header = Box::new(size_of::<u32>() as u32);
    // SAFETY: the allocation contains the complete struct_size prefix. The
    // versioned ABI must reject it before reading any subsequent field.
    let engine = unsafe { retro_engine_new(path.as_ptr(), (&*header as *const u32).cast()) };
    assert!(engine.is_null());
    assert!(last_error().contains("struct_size is too small"));
}

#[test]
fn engine_creation_validates_native_dimensions_before_loading_a_model() {
    let path = CString::new("definitely-not-a-model.gguf").unwrap();
    let base = RetroEngineConfig::default();
    for config in [
        RetroEngineConfig {
            n_ctx: u32::MAX,
            ..base
        },
        RetroEngineConfig {
            n_batch: u32::MAX,
            ..base
        },
        RetroEngineConfig {
            n_ubatch: u32::MAX,
            n_batch: u32::MAX,
            ..base
        },
        RetroEngineConfig {
            threads: u32::MAX,
            ..base
        },
        RetroEngineConfig {
            n_seq_max: 257,
            ..base
        },
        RetroEngineConfig {
            n_ctx: 1,
            n_seq_max: 2,
            ..base
        },
        RetroEngineConfig {
            n_seq_max: 65,
            n_batch: 64,
            n_ubatch: 64,
            ..base
        },
    ] {
        // SAFETY: both pointers remain valid for this synchronous call.
        let engine = unsafe { retro_engine_new(path.as_ptr(), &config) };
        assert!(engine.is_null());
        let error = last_error();
        assert!(
            error.contains("int32_t") || error.contains("n_seq_max"),
            "{error}"
        );
    }
}

#[test]
fn trainer_creation_validates_config_before_loading_a_model() {
    let path = CString::new("definitely-not-a-model.gguf").unwrap();
    let invalid = RetroTrainConfig {
        n_ctx: 0,
        n_batch: 128,
        n_ubatch: 32,
        n_seq_max: 1,
        generation_concurrency: 1,
        fast_generation_context: false,
        kv_dtype: 0,
        threads: 0,
        epochs: 1,
        learning_rate: 1.0e-4,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        lr_scheduler: 0,
        warmup_steps: 0,
        verbose: false,
        device: 1,
        chunked_cross_entropy: false,
        chunked_ce_tiles: 8,
        chunked_ce_seq_chunk: 0,
        chunked_ce_offload_logsoftmax: false,
        gradient_checkpointing: false,
        checkpoint_every_n_layers: 1,
        checkpoint_dtype: 0,
        require_gpu_resident: false,
        generation_batch: 0,
        shuffle_dataset: true,
        optimizer: 0,
        shuffle_seed: 42,
        trainable: 0,
        muon_momentum: 0.0,
        muon_ns_epsilon: 0.0,
        muon_fallback_learning_rate: 0.0,
        muon_ns_steps: 0,
        muon_nesterov: true,
        gefen_variant: RETRO_GEFEN_SHARED_V,
        gefen_block_size: 0,
        gefen_beta1: 0.0,
        gefen_beta2: 0.0,
        gefen_eps: 0.0,
        master_weights: 0,
        generation_kv_dtype: 0,
    };
    unsafe {
        assert!(retro_trainer_new(path.as_ptr(), &invalid).is_null());
    }
    assert_eq!(last_error(), "n_ctx must be greater than zero");

    // A null config selects the C++ defaults. It must get as far as model
    // loading, rather than failing a default-value validation check.
    unsafe {
        assert!(retro_trainer_new(path.as_ptr(), ptr::null()).is_null());
    }
    assert!(!last_error().contains("must be greater than zero"));
}
