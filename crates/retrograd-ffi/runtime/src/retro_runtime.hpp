#pragma once

#include "retro_lora_train.h"
#include "retro_duty_cycle.hpp"

#include "ggml-backend.h"
#include "ggml-rir/ggml-rir.h"
#include "ggml-opt.h"
#include "gguf.h"
#include "llama-adapter.h"
#include "llama-adapter-rows.h"
#include "llama.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>

#include <map>
#include <memory>
#include <string>
#include <vector>

#ifndef RETRO_LLAMA_CPP_COMMIT
#define RETRO_LLAMA_CPP_COMMIT "unknown"
#endif

#ifndef RETRO_LLAMA_CPP_UPSTREAM_COMMIT
#define RETRO_LLAMA_CPP_UPSTREAM_COMMIT "unknown"
#endif

namespace retro {

extern thread_local std::string g_last_error;

// The half-precision parameter storages an update step can be probed for, as
// the row index of trainer_state::cap_opt_step_dtypes. F32 is the floor and is
// deliberately absent: every step writes it.
enum retro_opt_step_dtype {
    RETRO_OPT_STEP_DTYPE_F16 = 0,
    RETRO_OPT_STEP_DTYPE_BF16 = 1,
    RETRO_OPT_STEP_DTYPE_COUNT = 2,
};

// The matrix row a ggml type occupies, or -1 for a type no row describes
// (F32 included).
int opt_step_dtype_index(ggml_type type);

// The ggml type a matrix row stands for.
ggml_type opt_step_dtype_of(int index);

struct llama_model_deleter {
    void operator()(llama_model * model) const;
};

struct llama_context_deleter {
    void operator()(llama_context * ctx) const;
};

struct llama_adapter_lora_deleter {
    void operator()(llama_adapter_lora * adapter) const;
};

struct ggml_opt_dataset_deleter {
    void operator()(ggml_opt_dataset * dataset) const;
};

struct ggml_opt_result_deleter {
    void operator()(ggml_opt_result * result) const;
};

struct gguf_context_deleter {
    void operator()(gguf_context * ctx) const;
};

struct llama_batch_ext_deleter {
    void operator()(llama_batch_ext * batch) const;
};

// Opaque: the parsed jinja program lives in retro_chat_template.cpp so jinja
// headers don't leak into every translation unit that includes this header.
struct chat_template_state;
struct chat_template_state_deleter {
    void operator()(chat_template_state * state) const;
};

using model_ptr = std::unique_ptr<llama_model, llama_model_deleter>;
using context_ptr = std::unique_ptr<llama_context, llama_context_deleter>;
using lora_adapter_ptr = std::unique_ptr<llama_adapter_lora, llama_adapter_lora_deleter>;
using dataset_ptr = std::unique_ptr<ggml_opt_dataset, ggml_opt_dataset_deleter>;
using opt_result_ptr = std::unique_ptr<ggml_opt_result, ggml_opt_result_deleter>;
using gguf_context_ptr = std::unique_ptr<gguf_context, gguf_context_deleter>;
using chat_template_state_ptr = std::unique_ptr<chat_template_state, chat_template_state_deleter>;
using batch_ext_ptr = std::unique_ptr<llama_batch_ext, llama_batch_ext_deleter>;


// A reasoning budget as token sequences, derived from the template the way
// llama-server derives it: the tags its chat parser declares, tokenized with
// special tokens parsed. `active` is false while the budget is unlimited.
struct reasoning_budget_plan {
    bool resolved = false;
    bool active = false;
    int32_t budget = -1;
    std::vector<int32_t> start;
    std::vector<std::vector<int32_t>> ends;
    // Forced in place of the model's tokens once the budget is spent: the
    // first end tag.
    std::vector<int32_t> forced;
    // Length of the generation prompt in tokens. That many prompt tokens are
    // replayed into the budget before sampling, so a prompt that already opened
    // the reasoning block (Qwen3.5 under `enable_thinking`) starts counting.
    size_t n_prompt_tail = 0;
};

// One reasoning-budget state machine (the fork's common_reasoning_budget_*),
// movable but not copyable. Used per row by the batched generators and per
// request by the step-wise API; the method definitions live in
// retro_gen_core.cpp, next to the sampler oracle they share.
class budget_machine {
public:
    budget_machine() = default;
    budget_machine(const llama_vocab * vocab, const reasoning_budget_plan * plan);
    ~budget_machine();
    budget_machine(const budget_machine &) = delete;
    budget_machine & operator=(const budget_machine &) = delete;
    budget_machine(budget_machine && other) noexcept;
    budget_machine & operator=(budget_machine && other) noexcept;

    bool active() const { return sampler_ != nullptr; }

    // Replays the end of the prompt (its last plan->n_prompt_tail tokens) so a
    // prompt that already opened the reasoning block starts the machine
    // counting, and one that closed it starts it done.
    void prime(const int32_t * prompt, size_t n_prompt);
    // The token to emit in place of `sampled`, and whether the budget forced it.
    int32_t next(int32_t sampled, bool & forced);

private:
    const int32_t * closing_tag_end(const int32_t * from, const int32_t * to) const;
    void accept(int32_t token);

    const reasoning_budget_plan * plan_ = nullptr;
    llama_sampler * sampler_ = nullptr;
    // Position in plan_->forced, which the machine keeps to itself.
    size_t force_pos_ = 0;
};

// Per-request state of the step-wise generation API (retro_*_step): the sampler
// RNG and the reasoning-budget machine, keyed by a caller-chosen request id and
// deliberately independent of the KV slot - a request keeps its state across
// slot reassignments and releases it with retro_*_request_free. Owned by the
// trainer_state / engine_state that outlives the calls.
struct step_request_state {
    std::mt19937 rng;
    bool seeded = false;
    budget_machine budget;
    // The plan the machine was built from, so a budget change between step
    // calls is detected and the machine rebuilt.
    reasoning_budget_plan plan_snapshot {};
    bool plan_known = false;
    bool primed = false;
    // The last decoded input tokens, buffered while unprimed so the budget
    // machine can be primed exactly as the batched generators prime from the
    // prompt tail.
    std::vector<int32_t> prompt_tail;
    // v2 rows only: the accepted tokens of this request, which the repetition
    // penalties see (the last penalty_window of them; 0 = all of them).
    std::vector<int32_t> history;
    // v2 rows only: the grammar sampler built from the row's retro_grammar
    // handle, rebuilt when the GBNF text changes. Owned here, so erasing the
    // table entry (retro_*_request_free) releases it.
    llama_sampler * grammar = nullptr;
    std::string grammar_gbnf;

    step_request_state() = default;
    ~step_request_state() {
        if (grammar) {
            llama_sampler_free(grammar);
        }
    }
    step_request_state(const step_request_state &) = delete;
    step_request_state & operator=(const step_request_state &) = delete;
};

struct step_request_table {
    std::map<int32_t, step_request_state> requests;
};

// A reusable llama_batch_ext for step calls, rebuilt when the target context
// changes, so batch storage can be reused across steps.
struct step_batch_cache {
    llama_context * ctx = nullptr;
    batch_ext_ptr batch;
    // The batch for `target`, created on first use and reused after.
    llama_batch_ext * get(llama_context * target);
};

// Chat-template, tool-call-parser and reasoning-budget state of one loaded
// model, shared by every owner of a generation core (trainer_state and the
// engine alike) so the renderer, the parser derivation and the budget have a
// single signature. `model` is not owned; it is set once the model is loaded.
struct chat_model_state {
    llama_model * model = nullptr;
    // Lexed/parsed once per owner (the model's chat template never changes for
    // its lifetime) and reused across every format_chat call.
    chat_template_state_ptr chat_template_cache;
    // The named templates of the model (`tokenizer.chat_template.<name>`),
    // parsed on first use, and the sources set in place of one of them. An
    // entry made from an override is replaced only by another override or by
    // clearing it.
    std::map<std::string, chat_template_state_ptr> named_templates;
    // Extra variables handed to the chat template on every render, as a JSON
    // object, empty for none. Parser derivation reads the same ones (see
    // resolve_derivation_variables).
    std::string chat_template_variables;
    // Serialized PEG tool-call parser and the catalog it was derived from. The
    // generated grammar may name the tools, so the catalog is the cache key and
    // not merely a detail: a parser built for one catalog does not read another.
    // Cleared by set_chat_template_variables: the variables are part of the
    // derivation as much as the catalog is.
    std::string tool_call_parser_cache;
    std::string tool_call_parser_tools;
    // Tokens a reasoning block may run before the runtime forces its end tag;
    // -1 lets the model decide, which is llama.cpp's default too.
    int32_t reasoning_budget = -1;
    // What the budget needs from the template, derived on first use and
    // dropped whenever the variables or the budget change.
    reasoning_budget_plan reasoning_plan;
};

// Prefix-cache bookkeeping for one generation context, owned by the state that
// outlives the generation calls (trainer_state or the engine state) and handed
// to gen_core by pointer. `slots[slot]` is exactly the tokens occupying
// positions `0..slots[slot].size()` of that sequence. The invariant is the
// whole design: it is what lets the next call decide, by comparing tokens,
// that a prompt extends what is already resident and that only the tail has
// to be decoded. Every path that can break it - an explicit clear, a weight
// change, an error - goes through forget_bookkeeping, because a stale entry is
// not a slow cache but a wrong one: it would attend over cells computed for
// other tokens, or under other weights.
struct gen_cache {
    std::vector<std::vector<int32_t>> slots;
    // Last call that touched each slot, for the eviction order. A rollout with
    // more live trajectories than the context has sequences has to lose some;
    // losing the least recently extended one costs one prefill, and losing a
    // trajectory that is still advancing every turn would cost one per turn.
    std::vector<uint64_t> used_at;
    uint64_t clock = 0;
    // Monotonic counters of that reuse, reported by
    // retro_trainer_generation_stats / retro_engine_generation_stats. Lifetime
    // totals, differenced by the caller around one update.
    retro_generation_stats stats {};

    void forget_bookkeeping() {
        for (auto & resident : slots) {
            resident.clear();
        }
        std::fill(used_at.begin(), used_at.end(), 0);
    }
};

// The ambient execution policy of a gen_core's owner. The core itself knows
// nothing about who owns it: the trainer lends its duty-cycle limiter and
// device capabilities, the engine passes none.
// Per-row LoRA selection on one context. The owner keeps the routed adapters
// under ids that are never reused, so a reload never answers to the id of the
// generation it replaced; the context holds them stacked (llama-adapter-rows.h)
// and a step row's adapter field picks one through `route_of`:
//   0                       the context's own adapter set (the default)
//   RETRO_STEP_ADAPTER_BASE  no adapter at all
//   id > 0                  the routed adapter loaded under that id
struct lora_row_router {
    struct entry {
        lora_adapter_ptr adapter;
        float scale = 1.0f;
    };
    std::map<int32_t, entry> adapters;
    int32_t next_id = 1;
    // A routed set (possibly empty) is installed on the context, and
    // `route_of` maps every loaded id to its stacked slot.
    bool installed = false;
    std::map<int32_t, int32_t> route_of;
    // What the batched generators and scorers decode under (every sequence
    // of their decodes), with the step-row values: 0 keeps the context's own
    // adapter set and adds nothing to their graphs. Step rows carry their own.
    int32_t default_adapter = 0;
};

// The route of a step-row adapter value; the id must be loaded.
inline int32_t lora_router_route(const lora_row_router & router, int32_t adapter) {
    return adapter <= 0 ? adapter : router.route_of.at(adapter);
}

// Copies `source` into a new adapter owning its own tensors on the same
// buffer types, so later updates of `source` leave the copy as it was.
lora_adapter_ptr clone_lora_adapter(llama_model * model, const llama_adapter_lora & source);

// Restacks every routed adapter of `router` on `ctx` (an empty set when none
// is loaded). On failure the context keeps no routed set and the error is set.
bool lora_router_install(lora_row_router & router, llama_context * ctx);

// Bytes of the routed stacks on `ctx` (padding included) and the max rank.
void lora_router_info(llama_context * ctx, retro_adapter_rows_info & out);

struct gen_core_env {
    // Null means unthrottled: exactly `llama_decode(ctx, batch)`.
    duty_cycle_limiter * duty_cycle = nullptr;
    bool gpu_active = false;
    bool cap_device_sampling = false;
    bool cap_device_logprobs = false;
    // Scoring counters of the owner, null when the owner does not report them.
    retro_scoring_stats * scoring_stats = nullptr;
    // The owner's per-row adapters; null refuses any step row adapter but 0.
    lora_row_router * lora_router = nullptr;
};

struct trainer_state {
    std::string model_path;
    retro_train_config train_config {};
    model_ptr model;
    context_ptr ctx;
    // Dedicated multi-sequence inference context. The optimizer context stays
    // single-sequence because llama_opt interprets its total KV width as one
    // training datapoint.
    context_ptr generation_ctx;
    lora_adapter_ptr adapter;
    // Per-row adapters of the generation context (frozen snapshots of
    // `adapter`), beside the trained one the context applies by default.
    lora_row_router generation_rows;
    bool has_lora = false;
    bool loaded_lora = false;
    // The resolved base trainable set, as names, owned here for the trainer's
    // whole lifetime: `opt_param_filter_trainable` reads it from the optimizer's
    // callback, which llama.cpp invokes with only the userdata pointer, so a
    // borrowed buffer would be a dangling one by the time the graph is built.
    // Empty for a LoRA run, and empty until retro_trainer_set_trainable_base()
    // has been called - which, for a base-weight policy, is an error rather
    // than an empty selection.
    std::vector<std::string> trainable_base;
    bool trainable_base_set = false;
    // Which optimizer owns each marked parameter, by canonical name. Empty
    // means the run's own optimizer owns everything.
    std::vector<std::pair<std::string, int32_t>> optimizer_assignment;
    // loaded adapter validated and its tensors flagged as optimizer params
    bool lora_promoted = false;
    // llama_opt_init ran (it must run exactly once per context)
    bool opt_created = false;
    // optimizer ready for training: opt context created and preflight passed
    bool opt_initialized = false;
    // training-graph preflight cache; missing < 0 means it has not run yet
    int32_t preflight_missing = -1;
    std::string preflight_report;
    uint32_t lora_rank = 0;
    float lora_alpha = 0.0f;
    int32_t lora_dtype = RETRO_LORA_DTYPE_F32;
    std::vector<std::string> target_patterns;
    ggml_opt_optimizer_params optimizer_params {};
    // Results persist across calls; datasets are synchronous caller-owned views.
    opt_result_ptr weighted_train_result_cache;
    opt_result_ptr weighted_eval_result_cache;
    bool training_failed = false; // backend failure requires a new trainer
    uint64_t scheduler_step = 0;
    uint64_t scheduler_total_steps = 0;
    // Checkpoint resume point. When active, the SFT epoch loop starts at
    // `resume_epoch` and keeps the restored scheduler step instead of
    // restarting the schedule from zero.
    uint32_t resume_epoch = 0;
    bool resume_active = false;
    float last_learning_rate = 0.0f;
    int32_t requested_device = 0;
    bool gpu_active = false;
    int32_t n_gpu_layers = 0;
    uint32_t effective_threads = 0;
    std::string backend_name = "CPU";
    // The ggml registry the active device belongs to ("CPU", "MTL", "CUDA",
    // "Vulkan"), as ggml_backend_reg_name spells it. `backend_name` above is a
    // device diagnostic; per-backend claims key on this one.
    std::string backend_registry = "CPU";
    // How the weights were actually loaded: "mapped" (read-only, shared with
    // the page cache) or "owned" (copied into writable buffers). A base-weight
    // policy forces the second, and this is where a report can say so - the
    // difference is invisible in every other field and decides whether an
    // optimizer step can write a base tensor at all.
    std::string weight_storage = "mapped";
    int32_t effective_kv_dtype = RETRO_KV_DTYPE_F32;
    std::string training_kv_status = "not_requested";
    // Active-device training capabilities, resolved from ggml supports_op probes
    // at load time rather than from the backend name. `backend_name` is reserved
    // for diagnostics; these decide behavior.
    bool cap_flash_attn_back = false;
    bool cap_device_sampling = false;
    // Whether the behavior scorer can gather log p(target) inside the decode
    // graph instead of pulling an n_vocab logits row per scored position.
    bool cap_device_logprobs = false;
    // Whether the active device can run each optimizer's update step on a
    // parameter of each half-precision storage, probed with
    // ggml_backend_dev_supports_op at load time: "AdamW writes F16" is a
    // statement about one backend's kernel, not about ggml. Indexed by
    // [RETRO_OPT_STEP_DTYPE_*][RETRO_OPTIMIZER_*]. F32 is not a row: every
    // step writes it.
    bool cap_opt_step_dtypes[RETRO_OPT_STEP_DTYPE_COUNT][4] = {};
    // Whether the active device can run the run's own update step at all, on
    // an F32 parameter. AdamW and SGD are everywhere; a Gefen step is two ops
    // this build has written for the CPU alone, and a mutation must never be
    // answered by a fallback backend - the state the fallback updates is a
    // copy, and the real slot would stay stale. Refused at preflight, which is
    // why the probe is here and not inside the step.
    bool cap_opt_step_device = true;
    // The per-element update this run's half-precision base tensors receive,
    // in ulps of their own store, weighted by element count. Negative until
    // the preflight computes it, or when nothing is stepped.
    float base_step_ulps = -1.0f;
    // Micro-batch the training context was actually built with. Equal to the
    // requested n_ubatch unless the load-time finiteness probe escalated it.
    uint32_t effective_ubatch = 0;
    std::string ubatch_finite_status = "not_probed";
    // Whether this (model, device) pair may train on packed multi-sequence
    // micro-batches: llama_model_supports_packed_seq() for the graph,
    // downgraded by the load-time equivalence probe for the driver.
    bool cap_packed_seq_training = false;
    std::string packed_seq_status = "not_probed";
    // Recurrent-state rollback: what the derivation asked for and what
    // llama_context ended up applying (llama_n_rs_seq).
    std::string recurrent_rollback_status = "0 (not derived)";
    uint32_t effective_rs_seq = 0;
    // Whether the active device runs the fused sparse cross-entropy pair for
    // this model's head. Only consulted when chunked_cross_entropy is set, but
    // resolved unconditionally so the report can warn before the option is.
    bool cap_fused_sparse_ce = false;
    // Number of training-graph nodes the preflight saw the active GPU decline
    // (forward + backward). Zero once the preflight has run and found none;
    // meaningless before it runs (preflight_missing < 0).
    int32_t preflight_device_fallbacks = 0;
    // Monotonic counters of the shared-prefix behavior scorer, reported by
    // retro_trainer_scoring_stats. Accumulated for the trainer's lifetime so a
    // caller can attribute one update by differencing two snapshots.
    retro_scoring_stats scoring_stats {};
    // Prefix-cache bookkeeping of the *generation* context, owned here so it
    // outlives the individual generation calls and is handed to gen_core.
    // See gen_cache for the invariant.
    gen_cache generation_cache;
    // Per-request state and reusable extended batch of the step-wise API on
    // the generation context (retro_trainer_generation_step & co.).
    step_request_table step_requests;
    step_batch_cache step_batch;
    // Execution policy, not training geometry: how much of its own wall time
    // this trainer is allowed to spend waiting on submitted GPU work, so
    // another workload can use the device in between. Disabled unless
    // retro_trainer_set_max_gpu_duty_cycle asked for it, and inert on a CPU
    // backend. Its owner is this state; the rollout sites reach it through the
    // `trainer_state &` they already take, and the optimizer callback - whose
    // vendored signature has no user-data slot - through the `thread_local`
    // step_progress pointer that is already there. One owner, two access paths.
    duty_cycle_limiter duty_cycle;
    std::string lora_description_cache;
    std::string backend_report_cache;
    // llama_opt_memory sample count folded into backend_report_cache when it was
    // rendered. Those measurements move during training while nothing else in the
    // report does, so structural invalidation alone would keep serving the first
    // step's numbers. The counter is the right key rather than any single value:
    // it increments on every sample, so an unchanged counter is the only proof
    // that *none* of device_used / peak / scratch / scratch_peak has moved.
    uint64_t backend_report_memory_samples = 0;
    std::string capability_report_cache;
    // RIR counters as they stood when this trainer was created. The counters
    // themselves are process-wide, so the capability report differences against
    // this to answer "what did *this* trainer do" rather than inheriting a
    // previous trainer's coverage.
    ggml_rir_counters rir_baseline {};
    // Derived from the loaded model's tensor table alone, so this value never
    // goes stale and is deliberately left out of
    // invalidate_report_caches().
    std::string lora_candidate_targets_cache;
    // Chat-template / parser / reasoning-budget state of the loaded model,
    // shared with the engine through chat_model_state. `chat.model` is set
    // once the model is loaded.
    chat_model_state chat;
    // Generation of the weights/adapters the generation context's resident KV
    // was computed under: bumped by forget_generation_kv() - optimizer step,
    // weight import, adapter change - so a prefix cache keyed on it can drop
    // every entry tied to superseded weights.
    uint64_t generation_weights_version = 0;
    // Whether the generation context's KV pool is unified, as requested when
    // the contexts were built. With a unified pool a seq_cp of any position
    // range is metadata-only; a partitioned pool only supports
    // whole-sequence copies.
    bool generation_kv_unified = true;

    // Single owner of report-cache coherence: every mutation that can change
    // any report calls this. Recomputing a still-valid report is harmless,
    // serving a stale one is not.
    void invalidate_report_caches() {
        lora_description_cache.clear();
        backend_report_cache.clear();
        capability_report_cache.clear();
    }

    // Single owner of generation-KV coherence. Called by every mutation that
    // can invalidate a resident prefix: a cleared context, and - the one that
    // is easy to miss - any change to the weights. A prefix decoded under the
    // adapter of update N is not the prefix of update N+1, and reusing it would
    // sample from a model that no longer exists rather than merely sample
    // badly.
    // The cells go with the bookkeeping. A slot whose record is empty but whose
    // cells are still allocated is not wrong - the next placement removes the
    // sequence before decoding into it - but it is only removed when that slot
    // is claimed again, and a unified cache prices every attention row over its
    // whole occupied span, so cells nobody will extend would keep taxing every
    // decode step until the next full clear. Metadata only: a sequence that
    // starts over in a cell is zeroed by the graph, never by a memset, which is
    // the same property the per-slot eviction already relies on.
    void forget_generation_kv() {
        if (generation_ctx) {
            if (llama_memory_t memory = llama_get_memory(generation_ctx.get())) {
                llama_memory_clear(memory, false);
            }
        }
        generation_cache.forget_bookkeeping();
        generation_weights_version += 1;
    }

};

void set_error(std::string message);
void clear_error();
bool is_blank(const char * value);
void ensure_backend_initialized();
void configure_runtime_logging(bool verbose);
retro_train_config default_train_config();
const char * device_kind_name(int32_t device);
const char * trainable_policy_name(int32_t policy);
bool validate_train_config(const retro_train_config & config);
trainer_state * checked(retro_trainer * trainer);
std::string join_patterns(const std::vector<std::string> & patterns);
int copy_string_out(const std::string & text, char * buffer, size_t n_buffer, size_t * out_n_bytes);

// Copies a name into a fixed-size contract field, NUL included, and fails when
// it does not fit. A truncated name is not a shorter name: it is a name that
// identifies the wrong tensor, so the refusal is the behaviour.
bool copy_fixed_field(const std::string & value, char * field, size_t capacity);

// Zero-copy sibling of copy_string_out with the identical two-call contract: a
// null/empty buffer only reports the required size, a short buffer fails with
// -2, and successful writes are NUL-terminated. render(destination, capacity)
// writes at most capacity bytes and returns the full untruncated size in
// bytes, or a negative value on failure (reported as render_error).
template <typename Render>
int render_string_out(
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes,
        const char * render_error,
        Render && render) {
    // Checked here rather than only at each entry point, the way
    // copy_string_out does: a caller that forgets the check gets a clean
    // refusal instead of a write through a null pointer.
    if (!out_n_bytes) {
        set_error("out_n_bytes is required");
        return -1;
    }
    char * destination = buffer && n_buffer > 0 ? buffer : nullptr;
    const int32_t capacity = destination
            ? static_cast<int32_t>(std::min<size_t>(n_buffer - 1, INT32_MAX))
            : 0;
    const int32_t needed = render(destination, capacity);
    if (needed < 0) {
        set_error(render_error);
        return -1;
    }
    *out_n_bytes = static_cast<size_t>(needed);
    if (!destination) {
        return 0;
    }
    if (needed > capacity) {
        set_error("output buffer is too small");
        return -2;
    }
    destination[needed] = '\0';
    return 0;
}

// Replaces chat-template variables; null or `{}` clears them. Reserved keys are rejected.
int set_chat_template_variables(chat_model_state & chat, const char * variables_json);

// Validates configured variables: null or empty for none, which leaves
// `out_validated` empty. False, with the error set, on a non-object, a reserved
// key, or an `enable_thinking` that is not a boolean.
bool validate_template_variables(const char * variables_json, std::string & out_validated);

// The variables a parser derivation hands llama.cpp: the configured ones, with
// `enable_thinking` always set. llama.cpp always defines that variable, while
// retrograd renders the template's own default when it is unset; so when it is
// unset, it is set to whichever of true and false renders the generation
// prompt the unset variable renders. The parser then starts from the prompt a
// rollout actually ends with. False, with the error set, when neither does.
bool resolve_derivation_variables(chat_model_state & chat, std::string & out_variables);
bool resolve_derivation_variables_source(
        const char * template_src,
        const char * variables_json,
        std::string & out_variables);

// Sets the reasoning budget (-1 for none) and derives its plan eagerly, so a
// template with no reasoning block is refused here rather than ignored later.
int set_reasoning_budget(chat_model_state & chat, int32_t budget);

// The plan of the current budget, derived on first use (defined in
// retro_chat_parser.cpp). Null, with the error set, when it cannot be derived.
const reasoning_budget_plan * resolve_reasoning_budget(chat_model_state & chat);

// Renders `messages` through the model's own tokenizer.chat_template by
// actually executing its Jinja program (defined in retro_chat_template.cpp),
// rather than matching it against a fixed list of known template families.
// Follows the render_string_out two-call contract.
int render_chat_template(
        chat_model_state & chat,
        const char * const * roles,
        const char * const * contents,
        size_t n_messages,
        bool add_assistant,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Same renderer, given the messages as a JSON array instead of parallel
// role/content arrays, so a message can carry the structured fields a chat
// template expects of it (tool_call_id, name, tool_calls) and the tool catalog
// can be passed as `tools`. `tools_json` may be null.
int render_chat_messages(
        chat_model_state & chat,
        const char * messages_json,
        const char * tools_json,
        bool add_assistant,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Same renderer over a template given as source rather than taken from a
// model, so a `.jinja` fixture can be rendered without a GGUF. `bos_token` and
// `eos_token` render empty, there being no vocabulary to draw them from.
int render_chat_template_source(
        const char * template_src,
        const char * messages_json,
        const char * tools_json,
        const char * variables_json,
        bool add_assistant,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Renders the template of the model named `name` (`tokenizer.chat_template.<name>`)
// over `context_json`, a JSON object whose entries are the template's only
// globals: no messages, no bos/eos token, no generation prompt. This is how
// llama-server renders the `systemone` template of a decision model. Object
// keys keep the order of `context_json`. Follows the render_string_out
// two-call contract.
int render_named_template(
        chat_model_state & chat,
        const char * name,
        const char * context_json,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Sets the source rendered under `name` in place of the model's own, or, with
// a null source, goes back to the model's. The source is parsed here, so a
// template that does not parse is refused before any render.
int set_named_template(chat_model_state & chat, const char * name, const char * source);

// render_named_template over a template given as source, without a model.
int render_template_source_context(
        const char * template_src,
        const char * context_json,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// The names of the model's named templates, in key order, and whether it
// has a default one (`tokenizer.chat_template`).
std::vector<std::string> model_template_names(const llama_model * model, bool * out_has_default);

// Opens a GGUF mapped, host-only and without a context: its metadata, its
// vocabulary and its tensor list, for the price of a page table.
model_ptr load_model_metadata_only(const char * model_path);

// What a model declares about its decision head, as a JSON object; see
// retro_read_decision_info in retro_lora_train.h for the fields.
std::string describe_decision_model(const llama_model * model);

// Whether the GGUF at `model_path` declares `<arch>.decision.type`, read from
// its header alone, before any load. False for a file that cannot be read.
bool gguf_is_decision_model(const char * model_path);

// The pooling a context must be created with for a decision model whose
// `<arch>.decision.type` makes it read the embeddings output, or false when the
// model has no such type or reads its logits.
bool decision_context_pooling(const llama_model * model, enum llama_pooling_type * out_pooling);

// Evaluates decision prompts on `ctx` and writes their scores; see
// retro_engine_decide in retro_lora_train.h for the contract. The caller owns
// the context configuration: the embeddings flag the readout needs is set here
// and left set, and the sequence memory is left dirty.
int decide_prompts(
        llama_model * model,
        llama_context * ctx,
        int32_t readout,
        const retro_decision_prompt * prompts,
        size_t n_prompts,
        size_t n_pack_max,
        bool share_prefix,
        float * out_scores,
        size_t n_scores_max);

// Whether the model's own chat template renders a tool catalog, probed once by
// rendering with a sentinel tool and looking for it in the output. Templates
// that ignore `tools` - most non-agentic ones - report false, and the caller
// falls back to describing the tools in the system prompt.
int chat_template_supports_tools(chat_model_state & chat, bool * out_supports);

// Derives the PEG tool-call parser of the model's own chat template for this
// catalog and writes it serialized (defined in retro_chat_parser.cpp). Follows
// the render_string_out two-call contract. `tools_json` may be null.
int build_tool_call_parser(
        chat_model_state & chat,
        const char * tools_json,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Derives the GBNF grammar of the model's own chat template for a tool
// catalog, in one of three modes (see retro_lora_train.h): 0 = at least one
// call, 1 = exactly the function named `forced_name`, 2 = at most one call.
// Defined in retro_chat_parser.cpp next to build_tool_call_parser. Follows the
// render_string_out two-call contract; RETRO_TOOL_GRAMMAR_UNAVAILABLE when the
// template cannot express the mode.
int build_tool_call_grammar(
        chat_model_state & chat,
        const char * tools_json,
        int32_t mode,
        const char * forced_name,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Same derivation over a template given as source. The counterpart of
// render_chat_template_source: together they let the agreement between what a
// template writes and what its parser reads be checked without a model.
int build_tool_call_parser_from_source(
        const char * template_src,
        const char * tools_json,
        const char * variables_json,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Runs an already-serialized parser over one assistant output. Deliberately
// free of trainer_state: the blob is self-sufficient, which is what lets the
// rollout parse on its own thread instead of routing every turn through the
// policy actor.
int parse_assistant_output(
        const char * parser_blob,
        size_t n_parser_blob,
        const char * text,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

// Same document as `parse_assistant_output`, read with `is_partial=true`: what
// the parser recognized of a turn still being generated. `content` is the
// committed prefix so far and a call's `arguments` may be an incomplete
// string - a streaming caller diffs successive reads and never retracts what
// it already sent, so it holds its own buffer over any prefix the partial
// parse could still revise.
int parse_assistant_output_partial(
        const char * parser_blob,
        size_t n_parser_blob,
        const char * text,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

ggml_backend_dev_t first_gpu_device();
bool load_model_and_context(trainer_state & state);

// Byte-level memory accounting for one llama_context, aggregated per backend
// buffer type. `model` is the weight allocation (shared with any other context
// built on the same model, so it must be counted once), `kv` is the KV /
// recurrent cache, `compute` is the scheduler's reserved activation buffer
// (only non-zero once a graph has been reserved).
struct context_memory {
    size_t model   = 0;
    size_t kv      = 0;
    size_t compute = 0;
    bool   is_host = false;
};
// Keyed by backend buffer-type label (e.g. "CUDA0", "CPU", "Metal"). Ordered so
// the report is stable across runs. Defined in retro_backend.cpp.
std::map<std::string, context_memory> context_memory_by_buffer(const llama_context * ctx);

// Device capability probes, shared by the trainer's load path and the
// engine's. Defined in retro_backend.cpp.
ggml_type generation_kv_type(int32_t dtype);
uint32_t automatic_thread_count();
bool resolve_thread_count(const retro_train_config & config, uint32_t & out);
const char * device_name(ggml_backend_dev_t device);
bool supports_flash_attn_back(
        ggml_backend_dev_t device, const llama_model & model, uint32_t n_tokens,
        ggml_type kv_type);
bool supports_device_sampling(ggml_backend_dev_t device);
bool supports_device_logprob_gather(ggml_backend_dev_t device);
// Single computation behind both memory views: the text `backend_report` renders
// it for humans, `retro_trainer_memory_report` hands it to callers as data. Two
// independent computations would drift, and the drift would only surface as a
// resolver estimate that disagrees with the report it was validated against.
retro_memory_report memory_totals(const trainer_state & state);
int read_model_info_impl(const char * model_path, int32_t device, retro_model_info * out_info);
// The per-tensor counterpart of read_model_info_impl. Defined in
// retro_inventory.cpp; see retro_lora_train.h for the two-call contract.
int read_tensor_inventory_impl(
        const char * model_path,
        uint32_t * out_version,
        retro_tensor_desc * out_tensors,
        size_t n_max,
        size_t * out_count);

bool describe_tensor(const ggml_tensor * tensor, retro_tensor_desc & desc);

// Expert banks and expert placement. Defined in retro_experts.cpp.
// What one metadata-only read of a GGUF answers about its expert banks: the
// architecture name, the routing width, the banks (layer, role, tensor) and
// the RETRO_EXPERT_BANKS_* flags. `arch_validated_for_expert_placement` is the
// validated-architecture list; `probe_expert_banks` fills the struct in one
// pass; `validate_expert_placement` refuses a placement request before the
// real model load; `build_host_buft_overrides` pins the chosen layers' bank
// tensors to the CPU buffer type for a HOST load.
struct expert_placement_probe {
    std::string arch;
    uint32_t n_expert_used = 0;
    std::vector<retro_expert_bank_desc> banks;
    uint32_t flags = 0;
};
bool collect_expert_banks(const llama_model & model, expert_placement_probe & out);
int copy_expert_banks(
        const expert_placement_probe & probe,
        retro_expert_bank_desc * out_banks,
        size_t n_max,
        size_t * out_count);
bool probe_expert_banks(const char * model_path, expert_placement_probe & out);
bool validate_expert_placement(
        const retro_engine_config & config,
        const expert_placement_probe & probe,
        bool gpu_available);
bool build_host_buft_overrides(
        const expert_placement_probe & probe,
        uint32_t host_layers,
        std::vector<std::string> & patterns,
        std::vector<llama_model_tensor_buft_override> & overrides);
// FNV-1a over the model path and the loaded weight size: identifies the
// weights+tokenizer a resident KV belongs to, for prefix-cache keying. Not a
// content hash - a file rewritten in place at the same size keeps its print.
inline uint64_t model_fingerprint(const std::string & path, const llama_model * model) {
    uint64_t hash = UINT64_C(14695981039346656037);
    const auto mix = [&hash](const void * data, size_t size) {
        const auto * bytes = static_cast<const unsigned char *>(data);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= UINT64_C(1099511628211);
        }
    };
    mix(path.data(), path.size());
    const uint64_t size = model ? llama_model_size(model) : 0;
    mix(&size, sizeof(size));
    return hash;
}
std::string backend_report(const trainer_state & state);
std::string capability_report(const trainer_state & state);
bool shared_prefix_packed_training(const trainer_state & state);
// Appended to capability_report at call time rather than folded into it: the
// counters it carries move on every graph, and capability_report is cached for
// the trainer's lifetime.
std::string rir_capability_section(const trainer_state & state);
// RIR counters broken down by (ggml_op, backend, variant_id), tab-separated.
// Defined next to the probe because that is where the registry is already
// included; shared so the FFI variant report and capability_report cannot
// disagree about what ran.
std::string rir_site_lines();
int backend_list_impl(char * buffer, size_t n_buffer, size_t * out_n_bytes);
int gpu_runtime_probe_impl();
int device_memory_impl(size_t * out_free, size_t * out_total);
// retro delta: transfer timing used by the activation-offload bandwidth gate.
int transfer_probe_impl(size_t bytes, uint32_t iterations, retro_transfer_rates * out_rates);

// retro delta: whether a training kernel can decode this type in place on every
// backend. Shared by the probe and preflight to keep rejection causes consistent.
bool is_retro_dequant_type(enum ggml_type type);
bool is_retro_out_prod_type(enum ggml_type type);

bool is_param_tensor(const ggml_tensor * tensor);
// Whether this run's policy marks base tensors trainable. Read at model load,
// before any tensor is named, because it decides between a read-only mapping
// and owned writable buffers.
bool trains_base_weights(const trainer_state & state);
// Decides the loss graph: the fused CE differentiates only the hidden input,
// so a head takes the dense path. Mirrors TrainableSet::trains_loss_head; both must agree.
bool trains_loss_head(const trainer_state & state);
// A pure function of config plus declared set rather than a cached flag, so a
// pre-init report agrees with the graph build.
bool grouped_loss_enabled(const trainer_state & state);
bool fused_loss_enabled(const trainer_state & state);
// "grouped", "fused" or "dense": the loss graph the run builds.
const char * loss_path_name(const trainer_state & state);
// The trainable bundle: the resolved base tensors as absolute values, in a
// GGUF that is deliberately not an adapter. Both refuse a run that trains no
// base tensor, and the load refuses a file whose tensor list is not exactly
// the run's resolved set.
bool save_trainable_bundle(trainer_state & state, const char * path);
bool load_trainable_bundle(trainer_state & state, const char * path);
// The whole loaded model as a standalone GGUF: the source file's metadata and
// tensor list, with the live values written into it.
bool save_model_gguf(trainer_state & state, const char * path);
const char * lora_dtype_name(int32_t dtype);
int64_t count_lora_parameters(const trainer_state & state);
size_t count_lora_parameter_bytes(const trainer_state & state);
// Automatic LoRA target profile, detected from the tensors actually present in
// the model instead of a per-architecture table. Single source of truth for
// target resolution and the capability report.
struct lora_profile {
    std::string name;
    std::vector<std::string> patterns;
};
bool detect_lora_profile(const llama_model & model, lora_profile & out);
// Sorted wildcard families of the model's 2D block weights (layer indices
// collapsed to '*'), the candidates suggested when no profile is detected.
std::vector<std::string> lora_candidate_patterns(const llama_model & model);
// Sorted concrete names of every tensor a LoRA adapter can attach to. Unlike
// lora_candidate_patterns() the layer index is kept, so a caller can resolve
// "the first layer carrying attn_k" instead of assuming a layout. Hybrid
// architectures (lfm2, falcon-h1) interleave block families, so blk.0 is not
// guaranteed to be an attention block.
std::vector<std::string> lora_candidate_targets(const llama_model & model);
std::string describe_lora(const trainer_state & state);
bool validate_lora_tensor_pairs(const llama_adapter_lora & adapter);
bool save_lora_adapter_gguf(const trainer_state & state, const char * adapter_path);
// One-line model identity recorded in a checkpoint manifest (retro_checkpoint.cpp).
std::string model_signature(const trainer_state & state);
bool create_trainable_lora_adapter(trainer_state & state, uint32_t seed);
// Validates a file-loaded adapter for training and flags its tensors as
// optimizer params. Idempotent; must run before llama_opt_init.
bool promote_loaded_lora_to_trainable(trainer_state & state);
bool resolve_lora_targets(trainer_state & state, std::vector<const ggml_tensor *> & targets);
// The marked-set check: after llama_opt_init, the tensors
// actually carrying GGML_TENSOR_FLAG_PARAM must be exactly the resolved set -
// the adapter's A/B pairs plus `trainable_base`, and nothing else. A filter
// that returned true for a tensor `opt_init` never visits, or a name that does
// not exist in this model, is caught here rather than by a silently smaller
// update.
bool assert_marked_set_is_resolved(const trainer_state & state);
// Whether the selected optimizer's update step can write every marked
// parameter's dtype. The kernels abort on anything they do not carry, so this
// has to run between the graph build and the first step.
bool optimizer_supports_marked_dtypes(const trainer_state & state);
// Whether one optimizer's update kernel can write a parameter of this type on
// this device: the kernel's dtype table, then the device's answer.
bool optimizer_supports_dtype(const trainer_state & state, int32_t optimizer, ggml_type type);
// The kernel's dtype table alone, no device in it.
bool optimizer_kernel_writes_dtype(int32_t optimizer, ggml_type type);
// The same admission over the declared base set, before llama_opt_init marks
// anything: a dtype the mark step skips would otherwise surface only as the
// marked-set check's "declared but not marked".
bool declared_base_dtypes_are_admitted(const trainer_state & state);
// Whether the per-element update this run intends is large enough for the
// half-precision stores it is written to. Records the run's own step, in
// ulps, on the state for the capability report.
bool declared_base_steps_are_representable(trainer_state & state);
// The floor that check refuses under, in ulps of the store.
float base_step_min_ulps();
// Three significant digits, for rates and grids in errors and the report.
std::string format_significant(float value);
// The optimizer that owns one parameter: the declared assignment, falling
// back to the run's own optimizer. `userdata` is the `trainer_state *`.
ggml_opt_optimizer_type opt_param_optimizer(const ggml_tensor * tensor, void * userdata);
// The name a refusal and the capability report spell an optimizer with, from
// the wire value the config carries.
const char * optimizer_name(int32_t optimizer);
// The one place retro_optimizer and ggml_opt_optimizer_type are translated.
ggml_opt_optimizer_type ggml_optimizer_of(int32_t optimizer);
int32_t retro_optimizer_of(ggml_opt_optimizer_type optimizer);
// Every name in the declared assignment is a marked parameter.
bool assert_assignment_covers_marked_set(const trainer_state & state);
// The optimizer's parameter filter: the resolved base set, by name. LoRA
// factors are not routed through it - they are flagged directly when the
// adapter is created or promoted - so a LoRA run's filter admits nothing.
// `userdata` is the `trainer_state *`.
bool opt_param_filter_trainable(const ggml_tensor * tensor, void * userdata);

// Whether a training-graph node falling back to the CPU should fail the
// preflight for this run: the config field, or RETRO_REQUIRE_GPU_RESIDENT set to
// anything but "0"/"".
// The env override exists because "no node in this lane runs on the CPU" is a
// property of a *lane*, not of a run: it is the guard that would have caught the
// fused cross-entropy sitting on the CPU tail on a backend whose kernels had
// since landed, and no per-run fixture was ever going to notice that. Config
// wins when it is already set, so a run that asks for the guard keeps it whatever
// the environment says.
bool require_gpu_resident(const trainer_state & state);

bool ensure_optimizer_initialized(trainer_state & state);
// Creates the llama.cpp optimizer context once (llama_opt_init) and verifies
// that only LoRA tensors are trainable. Does not run the preflight.
bool ensure_opt_context(trainer_state & state);
// Runs the training-graph preflight once and caches its report and the number
// of ops without a gradient rule on the state. Requires ensure_opt_context.
bool ensure_train_preflight(trainer_state & state);
int train_preflight_impl(
        retro_trainer * trainer,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);
int preflight_summary_impl(retro_trainer * trainer, retro_preflight_summary * out_summary);
// The optimizer parameters this configuration asks for, before the schedule
// scales the rate. Answerable before the optimizer graph exists, so a cold
// trainer reports the values its first step will read.
ggml_opt_optimizer_params configured_optimizer_params(const trainer_state & state);
bool master_weights_enabled(const trainer_state & state);
ggml_opt_optimizer_layout configured_optimizer_layout(const trainer_state & state);
ggml_opt_optimizer_params scheduled_optimizer_params(void * userdata);
int train_tokens_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        retro_train_metrics * out_metrics);
int train_sft_impl(
        retro_trainer * trainer,
        const retro_sft_dataset * train,
        const retro_sft_dataset * eval,
        retro_train_metrics * out_metrics,
        retro_train_progress_callback progress_callback,
        void * progress_user_data);
int train_weighted_impl(
        retro_trainer * trainer,
        const retro_weighted_dataset * data,
        uint64_t scheduler_total_steps,
        retro_train_metrics * out_metrics,
        retro_train_progress_callback progress_callback,
        void * progress_user_data);
int train_packed_sequences_impl(
        retro_trainer * trainer,
        const retro_packed_sequence_batch * data,
        uint64_t scheduler_total_steps,
        uint32_t accumulation_steps,
        retro_train_metrics * out_metrics,
        retro_train_progress_callback progress_callback,
        void * progress_user_data);
int train_grouped_impl(
        retro_trainer * trainer,
        const retro_grouped_batch * batch,
        uint64_t scheduler_total_steps,
        retro_train_metrics * out_metrics);

int generation_adapter_snapshot_impl(
        retro_trainer * trainer, int32_t replace, float scale, int32_t * out_id);
int generation_adapter_unload_impl(retro_trainer * trainer, int32_t id);
int get_generation_adapter_impl(retro_trainer * trainer, int32_t * out_adapter);
int set_generation_adapter_impl(retro_trainer * trainer, int32_t adapter);
int generation_adapter_rows_info_impl(retro_trainer * trainer, retro_adapter_rows_info * out_info);

int generate_batch_impl(
        retro_trainer * trainer,
        const int32_t * prompt_tokens,
        size_t n_prompt,
        const retro_sampling_params * sampling,
        size_t n_sequences,
        int32_t * out_tokens,
        float * out_logprobs,
        size_t n_out_max,
        size_t * out_n_tokens,
        uint8_t * out_forced);
int generate_continuous_batch_impl(
        retro_trainer * trainer,
        const retro_generation_sequence * sequences,
        size_t n_sequences,
        int32_t * out_tokens,
        float * out_logprobs,
        size_t n_out_max,
        size_t * out_n_tokens,
        uint8_t * out_forced);
int generate_continuous_batch_v2_impl(
        retro_trainer * trainer,
        const retro_generation_sequence_v2 * sequences,
        size_t n_sequences,
        int32_t * out_tokens,
        float * out_logprobs,
        size_t n_out_max,
        size_t * out_n_tokens,
        uint8_t * out_forced);
// Step-wise API on the trainer's generation context; same contracts as the
// retro_engine_step / retro_engine_seq_* family (see retro_lora_train.h).
int generation_step_impl(
        retro_trainer * trainer,
        const retro_step_row * rows,
        size_t n_rows,
        retro_step_out_row * out_rows,
        int32_t * out_top_ids,
        float * out_top_logprobs,
        size_t n_top_stride);
// The v2 counterpart: same contracts, over retro_step_row_v2 /
// retro_step_out_row_v2 (extended sampling; see retro_lora_train.h).
int generation_step_v2_impl(
        retro_trainer * trainer,
        const retro_step_row_v2 * rows,
        size_t n_rows,
        retro_step_out_row_v2 * out_rows,
        int32_t * out_top_ids,
        float * out_top_logprobs,
        size_t n_top_stride);
int generation_seq_rm_impl(retro_trainer * trainer, int32_t slot, int32_t p0, int32_t p1);
int generation_seq_cp_impl(
        retro_trainer * trainer, int32_t src, int32_t dst, int32_t p0, int32_t p1);
int generation_seq_save_impl(
        retro_trainer * trainer, int32_t slot, uint32_t flags,
        uint8_t * buffer, size_t n_buffer, size_t * out_n_bytes);
int generation_seq_load_impl(
        retro_trainer * trainer, int32_t slot, uint32_t flags,
        const uint8_t * buffer, size_t n_bytes, size_t * out_n_read);
int generation_seq_pos_impl(
        retro_trainer * trainer, int32_t slot, int32_t * out_pos_min, int32_t * out_pos_max);
int generation_memory_impl(retro_trainer * trainer, retro_engine_memory_info * out);
int generation_request_free_impl(retro_trainer * trainer, int32_t request);
int score_tokens_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        float * out_logprobs);
int eval_sft_impl(
        retro_trainer * trainer,
        const retro_sft_dataset * data,
        retro_eval_metrics * out_metrics);
int score_token_suffix_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        size_t n_prompt,
        float * out_logprobs);
int top_logprobs_suffix_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        size_t n_prompt,
        size_t k,
        int32_t * out_ids,
        float * out_logprobs,
        size_t n_out_max);
int score_token_suffix_batch_impl(
        retro_trainer * trainer,
        const retro_token_suffix_sequence * sequences,
        size_t n_sequences,
        float * out_logprobs,
        size_t out_stride,
        size_t * out_n_logprobs);
int set_lora_enabled_impl(retro_trainer * trainer, bool enabled);
int hidden_size_impl(retro_trainer * trainer, uint32_t * out_n_embd);
int hidden_states_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        float * out_features,
        size_t n_features_max);
int score_token_suffix_and_hidden_states_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        size_t n_prompt,
        float * out_logprobs,
        float * out_features,
        size_t n_features_max);
int detokenize_impl(
        retro_trainer * trainer,
        const int32_t * tokens,
        size_t n_tokens,
        bool unparse_special,
        char * buffer,
        size_t n_buffer,
        size_t * out_n_bytes);

int probe_op_run_impl(
        int32_t op,
        int32_t use_gpu,
        const int64_t * ne_src0,
        const float * src0,
        const int64_t * ne_src1,
        const float * src1,
        const int64_t * ne_src2,
        const float * src2,
        float param0,
        float param1,
        float * dst,
        size_t dst_len);
// retro delta: probe with an explicit native or RIR implementation choice.
int probe_op_run_ex_impl(
        int32_t op,
        int32_t use_gpu,
        const int64_t * ne_src0,
        const float * src0,
        const int64_t * ne_src1,
        const float * src1,
        const int64_t * ne_src2,
        const float * src2,
        float param0,
        float param1,
        float * dst,
        size_t dst_len,
        int32_t implementation,
        retro_kernel_run_info * info);
// retro delta: the two fixed-block Gefen ops driven directly.
int gefen_probe_run_impl(retro_gefen_probe * probe);
int gefen_probe_supported_impl(
        int32_t use_gpu, int32_t variant, int32_t block_size, int32_t * out_supported);
int rir_counters_impl(retro_rir_counters * out);
int rir_variant_report_impl(char * buffer, size_t n_buffer, size_t * out_n_bytes);
int rir_census_report_impl(char * buffer, size_t n_buffer, size_t * out_n_bytes);
// The duty-cycle limiter's two C bridges, defined next to its arithmetic in
// retro_duty_cycle.cpp so the class itself stays free of the ABI header.
retro_duty_cycle_stats duty_cycle_snapshot(const duty_cycle_limiter & limiter);
int duty_cycle_probe_impl(
        float fraction,
        const retro_duty_cycle_event * events,
        size_t n_events,
        retro_duty_cycle_probe * out_probe);

int grouped_gradient_probe_impl(retro_grouped_gradient_probe * probe);

int probe_token_logprob_impl(
        const float * logits,
        size_t n_vocab,
        int32_t token,
        bool vectorized,
        float * out_logprob);

int fused_sparse_ce_probe_impl(
        int32_t         n_embd,
        int32_t         n_tokens,
        int32_t         n_vocab,
        int32_t         n_topk, // retro delta (DISTILL D6.5)
        int32_t         n_tiles,
        int32_t         seq_chunk,
        int32_t         offload_h,
        int32_t         w_type,
        int32_t         use_gpu,
        const float   * h,
        const float   * w,
        const int32_t * targets,
        const float   * weights,
        const float   * bias,
        float           grad_loss,
        float         * out_loss_full,
        float         * out_loss_fused,
        float         * out_grad_h_full,
        float         * out_grad_h_fused);

template <typename Fn>
int boundary(Fn && fn) {
    try {
        clear_error();
        return fn();
    } catch (const std::exception & err) {
        set_error(err.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception");
        return -1;
    }
}

} // namespace retro
