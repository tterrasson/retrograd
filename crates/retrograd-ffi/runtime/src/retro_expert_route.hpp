#pragma once

// Expert routing counts: the policy side of llama_moe_route_set_observer. The
// fork hands over, per micro-batch, the ids each MoE layer consumed; this
// counter samples one micro-batch in N, accumulates the ids per layer and
// expert, and counts which path delivered each layer.
//
// It reads no model and no context, so its arithmetic - sampling, the
// commit-on-success rule, saturation - is exercised without a model through
// `retro_probe_expert_route`.

#include "llama.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

struct llama_model;

namespace retro {

class expert_route_counter {
public:
    // `experts_per_layer[l]` is the number of routed experts of layer l, 0 for
    // a layer without routed banks. `sample_every` must be at least 1.
    expert_route_counter(const std::vector<uint32_t> & experts_per_layer, uint32_t sample_every);

    // The observer's three moments. Nothing here allocates: `observe` runs
    // inside the graph computation.
    bool begin();
    void observe(llama_moe_route_event source, int32_t layer, const int32_t * ids,
                 int64_t n_expert_used, int64_t n_tokens, int64_t row_stride);
    void end();

    // Counts of `layer`, indexed by expert; returns the layer's expert count
    // (0 for a layer without routed banks or out of range).
    size_t counts(uint32_t layer, uint32_t * out, size_t n_max) const;
    // Observed layer-micro-batches per path: slots, copy, readback.
    void paths(uint64_t out[3]) const;
    void reset();

    // The llama_moe_route_cb to install, with the counter as user data.
    static bool observer(void * user_data, llama_moe_route_event event, int32_t layer,
                         const int32_t * ids, int64_t n_expert_used, int64_t n_tokens, int64_t row_stride);

private:
    struct layer_state {
        std::vector<uint32_t> counts;
        // The micro-batch in flight, committed by `end` only.
        std::vector<uint32_t> pending;
        llama_moe_route_event source = LLAMA_MOE_ROUTE_BEGIN; // BEGIN: nothing pending
    };

    std::vector<layer_state> layers;
    std::array<uint64_t, 3> path_counts = {};
    uint32_t period;
    uint32_t until_sample = 0;
    bool sampled = false;
    // An id out of range spoils the micro-batch: it is dropped whole.
    bool spoiled = false;
};

// The routed expert count of each layer of `model`, as the counter takes it.
std::vector<uint32_t> expert_route_layers(const llama_model & model);

} // namespace retro
