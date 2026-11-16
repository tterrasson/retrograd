#include "retro_expert_route.hpp"

#include "retro_runtime.hpp"

#include <algorithm>
#include <limits>

namespace retro {

namespace {

template <typename T>
void saturating_add(T & count, T n) {
    count = n > std::numeric_limits<T>::max() - count ? std::numeric_limits<T>::max() : count + n;
}

} // namespace

expert_route_counter::expert_route_counter(const std::vector<uint32_t> & experts_per_layer, uint32_t sample_every) :
    layers(experts_per_layer.size()), period(std::max<uint32_t>(sample_every, 1)) {
    for (size_t il = 0; il < layers.size(); ++il) {
        layers[il].counts.assign(experts_per_layer[il], 0);
        layers[il].pending.assign(experts_per_layer[il], 0);
    }
}

bool expert_route_counter::begin() {
    // A previous micro-batch that never ended is dropped here.
    for (auto & layer : layers) {
        if (layer.source != LLAMA_MOE_ROUTE_BEGIN) {
            std::fill(layer.pending.begin(), layer.pending.end(), 0);
            layer.source = LLAMA_MOE_ROUTE_BEGIN;
        }
    }
    spoiled = false;
    sampled = until_sample == 0;
    until_sample = sampled ? period - 1 : until_sample - 1;
    return sampled;
}

void expert_route_counter::observe(llama_moe_route_event source, int32_t layer, const int32_t * ids,
        int64_t n_expert_used, int64_t n_tokens, int64_t row_stride) {
    if (!sampled || spoiled || layer < 0 || size_t(layer) >= layers.size() || ids == nullptr) {
        return;
    }
    if (source != LLAMA_MOE_ROUTE_SLOTS && source != LLAMA_MOE_ROUTE_COPY && source != LLAMA_MOE_ROUTE_READBACK) {
        return;
    }
    auto & row = layers[size_t(layer)];
    if (row.counts.empty() || row.source != LLAMA_MOE_ROUTE_BEGIN) {
        return;
    }
    row.source = source;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t k = 0; k < n_expert_used; ++k) {
            const int32_t id = ids[t*row_stride + k];
            if (id < 0 || size_t(id) >= row.pending.size()) {
                spoiled = true;
                return;
            }
            saturating_add<uint32_t>(row.pending[size_t(id)], 1);
        }
    }
}

void expert_route_counter::end() {
    if (!sampled) {
        return;
    }
    sampled = false;
    for (auto & row : layers) {
        if (row.source == LLAMA_MOE_ROUTE_BEGIN) {
            continue;
        }
        if (!spoiled) {
            for (size_t e = 0; e < row.counts.size(); ++e) {
                saturating_add(row.counts[e], row.pending[e]);
            }
            saturating_add<uint64_t>(path_counts[size_t(row.source) - 1], 1);
        }
        std::fill(row.pending.begin(), row.pending.end(), 0);
        row.source = LLAMA_MOE_ROUTE_BEGIN;
    }
    spoiled = false;
}

size_t expert_route_counter::counts(uint32_t layer, uint32_t * out, size_t n_max) const {
    if (layer >= layers.size()) {
        return 0;
    }
    const auto & counts = layers[layer].counts;
    if (out != nullptr) {
        std::copy_n(counts.begin(), std::min(n_max, counts.size()), out);
    }
    return counts.size();
}

void expert_route_counter::paths(uint64_t out[3]) const {
    std::copy(path_counts.begin(), path_counts.end(), out);
}

void expert_route_counter::reset() {
    for (auto & row : layers) {
        std::fill(row.counts.begin(), row.counts.end(), 0);
    }
    path_counts.fill(0);
}

bool expert_route_counter::observer(void * user_data, llama_moe_route_event event, int32_t layer,
        const int32_t * ids, int64_t n_expert_used, int64_t n_tokens, int64_t row_stride) {
    auto * counter = static_cast<expert_route_counter *>(user_data);
    switch (event) {
        case LLAMA_MOE_ROUTE_BEGIN:
            return counter->begin();
        case LLAMA_MOE_ROUTE_END:
            counter->end();
            return true;
        default:
            counter->observe(event, layer, ids, n_expert_used, n_tokens, row_stride);
            return true;
    }
}

std::vector<uint32_t> expert_route_layers(const llama_model & model) {
    std::vector<uint32_t> experts(model.layers.size(), 0);
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & l = model.layers[il];
        for (const auto * bank : {l.ffn_gate_up_exps, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps}) {
            if (bank != nullptr) {
                experts[il] = model.hparams.n_expert;
            }
        }
    }
    return experts;
}

} // namespace retro

extern "C" int retro_probe_expert_route(
        const uint32_t * experts_per_layer,
        size_t n_layers,
        uint32_t sample_every,
        const retro_expert_route_event * events,
        size_t n_events,
        retro_expert_route_probe * out_probe,
        uint32_t * out_counts,
        size_t n_counts) {
    return retro::boundary([&]() -> int {
        size_t total = 0;
        for (size_t il = 0; il < n_layers && experts_per_layer; ++il) {
            total += experts_per_layer[il];
        }
        bool valid = (!n_layers || experts_per_layer) && (!n_events || events) && out_probe
            && sample_every != 0 && n_counts == total && (!total || out_counts);
        for (size_t i = 0; valid && i < n_events; ++i) {
            valid = events[i].event >= LLAMA_MOE_ROUTE_BEGIN && events[i].event <= LLAMA_MOE_ROUTE_END;
        }
        if (!valid) {
            retro::set_error("retro_probe_expert_route requires a sampling period, a counts buffer of every "
                             "layer's experts and a valid script");
            return -1;
        }
        // Guarded: experts_per_layer may be null when n_layers is 0, and
        // pointer arithmetic on a null pointer is not defined even by zero.
        std::vector<uint32_t> per_layer;
        if (experts_per_layer) {
            per_layer.assign(experts_per_layer, experts_per_layer + n_layers);
        }
        retro::expert_route_counter counter(per_layer, sample_every);
        *out_probe = {};
        for (size_t i = 0; i < n_events; ++i) {
            const auto & ev = events[i];
            const bool kept = retro::expert_route_counter::observer(&counter, (llama_moe_route_event) ev.event,
                    ev.layer, ev.ids, ev.n_expert_used, ev.n_tokens, ev.row_stride);
            if (ev.event == LLAMA_MOE_ROUTE_BEGIN && kept) {
                out_probe->sampled += 1;
            }
        }
        size_t offset = 0;
        for (size_t il = 0; il < n_layers; ++il) {
            if (experts_per_layer[il]) {
                counter.counts(uint32_t(il), out_counts + offset, experts_per_layer[il]);
            }
            offset += experts_per_layer[il];
        }
        counter.paths(out_probe->paths);
        return 0;
    });
}
