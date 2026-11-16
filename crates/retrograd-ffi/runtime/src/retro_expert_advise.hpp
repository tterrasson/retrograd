#pragma once

// Paging advice for host expert banks mapped from the GGUF. The kernel stays in
// charge of the page cache: this only tells it how the banks are read. Expert
// `e` of a bank is the byte range [data + e*nb[2], data + (e+1)*nb[2]), so:
//
// - while installed, every mapped bank is MADV_RANDOM (an expert read pulls no
//   readahead from its neighbours) and the dense host weights mapped beside
//   them are mlocked, best effort, so a streamed expert never evicts them;
// - the experts a layer is about to read (the slot planner's and the copy
//   callback's ids, delivered by the route observer before the copy) get
//   MADV_WILLNEED, page aligned, consecutive experts merged into one call.
//
// Removing the advisor puts the banks back to MADV_NORMAL and unlocks what it
// locked. Nothing here changes a computed value. Only a bank in a buffer that
// wraps the file mapping is advised: a copied buffer has no pages to hint.
//
// Windows has no equivalent wired here: the advisor is reported unsupported
// rather than silently doing nothing.

#include "llama.h"
#include "retro_lora_train.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

namespace retro {

// Addresses travel as uint64_t, wide enough for a pointer on every target.
// Calls `emit(begin, end)` once per run of consecutive experts flagged in
// `used[0..n_expert)`, the run's bytes [base + first*stride, base + (last+1)*stride)
// widened to `page` boundaries; runs that touch after widening are merged.
// `page` is a power of two.
template <typename Emit>
void for_each_expert_range(uint64_t base, uint64_t stride, const uint8_t * used, size_t n_expert,
                           uint64_t page, Emit && emit) {
    uint64_t open_begin = 0;
    uint64_t open_end = 0;
    bool open = false;
    for (size_t first = 0; first < n_expert;) {
        if (!used[first]) {
            ++first;
            continue;
        }
        size_t last = first;
        while (last + 1 < n_expert && used[last + 1]) {
            ++last;
        }
        const uint64_t begin = (base + first*stride) & ~(page - 1);
        const uint64_t end = (base + (last + 1)*stride + page - 1) & ~(page - 1);
        if (open && begin <= open_end) {
            open_end = end;
        } else {
            if (open) {
                emit(open_begin, open_end);
            }
            open_begin = begin;
            open_end = end;
            open = true;
        }
        first = last + 1;
    }
    if (open) {
        emit(open_begin, open_end);
    }
}

class expert_advisor {
public:
    // Builds the advisor over the mapped banks of `model` and applies the
    // load-time advice. Returns null with `why` set when the platform has no
    // advice or no bank of the model is mapped from the file.
    static std::unique_ptr<expert_advisor> create(const llama_model & model, std::string & why);
    ~expert_advisor();

    expert_advisor(const expert_advisor &) = delete;
    expert_advisor & operator=(const expert_advisor &) = delete;

    // Runs inside the graph computation, before the experts are copied:
    // allocates nothing. Read-back ids are ignored, the layer has already read
    // its experts by then.
    void observe(llama_moe_route_event source, int32_t layer, const int32_t * ids,
                 int64_t n_expert_used, int64_t n_tokens, int64_t row_stride);

    retro_expert_advise_stats stats() const;

private:
    struct bank {
        uintptr_t data;
        uint64_t stride;
    };
    struct layer_banks {
        std::vector<bank> banks;
        // Scratch of the ids seen in one event, sized once to the expert count.
        std::vector<uint8_t> used;
    };
    struct range {
        uintptr_t begin;
        uintptr_t end;
    };

    expert_advisor() = default;

    std::vector<layer_banks> layers;
    std::vector<range> bank_ranges;
    std::vector<range> locked;
    uintptr_t page = 0;
    retro_expert_advise_stats counters = {};
};

} // namespace retro
