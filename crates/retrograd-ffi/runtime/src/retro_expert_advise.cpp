#include "retro_expert_advise.hpp"

#include "retro_runtime.hpp"

#include <algorithm>
#include <set>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace retro {

namespace {

// The buffer type of a CPU buffer that wraps host memory it does not own: with
// a mapped load, the file mapping itself.
bool tensor_is_mapped(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || tensor->data == nullptr) {
        return false;
    }
    const char * name = ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer));
    return name != nullptr && std::strcmp(name, "CPU_Mapped") == 0;
}

} // namespace

#if defined(_WIN32)

std::unique_ptr<expert_advisor> expert_advisor::create(const llama_model &, std::string & why) {
    why = "expert paging advice is not implemented on Windows";
    return nullptr;
}

expert_advisor::~expert_advisor() = default;

void expert_advisor::observe(llama_moe_route_event, int32_t, const int32_t *, int64_t, int64_t, int64_t) {}

#else

std::unique_ptr<expert_advisor> expert_advisor::create(const llama_model & model, std::string & why) {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || (page_size & (page_size - 1)) != 0) {
        why = "the system page size is unavailable";
        return nullptr;
    }
    std::unique_ptr<expert_advisor> advisor(new expert_advisor());
    advisor->page = uintptr_t(page_size);
    const uintptr_t mask = advisor->page - 1;
    const auto widen = [mask](uintptr_t begin, uintptr_t end) {
        return range { begin & ~mask, (end + mask) & ~mask };
    };

    std::set<const ggml_tensor *> bank_tensors;
    advisor->layers.resize(model.layers.size());
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & l = model.layers[il];
        auto & row = advisor->layers[il];
        for (const ggml_tensor * t : {l.ffn_gate_up_exps, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps}) {
            if (t == nullptr) {
                continue;
            }
            bank_tensors.insert(t);
            if (!tensor_is_mapped(t) || t->ne[2] <= 0) {
                continue;
            }
            const uintptr_t data = uintptr_t(t->data);
            row.banks.push_back({ data, uint64_t(t->nb[2]) });
            row.used.assign(size_t(t->ne[2]), 0);
            advisor->bank_ranges.push_back(widen(data, data + ggml_nbytes(t)));
        }
    }
    if (advisor->bank_ranges.empty()) {
        why = "no expert bank is mapped from the model file (expert advice needs host placement on a mapped load)";
        return nullptr;
    }

    for (const range & r : advisor->bank_ranges) {
        if (madvise(reinterpret_cast<void *>(r.begin), r.end - r.begin, MADV_RANDOM) == 0) {
            advisor->counters.bank_bytes += r.end - r.begin;
        }
    }

    // The dense weights read from the same mapping: every token reads them, so
    // a page of theirs evicted for an expert is a fault on the next token.
    std::vector<range> dense;
    for (const auto & item : model.tensors_by_name) {
        const ggml_tensor * t = item.second;
        if (bank_tensors.count(t) || !tensor_is_mapped(t)) {
            continue;
        }
        const uintptr_t data = uintptr_t(t->data);
        dense.push_back(widen(data, data + ggml_nbytes(t)));
    }
    std::sort(dense.begin(), dense.end(), [](const range & a, const range & b) { return a.begin < b.begin; });
    std::vector<range> merged;
    for (const range & r : dense) {
        if (!merged.empty() && r.begin <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, r.end);
        } else {
            merged.push_back(r);
        }
    }
    for (const range & r : merged) {
        // Best effort: RLIMIT_MEMLOCK may refuse, and the advice still holds.
        if (mlock(reinterpret_cast<const void *>(r.begin), r.end - r.begin) == 0) {
            advisor->locked.push_back(r);
            advisor->counters.locked_bytes += r.end - r.begin;
        } else {
            advisor->counters.lock_failed_bytes += r.end - r.begin;
        }
    }
    return advisor;
}

expert_advisor::~expert_advisor() {
    for (const range & r : locked) {
        munlock(reinterpret_cast<const void *>(r.begin), r.end - r.begin);
    }
    for (const range & r : bank_ranges) {
        madvise(reinterpret_cast<void *>(r.begin), r.end - r.begin, MADV_NORMAL);
    }
}

void expert_advisor::observe(llama_moe_route_event source, int32_t layer, const int32_t * ids,
        int64_t n_expert_used, int64_t n_tokens, int64_t row_stride) {
    if (source != LLAMA_MOE_ROUTE_SLOTS && source != LLAMA_MOE_ROUTE_COPY) {
        return;
    }
    if (ids == nullptr || layer < 0 || size_t(layer) >= layers.size()) {
        return;
    }
    auto & row = layers[size_t(layer)];
    if (row.banks.empty()) {
        return;
    }
    std::fill(row.used.begin(), row.used.end(), 0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t k = 0; k < n_expert_used; ++k) {
            const int32_t id = ids[t*row_stride + k];
            if (id >= 0 && size_t(id) < row.used.size()) {
                row.used[size_t(id)] = 1;
            }
        }
    }
    // With a device cache the planner's ids include the hits, whose host pages
    // are not read: their hint is wasted, harmless while they stay resident.
    for (const bank & b : row.banks) {
        for_each_expert_range(b.data, b.stride, row.used.data(), row.used.size(), page,
                [&](uint64_t begin, uint64_t end) {
            if (madvise(reinterpret_cast<void *>(uintptr_t(begin)), size_t(end - begin), MADV_WILLNEED) == 0) {
                counters.willneed_calls += 1;
                counters.willneed_bytes += end - begin;
            }
        });
    }
}

#endif

retro_expert_advise_stats expert_advisor::stats() const {
    return counters;
}

} // namespace retro

extern "C" int retro_probe_expert_advise(
        uint64_t base,
        uint64_t stride,
        const uint8_t * used,
        size_t n_expert,
        uint64_t page,
        uint64_t * out_ranges,
        size_t n_max,
        size_t * out_count) {
    return retro::boundary([&]() -> int {
        if ((n_expert && !used) || !out_count || page == 0 || (page & (page - 1)) != 0 || (n_max && !out_ranges)) {
            retro::set_error("retro_probe_expert_advise requires a power-of-two page, the used flags and out_count");
            return -1;
        }
        size_t count = 0;
        retro::for_each_expert_range(base, stride, used, n_expert, page,
                [&](uint64_t begin, uint64_t end) {
            if (count < n_max) {
                out_ranges[2*count] = begin;
                out_ranges[2*count + 1] = end;
            }
            ++count;
        });
        *out_count = count;
        if (count > n_max) {
            retro::set_error("expert range buffer is too small");
            return -2;
        }
        return 0;
    });
}
