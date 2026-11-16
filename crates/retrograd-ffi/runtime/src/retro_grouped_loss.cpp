#include "retro_grouped_loss.hpp"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

namespace retro {

grouped_loss::grouped_loss(const grouped_target & target, const llama_batch & batch)
    : target(target) {
    const int32_t n_tokens = std::max<int32_t>(batch.n_tokens, 0);
    output_row.assign((size_t) n_tokens, -1);
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (batch.logits && batch.logits[i]) {
            output_row[(size_t) i] = n_outputs++;
        }
    }
}

grouped_loss::grouped_loss() : preflight(true) {}

llama_opt_loss_builder grouped_loss::builder() {
    llama_opt_loss_builder out {};
    out.build         = &grouped_loss::build;
    out.set_inputs    = &grouped_loss::set_inputs;
    out.user_data     = this;
    out.n_extra_nodes = GROUPED_LOSS_EXTRA_NODES;
    return out;
}

ggml_tensor * grouped_loss::build(void * user_data, ggml_context * ctx, ggml_tensor * embd, ggml_tensor * /*logits*/) {
    auto * self = static_cast<grouped_loss *>(user_data);
    self->reason.clear();
    if (!embd) {
        self->reason = "the graph has no embeddings output";
        return nullptr;
    }
    if (self->preflight) {
        // Every token of the preflight ubatch is an output. Its inputs are
        // never set: nothing runs.
        self->target = grouped_target {};
        self->target.n_groups  = 1;
        self->target.n_opt_max = (uint32_t) std::min<int64_t>(2, embd->ne[1]);
        return self->target.n_opt_max == 0 ? nullptr : self->build_graph(ctx, embd);
    }
    if (embd->ne[1] != (int64_t) self->n_outputs) {
        self->reason = "the graph has no embeddings output for the "
                + std::to_string(self->n_outputs) + " outputs";
        return nullptr;
    }
    if (!(self->target.inv_temperature > 0.0f) || !std::isfinite(self->target.inv_temperature)) {
        self->reason = "the inverse temperature must be positive and finite";
        return nullptr;
    }
    if (!self->fill_inputs(embd->ne[0])) {
        return nullptr;
    }
    return self->build_graph(ctx, embd);
}

void grouped_loss::set_inputs(void * user_data) {
    auto * self = static_cast<grouped_loss *>(user_data);
    if (self->preflight) {
        return;
    }
    ggml_backend_tensor_set(self->index, self->index_host.data(), 0, ggml_nbytes(self->index));
    ggml_backend_tensor_set(self->mask, self->mask_host.data(), 0, ggml_nbytes(self->mask));
    if (self->pointer) {
        ggml_backend_tensor_set(self->pointer, self->pointer_host.data(), 0, ggml_nbytes(self->pointer));
    }
    ggml_backend_tensor_set(self->targets, self->target.targets, 0, ggml_nbytes(self->targets));
}

// embd is the embeddings output [n_embd_out, n_outputs]. The graph reads one
// score per option with a single get_rows over the flattened output, so every
// op on the path has a backward rule:
//   reshape -> get_rows(index) -> reshape [n_opt_max, n_groups]
//           -> scale(inv_temperature) -> add(mask) -> cross_entropy_loss(targets)
// With a pointer target, the score of an option is the product of the first
// half of its query's output row with the second half of its own, from ops that
// all have a backward rule:
//   get_rows(index) -> second half [d, n_opt_max, n_groups]
//   get_rows(pointer) -> first half [d, 1, n_groups]
//   mul (broadcast over the options) -> sum_rows -> reshape [n_opt_max, n_groups]
//           -> scale(inv_temperature/sqrt(d)) -> add(mask) -> cross_entropy_loss(targets)
ggml_tensor * grouped_loss::build_graph(ggml_context * ctx, ggml_tensor * embd) {
    const uint32_t n_opt_max = target.n_opt_max;
    const uint32_t n_groups  = target.n_groups;

    index   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) n_opt_max*n_groups);
    mask    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_opt_max, n_groups);
    targets = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_opt_max, n_groups);
    pointer = nullptr;
    ggml_set_input(index);
    ggml_set_input(mask);
    ggml_set_input(targets);
    ggml_set_name(index, "grouped_index");
    ggml_set_name(mask, "grouped_mask");
    ggml_set_name(targets, "grouped_targets");

    ggml_tensor * scores = ggml_is_contiguous(embd) ? embd : ggml_cont(ctx, embd);
    if (target.pointer_rows) {
        pointer = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_groups);
        ggml_set_input(pointer);
        ggml_set_name(pointer, "grouped_pointer");

        const int64_t d = scores->ne[0]/2;
        ggml_tensor * keys = ggml_get_rows(ctx, scores, index);
        keys = ggml_view_2d(ctx, keys, d, keys->ne[1], keys->nb[1], d*ggml_element_size(keys));
        keys = ggml_reshape_3d(ctx, ggml_cont(ctx, keys), d, n_opt_max, n_groups);
        ggml_tensor * queries = ggml_get_rows(ctx, scores, pointer);
        queries = ggml_view_2d(ctx, queries, d, queries->ne[1], queries->nb[1], 0);
        queries = ggml_reshape_3d(ctx, ggml_cont(ctx, queries), d, 1, n_groups);
        scores = ggml_sum_rows(ctx, ggml_mul(ctx, keys, queries));
        scores = ggml_reshape_2d(ctx, scores, n_opt_max, n_groups);
        scores = ggml_scale(ctx, scores, target.inv_temperature/std::sqrt((float) d));
    } else {
        scores = ggml_reshape_2d(ctx, scores, 1, ggml_nelements(scores));
        scores = ggml_get_rows(ctx, scores, index);
        scores = ggml_reshape_2d(ctx, scores, n_opt_max, n_groups);
        if (target.inv_temperature != 1.0f) {
            scores = ggml_scale(ctx, scores, target.inv_temperature);
        }
    }
    scores = ggml_add(ctx, scores, mask);
    ggml_set_name(scores, "grouped_scores");

    ggml_tensor * loss = ggml_cross_entropy_loss(ctx, scores, targets);
    ggml_set_name(loss, "grouped_loss");
    return loss;
}

// The host values of index, mask and (for a pointer target) pointer. Returns
// false with a reason on a target that does not fit the batch.
bool grouped_loss::fill_inputs(int64_t n_embd_out) {
    const bool is_pointer = target.pointer_rows != nullptr;
    if (target.n_groups == 0 || target.n_opt_max == 0 || !target.rows || (!target.columns && !is_pointer) || !target.targets ||
            target.n_groups > std::numeric_limits<size_t>::max() / target.n_opt_max ||
            n_embd_out <= 0 || n_embd_out > INT32_MAX ||
            output_row.size() > (size_t) INT32_MAX / (size_t) n_embd_out) {
        reason = "invalid grouped dimensions or flattened output exceeds I32 indices";
        return false;
    }
    if (is_pointer && n_embd_out % 2 != 0) {
        reason = "a pointer target needs an even embeddings output, [q|k]";
        return false;
    }
    const size_t n = (size_t) target.n_opt_max*target.n_groups;
    index_host.assign(n, 0);
    mask_host.assign(n, 0.0f);
    pointer_host.assign(is_pointer ? target.n_groups : 0, 0);

    for (uint32_t g = 0; g < target.n_groups; ++g) {
        // a pointer target reads whole output rows, a column target one score
        const int32_t column = is_pointer ? 0 : target.columns[g];
        if (column < 0 || column >= n_embd_out) {
            reason = "group " + std::to_string(g) + ": column " + std::to_string(column) + " is outside the output";
            return false;
        }
        if (is_pointer) {
            const int32_t row = target.pointer_rows[g];
            if (row < 0 || (size_t) row >= output_row.size() || output_row[row] < 0) {
                reason = "group " + std::to_string(g) + ": query token " + std::to_string(row) + " is not an output of the batch";
                return false;
            }
            pointer_host[g] = output_row[row];
        }
        uint32_t n_options = 0;
        double   sum       = 0.0;
        for (uint32_t j = 0; j < target.n_opt_max; ++j) {
            const size_t  k   = (size_t) g*target.n_opt_max + j;
            const int32_t row = target.rows[k];
            const float   p   = target.targets[k];
            if (!std::isfinite(p) || p < 0.0f) {
                reason = "group " + std::to_string(g) + ": a target is negative or not finite";
                return false;
            }
            if (row < -1) {
                reason = "group " + std::to_string(g) + ": invalid padding row";
                return false;
            }
            if (row == -1) {
                if (p != 0.0f) {
                    reason = "group " + std::to_string(g) + ": a padded option has a non-zero target";
                    return false;
                }
                // any valid index: the mask removes it from the softmax
                mask_host[k] = GROUPED_LOSS_MASK;
                continue;
            }
            if ((size_t) row >= output_row.size() || output_row[row] < 0) {
                reason = "group " + std::to_string(g) + ": token " + std::to_string(row) + " is not an output of the batch";
                return false;
            }
            // Bounded: output_row.size()*n_embd_out fits an I32, checked above.
            index_host[k] = is_pointer ? output_row[row] : (int32_t) ((int64_t) output_row[row]*n_embd_out + column);
            sum += p;
            ++n_options;
        }
        if (n_options == 0) {
            reason = "group " + std::to_string(g) + " has no option";
            return false;
        }
        // Anchor padding to a score from this group. Index zero can belong
        // to another group with a much larger score and defeat the mask.
        int32_t anchor = 0;
        for (uint32_t j = 0; j < target.n_opt_max; ++j) {
            const size_t k = (size_t) g*target.n_opt_max + j;
            if (target.rows[k] >= 0) {
                anchor = index_host[k];
                break;
            }
        }
        for (uint32_t j = 0; j < target.n_opt_max; ++j) {
            const size_t k = (size_t) g*target.n_opt_max + j;
            if (target.rows[k] == -1) {
                index_host[k] = anchor;
            }
        }
        if (std::fabs(sum - 1.0) > 1.0e-3) {
            reason = "group " + std::to_string(g) + ": the targets sum to " + std::to_string(sum) + ", not 1";
            return false;
        }
    }
    return true;
}

} // namespace retro
