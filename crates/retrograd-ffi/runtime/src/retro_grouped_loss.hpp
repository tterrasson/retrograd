#pragma once

// The grouped softmax cross-entropy, the loss of a model whose answer is read
// from its embeddings output - a decision head reading one score per option, a
// reranker reading one score per document. The fork runs the optimizer step
// (llama_opt_step_custom); this file builds the loss graph and its inputs.

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace retro {

// The targets of one grouped step. A group is a softmax over scores read from
// the embeddings output: option j of group g is column columns[g] of the output
// of batch token rows[g*n_opt_max + j]. Groups with fewer options pad with row
// -1; a padded option is masked out of the softmax and must have a zero target.
// targets[g*n_opt_max + j] is the target probability of the option (one-hot or
// soft), each group summing to 1. The scores are multiplied by inv_temperature
// before the softmax.
struct grouped_target {
    uint32_t        n_groups        = 0;
    uint32_t        n_opt_max       = 0;
    const int32_t * rows            = nullptr; // [n_groups*n_opt_max], batch token index or -1
    const int32_t * columns         = nullptr; // [n_groups]
    const float   * targets         = nullptr; // [n_groups*n_opt_max]
    float           inv_temperature = 1.0f;
    // [n_groups] or NULL. When set, the score of option j of group g is a
    // pointer product instead of a column: q.k / sqrt(n_embd_out/2), q the
    // first half of the output of batch token pointer_rows[g], k the second
    // half of the output of token rows[g*n_opt_max + j]; columns is then
    // ignored and may be NULL. n_embd_out must be even.
    const int32_t * pointer_rows    = nullptr;
};

// The masked score of a padded option. Large enough to vanish in the softmax,
// finite so that a zero target times it is zero and not NaN.
constexpr float GROUPED_LOSS_MASK = -1.0e4f;

// Nodes the grouped loss adds on top of the model graph (for the pointer loss:
// two get_rows, two views and conts, the reshapes, mul, sum_rows, scale, add,
// cross_entropy_loss and their inputs), with room to spare.
constexpr uint32_t GROUPED_LOSS_EXTRA_NODES = 32;

// The loss builder handed to llama_opt_step_custom and
// llama_opt_preflight_custom. It must outlive the call it is handed to.
class grouped_loss {
public:
    // A training step over `batch`, whose tokens with batch.logits set are the
    // outputs the target reads. The target's arrays are borrowed until the
    // step returns. An invalid target refuses the step from build(), so the
    // fork abandons it; error() then says why.
    grouped_loss(const grouped_target & target, const llama_batch & batch);
    // The preflight's loss: one group over the first two outputs, by column.
    grouped_loss();

    llama_opt_loss_builder builder();
    const std::string & error() const { return reason; }

private:
    static ggml_tensor * build(void * user_data, ggml_context * ctx, ggml_tensor * embd, ggml_tensor * logits);
    static void set_inputs(void * user_data);

    ggml_tensor * build_graph(ggml_context * ctx, ggml_tensor * embd);
    bool fill_inputs(int64_t n_embd_out);

    bool                 preflight = false;
    grouped_target       target;
    std::vector<int32_t> output_row; // per batch token, -1 without an output
    int32_t              n_outputs = 0;

    std::vector<int32_t> index_host;
    std::vector<float>   mask_host;
    std::vector<int32_t> pointer_host;

    // I32 [n_opt_max*n_groups]: flat row*n_embd_out + column, or the output row
    // of each option for a pointer loss
    ggml_tensor * index   = nullptr;
    ggml_tensor * pointer = nullptr; // I32 [n_groups], output row of each query; pointer loss only
    ggml_tensor * mask    = nullptr; // F32 [n_opt_max, n_groups], 0 or GROUPED_LOSS_MASK
    ggml_tensor * targets = nullptr; // F32 [n_opt_max, n_groups]

    std::string reason;
};

} // namespace retro
