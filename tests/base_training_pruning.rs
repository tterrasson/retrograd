//! The frozen prefix: same-size selections at different heights cost strictly
//! less optimizer compute as the lowest trainable block rises.

mod common;

use common::base_training::{assert_the_frozen_prefix_is_pruned, fixture, tiny_fixture};

/// On the download fixture, 14 blocks of a real width. Measured here: the
/// optimizer compute buffer falls from about 25 MB at block 0 to about 4.4 MB
/// at the last block, roughly linearly.
#[test]
fn the_backward_prunes_the_blocks_below_the_lowest_trainable_one() {
    let model = fixture!();
    let _guard = common::serialize_models();
    assert_the_frozen_prefix_is_pruned(&model, "lfm2 fixture");
}

/// The same check on a second architecture: a model whose prefix did not
/// prune would make the span multiplier in `retrograd_plan::cost` an
/// under-estimate.
#[test]
fn the_backward_prunes_the_prefix_on_a_second_architecture() {
    let model = tiny_fixture!();
    let _guard = common::serialize_models();
    assert_the_frozen_prefix_is_pruned(&model, "generated qwen2 fixture");
}
