//! Cross-entropy loss and its backward on Vulkan against the CPU reference.

mod common;

#[cfg(retro_vulkan)]
use common::vulkan_probe::*;
#[cfg(retro_vulkan)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_vulkan)]
#[test]
fn cross_entropy_loss_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }

    // The dense CE forward. Logits random, labels a
    // valid distribution per row. The row widths pick the three regimes of the
    // shader's strided reduction: a vocab-sized row, a row narrower than the
    // 128-wide workgroup, and a width that is not a multiple of it. Output is one
    // scalar accumulated with atomic adds, so this also checks the host zero-fill.
    let shapes: [[i64; 4]; 4] = [
        [4096, 7, 1, 1],
        [151, 3, 1, 1],
        [33, 2, 1, 1],
        [128, 1, 1, 1],
    ];
    for (k, ne) in shapes.iter().enumerate() {
        let n = ne.iter().product::<i64>() as usize;
        let width = ne[0] as usize;
        let logits = pseudo_random(n, 0x4444 + k as u64, 4.0);
        let labels = softmax_rows(&pseudo_random(n, 0x8888 + k as u64, 8.0), width);
        let cpu = probe_op(
            ProbeOp::CrossEntropyLoss,
            false,
            ProbeInputs::pair(*ne, &logits, *ne, &labels),
            [0.0, 0.0],
            1,
        )
        .expect("CPU cross_entropy_loss probe");
        let vulkan = probe_op(
            ProbeOp::CrossEntropyLoss,
            true,
            ProbeInputs::pair(*ne, &logits, *ne, &labels),
            [0.0, 0.0],
            1,
        )
        .expect("Vulkan cross_entropy_loss probe");
        // Guard against a vacuous pass on a zero loss.
        assert!(
            cpu[0].abs() > 1e-3,
            "CrossEntropyLoss case {k}: CPU loss unexpectedly ~0 ({})",
            cpu[0]
        );
        assert_close(ProbeOp::CrossEntropyLoss, &cpu, &vulkan, 1.0e-4);
    }
}

#[cfg(retro_vulkan)]
#[test]
fn cross_entropy_loss_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
        return;
    }
    let nc = 64_i64;
    let nr = 4_i64;
    let logits = pseudo_random((nc * nr) as usize, 0xce11, 3.0);
    // one-hot labels: every row active, so nactive == nr on both backends.
    let mut labels = vec![0.0_f32; (nc * nr) as usize];
    for row in 0..nr {
        let hot = (row as usize * 7 + 3) % nc as usize;
        labels[row as usize * nc as usize + hot] = 1.0;
    }
    let grad = [1.5_f32];
    let out_len = (nc * nr) as usize;
    let cpu = probe_op(
        ProbeOp::CrossEntropyLossBack,
        false,
        ProbeInputs::pair([1, 1, 1, 1], &grad, [nc, nr, 1, 1], &logits)
            .with_src2(Some(([nc, nr, 1, 1], &labels))),
        [0.0, 0.0],
        out_len,
    )
    .expect("CPU cross_entropy_loss_back probe");
    let vulkan = probe_op(
        ProbeOp::CrossEntropyLossBack,
        true,
        ProbeInputs::pair([1, 1, 1, 1], &grad, [nc, nr, 1, 1], &logits)
            .with_src2(Some(([nc, nr, 1, 1], &labels))),
        [0.0, 0.0],
        out_len,
    )
    .expect("Vulkan cross_entropy_loss_back probe");
    assert_close(ProbeOp::CrossEntropyLossBack, &cpu, &vulkan, 1.0e-5);
}

