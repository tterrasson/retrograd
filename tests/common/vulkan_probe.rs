//! Helpers shared by the `vulkan_backend_*` integration binaries: the device
//! availability probes, the deterministic input generator and row softmax, and
//! the CPU-vs-Vulkan comparator used by every op family.

#[cfg(retro_vulkan)]
pub fn vulkan_registered() -> bool {
    retrograd::backend_list()
        .map(|list| list.lines().any(|line| line.starts_with("gpu\tVulkan")))
        .unwrap_or(false)
}

#[cfg(retro_vulkan)]
pub fn vulkan_available() -> bool {
    vulkan_registered() && retrograd::gpu_runtime_available()
}

#[cfg(retro_vulkan)]
pub use super::probe_inputs::{pseudo_random, softmax_rows};

#[cfg(retro_vulkan)]
pub fn assert_close(op: ProbeOp, cpu: &[f32], vulkan: &[f32], tolerance: f32) {
    assert_eq!(cpu.len(), vulkan.len());
    let mut max_abs = 0.0_f32;
    for (index, (&expected, &actual)) in cpu.iter().zip(vulkan).enumerate() {
        let difference = (expected - actual).abs();
        max_abs = max_abs.max(difference);
        assert!(
            difference <= tolerance,
            "{op:?} differs at {index}: cpu={expected}, vulkan={actual}, diff={difference}, tolerance={tolerance}"
        );
    }
    eprintln!("{op:?}: max|cpu-vulkan|={max_abs:e}");
}

#[cfg(retro_vulkan)]
use retrograd::ProbeOp;
