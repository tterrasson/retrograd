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
pub fn pseudo_random(n: usize, seed: u64, range: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            let unit = (bits as f32) / ((1_u32 << 24) as f32);
            (unit * 2.0 - 1.0) * range
        })
        .collect()
}

#[cfg(retro_vulkan)]
pub fn softmax_rows(values: &[f32], width: usize) -> Vec<f32> {
    values
        .chunks(width)
        .flat_map(|row| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<_> = row.iter().map(|value| (value - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.into_iter().map(move |value| value / sum)
        })
        .collect()
}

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
