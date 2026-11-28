//! Helpers shared by the `cuda_backend_*` integration binaries: the device
//! availability probe, the deterministic input generator, and the CPU-vs-CUDA
//! comparator used by every op family.

#[cfg(retro_cuda)]
pub fn cuda_available() -> bool {
    super::cuda_registered() && retrograd::gpu_runtime_available()
}

#[cfg(retro_cuda)]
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

#[cfg(retro_cuda)]
pub fn assert_close(op: ProbeOp, cpu: &[f32], cuda: &[f32], tolerance: f32) {
    assert_eq!(cpu.len(), cuda.len());
    let mut max_abs = 0.0_f32;
    for (index, (&expected, &actual)) in cpu.iter().zip(cuda).enumerate() {
        let difference = (expected - actual).abs();
        max_abs = max_abs.max(difference);
        assert!(
            difference <= tolerance,
            "{op:?} differs at {index}: cpu={expected}, cuda={actual}, diff={difference}, tolerance={tolerance}"
        );
    }
    eprintln!("{op:?}: max|cpu-cuda|={max_abs:e} (tolerance {tolerance:e})");
}

#[cfg(retro_cuda)]
use retrograd::ProbeOp;
