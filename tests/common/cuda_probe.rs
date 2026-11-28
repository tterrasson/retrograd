//! Helpers shared by the `cuda_backend_*` integration binaries: the device
//! availability probe, the deterministic input generator, and the CPU-vs-CUDA
//! comparator used by every op family.

#[cfg(retro_cuda)]
pub fn cuda_available() -> bool {
    super::cuda_registered() && retrograd::gpu_runtime_available()
}

#[cfg(retro_cuda)]
pub use super::probe_inputs::{pseudo_random, softmax_rows};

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
