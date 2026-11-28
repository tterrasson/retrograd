//! CUDA registration and the isolated elementwise backward ops (silu, rms-norm, l2-norm, soft-max, get-rows back), each probed against the CPU reference.

mod common;

#[cfg(retro_cuda)]
use common::cuda_probe::*;
#[cfg(retro_cuda)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_cuda)]
fn softmax_rows(values: &[f32], width: usize) -> Vec<f32> {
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

#[cfg(retro_cuda)]
fn compare_binary_op(
    op: ProbeOp,
    shape: [i64; 4],
    src0: &[f32],
    src1: &[f32],
    params: [f32; 2],
    tolerance: f32,
) {
    let n = shape.iter().product::<i64>() as usize;
    let cpu = probe_op(
        op,
        false,
        ProbeInputs::pair(shape, src0, shape, src1),
        params,
        n,
    )
    .expect("CPU reference probe");
    let cuda = probe_op(
        op,
        true,
        ProbeInputs::pair(shape, src0, shape, src1),
        params,
        n,
    )
    .expect("CUDA probe");
    assert_close(op, &cpu, &cuda, tolerance);
}

#[cfg(retro_cuda)]
#[test]
fn cuda_build_registers_a_cuda_gpu() {
    let list = retrograd::backend_list().expect("backend list");
    eprintln!("registered ggml devices:\n{list}");
    // A retro_cuda build always links ggml-cuda, so the device must register.
    // Whether it initializes is checked separately by cuda_available().
    assert!(
        common::cuda_registered(),
        "a CUDA build must register a CUDA GPU device:\n{list}"
    );
}

#[cfg(retro_cuda)]
#[test]
fn silu_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let shape = [1000, 1, 1, 1];
    compare_binary_op(
        ProbeOp::SiluBack,
        shape,
        &pseudo_random(1000, 0x1234, 1.0),
        &pseudo_random(1000, 0x5678, 6.0),
        [0.0, 0.0],
        1.0e-5,
    );
}

#[cfg(retro_cuda)]
#[test]
fn rms_norm_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let shape = [100, 4, 1, 1];
    compare_binary_op(
        ProbeOp::RmsNormBack,
        shape,
        &pseudo_random(400, 0x2234, 1.0),
        &pseudo_random(400, 0x6678, 2.0),
        [1.0e-5, 0.0],
        2.0e-4,
    );
}

#[cfg(retro_cuda)]
#[test]
fn l2_norm_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let shape = [100, 4, 1, 1];
    compare_binary_op(
        ProbeOp::L2NormBack,
        shape,
        &pseudo_random(400, 0x2244, 1.0),
        &pseudo_random(400, 0x6688, 2.0),
        [1.0e-5, 0.0],
        2.0e-4,
    );
}

#[cfg(retro_cuda)]
#[test]
fn soft_max_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let shape = [128, 5, 1, 1];
    let dy = pseudo_random(640, 0x3234, 1.0);
    let y = softmax_rows(&pseudo_random(640, 0x7678, 3.0), 128);
    compare_binary_op(
        ProbeOp::SoftMaxBack,
        shape,
        &dy,
        &y,
        [0.088_388_35, 0.0],
        1.0e-5,
    );
}

#[cfg(retro_cuda)]
#[test]
fn get_rows_back_cuda_matches_cpu_in_isolation() {
    if !cuda_available() {
        eprintln!("skipping: no CUDA device available");
        return;
    }
    let grad_shape = [32, 4, 1, 1];
    let index_shape = [4, 1, 1, 1];
    let output_shape = [32, 7, 1, 1];
    let grad = pseudo_random(128, 0x4234, 1.0);
    let indices = [1.0, 5.0, 1.0, 3.0];
    let output_template = vec![0.0; 32 * 7];
    let cpu = probe_op(
        ProbeOp::GetRowsBack,
        false,
        ProbeInputs::pair(grad_shape, &grad, index_shape, &indices)
            .with_src2(Some((output_shape, &output_template))),
        [0.0, 0.0],
        output_template.len(),
    )
    .expect("CPU get_rows_back probe");
    let cuda = probe_op(
        ProbeOp::GetRowsBack,
        true,
        ProbeInputs::pair(grad_shape, &grad, index_shape, &indices)
            .with_src2(Some((output_shape, &output_template))),
        [0.0, 0.0],
        output_template.len(),
    )
    .expect("CUDA get_rows_back probe");
    assert_close(ProbeOp::GetRowsBack, &cpu, &cuda, 1.0e-6);
}

