//! Vulkan registration and the isolated elementwise backward ops (silu, rms-norm, l2-norm, soft-max, get-rows back), each probed against the CPU reference.

mod common;

#[cfg(retro_vulkan)]
use common::vulkan_probe::*;
#[cfg(retro_vulkan)]
use retrograd::{ProbeInputs, ProbeOp, probe_op};

#[cfg(retro_vulkan)]
fn vulkan_icd_was_explicitly_configured() -> bool {
    std::env::var_os("VK_ICD_FILENAMES").is_some() || std::env::var_os("VK_DRIVER_FILES").is_some()
}

#[cfg(retro_vulkan)]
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
    let vulkan = probe_op(
        op,
        true,
        ProbeInputs::pair(shape, src0, shape, src1),
        params,
        n,
    )
    .expect("Vulkan probe");
    assert_close(op, &cpu, &vulkan, tolerance);
}


#[cfg(retro_vulkan)]
#[test]
fn vulkan_build_registers_a_vulkan_gpu() {
    let list = retrograd::backend_list().expect("backend list");
    eprintln!("registered ggml devices:\n{list}");
    if !vulkan_registered() {
        assert!(
            !vulkan_icd_was_explicitly_configured(),
            "a Vulkan ICD was explicitly configured, but no Vulkan device was registered:\n{list}"
        );
        eprintln!("skipping runtime registration check: no Vulkan ICD/device available");
        return;
    }
    assert!(
        vulkan_registered(),
        "a Vulkan build must register a Vulkan GPU device:\n{list}"
    );
}

#[cfg(retro_vulkan)]
#[test]
fn silu_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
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

#[cfg(retro_vulkan)]
#[test]
fn rms_norm_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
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

#[cfg(retro_vulkan)]
#[test]
fn l2_norm_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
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

#[cfg(retro_vulkan)]
#[test]
fn soft_max_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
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

#[cfg(retro_vulkan)]
#[test]
fn get_rows_back_vulkan_matches_cpu_in_isolation() {
    if !vulkan_available() {
        eprintln!("skipping: no Vulkan device available");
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
    let vulkan = probe_op(
        ProbeOp::GetRowsBack,
        true,
        ProbeInputs::pair(grad_shape, &grad, index_shape, &indices)
            .with_src2(Some((output_shape, &output_template))),
        [0.0, 0.0],
        output_template.len(),
    )
    .expect("Vulkan get_rows_back probe");
    assert_close(ProbeOp::GetRowsBack, &cpu, &vulkan, 1.0e-6);
}

