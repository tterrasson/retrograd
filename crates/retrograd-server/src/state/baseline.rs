use retrograd_plan::budget::MemoryBaseline;

/// Measures the machine, once, before this process has allocated anything.
///
/// The type itself is plain data in `retrograd-plan`; reading a device is what
/// needs the FFI, so it lives here. Taken at startup on purpose:
/// `DeviceMemory::used` is a device-wide reading, so it contains the compositor
/// and every other process. Measuring it later would fold our own allocations
/// into the baseline and double-count them.
pub fn measure_baseline() -> MemoryBaseline {
    let host_used = retrograd_memory::snapshot()
        .map(|snapshot| snapshot.footprint)
        .unwrap_or(0);
    baseline_from(
        retrograd_memory::device_snapshot(),
        retrograd_memory::system_memory_bytes(),
        host_used,
    )
}

/// The rule the three readings are folded into, without the readings - so the
/// CPU-only case is testable on a machine that has a GPU, and the reverse.
pub(crate) fn baseline_from(
    device: Option<retrograd_memory::DeviceMemory>,
    host_total: Option<u64>,
    host_used: u64,
) -> MemoryBaseline {
    // A device whose reported total is the system's RAM is not a separate pool.
    // This is the observable signal: `ggml_backend_dev_memory` on a unified-memory
    // backend reports the machine's memory, and treating it as independent VRAM
    // would let the resolver promise the model twice.
    //
    // No device at all (a CPU-only build, or a machine with no GPU) is the same
    // situation taken to its limit: the run's "device" *is* the CPU, so its
    // footprint is drawn from RAM. Reporting no device total would leave the VRAM
    // budget at zero - and the planner charges the weights, the KV cache and the compute
    // buffers to the device side, so *every* configuration would be refused,
    // however small the model.
    let unified = match (device.map(|device| device.total), host_total) {
        (Some(device_total), Some(host_total)) => {
            device_total.abs_diff(host_total) < host_total / 8
        }
        (None, Some(_)) => true,
        _ => false,
    };
    MemoryBaseline {
        // Host figures on the CPU-only path, so the single unified budget is the
        // machine's, measured the same way on both sides.
        device_total: device.map(|device| device.total).or(host_total),
        device_used: device
            .map(retrograd_memory::DeviceMemory::used)
            .unwrap_or(host_used),
        host_total,
        host_used,
        unified,
    }
}
