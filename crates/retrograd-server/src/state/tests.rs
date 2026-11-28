use std::path::PathBuf;

use serde::Deserialize;

use super::backends::backend_family;
use super::baseline::baseline_from;
use super::*;

/// A CPU-only build reports no device, and the planner still charges the weights,
/// the KV cache and the compute buffers to the device side. So the baseline
/// has to hand that side the machine's RAM, as one pool: a `None` total
/// leaves the VRAM budget at zero, and the resolver then refuses every
/// configuration - the failure `tests/e2e_cpu.rs` catches.
#[test]
fn a_machine_with_no_device_draws_the_device_side_from_ram() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let baseline = baseline_from(None, Some(16 * GIB), 512 * 1024 * 1024);
    assert_eq!(baseline.device_total, Some(16 * GIB));
    assert_eq!(baseline.device_used, 512 * 1024 * 1024);
    assert!(baseline.unified, "one pool, because there is only one");

    // A real GPU whose total is the system's RAM is the same pool by the
    // 1/8 test; a discrete card is not, and keeps its own budget.
    let unified = baseline_from(
        Some(retrograd_memory::DeviceMemory {
            free: 8 * GIB,
            total: 16 * GIB,
        }),
        Some(16 * GIB),
        GIB,
    );
    assert!(unified.unified);
    assert_eq!(
        unified.device_used,
        8 * GIB,
        "device-wide, not this process"
    );
    let discrete = baseline_from(
        Some(retrograd_memory::DeviceMemory {
            free: 20 * GIB,
            total: 24 * GIB,
        }),
        Some(64 * GIB),
        GIB,
    );
    assert!(!discrete.unified);
    assert_eq!(discrete.device_total, Some(24 * GIB));

    // No reading at all on either side is not a licence to invent one.
    let blind = baseline_from(None, None, 0);
    assert_eq!(blind.device_total, None);
    assert!(!blind.unified);
}

#[test]
fn budgets_deserialize_from_every_toml_spelling() {
    #[derive(Deserialize)]
    struct Holder {
        a: BudgetRequest,
        b: BudgetRequest,
        c: BudgetRequest,
        d: BudgetRequest,
    }
    let holder: Holder =
        toml::from_str("a = 'all'\nb = '6GiB'\nc = 0.8\nd = 4096\n").expect("parse");
    assert_eq!(holder.a, BudgetRequest::All);
    assert_eq!(holder.b, BudgetRequest::Bytes(6 * 1024 * 1024 * 1024));
    assert_eq!(holder.c, BudgetRequest::Fraction(0.8));
    assert_eq!(holder.d, BudgetRequest::Bytes(4096));

    assert!(toml::from_str::<Holder>("a = 1.5\nb = 1\nc = 1\nd = 1\n").is_err());
}

#[test]
fn server_config_defaults_are_conservative() {
    let config = ServerConfig::default();
    assert_eq!(config.bind_address(), "127.0.0.1:8471");
    assert_eq!(config.concurrency(), 1);
    assert_eq!(config.state_dir(), PathBuf::from("runs"));
    assert_eq!(config.vram_budget, BudgetRequest::All);
    assert_eq!(config.ram_budget, BudgetRequest::All);
    assert!(
        config.calibrate_runs(),
        "a created run measures what it is about to load"
    );
    assert!(config.rewards.is_empty());
    config.validate().unwrap();

    let mut invalid = ServerConfig {
        max_concurrent_runs: Some(0),
        ..Default::default()
    };
    assert!(invalid.validate().is_err());
    invalid.max_concurrent_runs = Some(2);
    invalid.margin.fraction = 1.0;
    assert!(invalid.validate().is_err());
}

#[test]
fn backend_families_collapse_device_instances() {
    assert_eq!(backend_family("MTL0"), "metal");
    assert_eq!(backend_family("CUDA1"), "cuda");
    assert_eq!(backend_family("Vulkan0"), "vulkan");
    assert_eq!(backend_family("weird"), "weird");
}
