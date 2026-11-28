use std::collections::BTreeMap;

/// Backends compiled into this build, derived from the device list rather than
/// from build-time cfgs, so it reports what is actually registered.
pub(crate) fn compiled_backends() -> Vec<String> {
    let Ok(list) = retrograd_engine::backend_list() else {
        return Vec::new();
    };
    // A `BTreeMap` keyed by lowercase name: stable order, and one entry per
    // backend even when a machine registers several devices of the same kind.
    let mut seen: BTreeMap<String, ()> = BTreeMap::new();
    for line in list.lines() {
        let mut fields = line.split('\t');
        let Some(kind) = fields.next() else { continue };
        let name = fields.next().unwrap_or("");
        let label = if kind == "cpu" {
            "cpu".to_string()
        } else {
            backend_family(name)
        };
        if !label.is_empty() {
            seen.insert(label, ());
        }
    }
    seen.into_keys().collect()
}

/// Reduces a device name (`"MTL0"`, `"CUDA0"`, `"Vulkan0"`) to its backend
/// family, so `/v1/health` lists backends and not device instances.
pub(crate) fn backend_family(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    for (needle, family) in [
        ("mtl", "metal"),
        ("metal", "metal"),
        ("cuda", "cuda"),
        ("vulkan", "vulkan"),
        ("blas", "blas"),
    ] {
        if lower.contains(needle) {
            return family.to_string();
        }
    }
    lower
}
