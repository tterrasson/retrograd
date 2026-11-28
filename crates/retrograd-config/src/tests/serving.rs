use super::write_config;
use crate::*;

/// `[serving.experts]` reaches the run config with its spellings validated,
/// `auto` included - the planner resolves it when the run is created.
#[test]
fn the_serving_experts_section_builds_and_validates() {
    let base = "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n";

    let (_tmp, absent) = write_config(base);
    assert!(load(&absent).unwrap().serving.is_none());

    let (_tmp, host) = write_config(&format!(
        "{base}[serving.experts]\nplacement='host'\nhost_layers=2\ndevice_cache='6GiB'\nhistory_dir='state/experts'\nroute_sample_every=4\nrepin_every=512\n"
    ));
    let experts = load(&host).unwrap().serving.unwrap().experts;
    assert_eq!(
        experts.repin_every.map(std::num::NonZeroU32::get),
        Some(512)
    );
    assert_eq!(experts.placement.as_deref(), Some("host"));
    assert_eq!(experts.host_layers, Some(2));
    assert_eq!(
        experts.history_dir.as_deref(),
        Some(host.parent().unwrap().join("state/experts").as_path())
    );
    assert_eq!(
        experts.route_sample_every.map(std::num::NonZeroU32::get),
        Some(4)
    );
    assert_eq!(
        experts.device_cache,
        Some(DeviceCacheRequest::Bytes(6 * (1 << 30)))
    );
    assert!(!experts.needs_planner());
    assert_eq!(
        experts.to_placement().unwrap(),
        retrograd_core::ExpertPlacement {
            mode: retrograd_core::ExpertPlacementMode::Host,
            host_layers: 2,
            device_cache_bytes: 6 * (1 << 30),
        }
    );

    let (_tmp, automatic) = write_config(&format!(
        "{base}[serving.experts]\nplacement='auto'\ndevice_cache='auto'\n"
    ));
    let experts = load(&automatic).unwrap().serving.unwrap().experts;
    assert!(experts.needs_planner());
    assert!(experts.to_placement().is_err());

    let (_tmp, bad_placement) =
        write_config(&format!("{base}[serving.experts]\nplacement='sideways'\n"));
    let error = load(&bad_placement).unwrap_err().to_string();
    assert!(error.contains("serving.experts.placement"), "{error}");

    let (_tmp, bad_cache) =
        write_config(&format!("{base}[serving.experts]\ndevice_cache='a lot'\n"));
    let error = load(&bad_cache).unwrap_err().to_string();
    assert!(error.contains("serving.experts.device_cache"), "{error}");

    // history_dir alone is enough: the sample interval defaults at the caller.
    let (_tmp, history_only) = write_config(&format!(
        "{base}[serving.experts]\nhistory_dir='state/experts'\n"
    ));
    let experts = load(&history_only).unwrap().serving.unwrap().experts;
    assert!(experts.history_dir.is_some());
    assert!(experts.route_sample_every.is_none());

    let (_tmp, empty_history) = write_config(&format!("{base}[serving.experts]\nhistory_dir=''\n"));
    let error = load(&empty_history).unwrap_err().to_string();
    assert!(error.contains("serving.experts.history_dir"), "{error}");

    let (_tmp, orphan_sample) =
        write_config(&format!("{base}[serving.experts]\nroute_sample_every=4\n"));
    let error = load(&orphan_sample).unwrap_err().to_string();
    assert!(
        error.contains("serving.experts.route_sample_every"),
        "{error}"
    );

    let (_tmp, zero_sample) = write_config(&format!(
        "{base}[serving.experts]\nhistory_dir='state'\nroute_sample_every=0\n"
    ));
    let error = load(&zero_sample).unwrap_err().to_string();
    assert!(
        error.contains("serving.experts.route_sample_every"),
        "{error}"
    );

    // Pins learn from the routing counts: no history, no pins.
    for section in ["repin_every=512", "history_dir='state'\nrepin_every=0"] {
        let (_tmp, bad_repin) = write_config(&format!("{base}[serving.experts]\n{section}\n"));
        let error = load(&bad_repin).unwrap_err().to_string();
        assert!(error.contains("serving.experts.repin_every"), "{error}");
    }
}
