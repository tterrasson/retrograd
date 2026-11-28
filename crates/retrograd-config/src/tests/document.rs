use std::fs;
use std::path::{Path, PathBuf};

use retrograd_core::{Device, LrScheduler};
use retrograd_dataset::DataFormat;

use super::write_config;
use crate::common::{parse_data_format, parse_scheduler};
use crate::*;

/// The shipped examples are the documentation a reader copies first, so a
/// rename of the `[training]` surface has to reach them or they teach a
/// spelling the loader rejects. `load` does not touch the filesystem beyond
/// the document itself, so this is a validation pass, not a run.
#[test]
fn every_shipped_example_still_loads() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("examples");
    let mut checked = 0;
    let mut pending = vec![examples];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read examples") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path.extension().is_none_or(|ext| ext != "toml") {
                continue;
            }
            // A params-only document has no `[run]`: it is a partial tree for
            // the server's resolver, not a configuration.
            let source = fs::read_to_string(&path).expect("read example");
            if !source.lines().any(|line| line.trim_end() == "[run]") {
                continue;
            }
            // The shipped examples point at the CPU fixture, which this lane
            // does not fetch, so it supplies a path: what is under test is
            // the rest of the document, not where the GGUF lives.
            let overrides = ModelOverride {
                path: Some(PathBuf::from("model.gguf")),
                device: None,
            };
            load_with(&path, overrides)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            checked += 1;
        }
    }
    // The three smoke configurations: SFT, PPO and GRPO.
    assert!(checked >= 3, "only {checked} examples were checked");
}

#[test]
fn resolves_paths_from_the_config_directory() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n",
    );
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.model, file.parent().unwrap().join("model.gguf"));
    assert_eq!(loaded.training.max_grad_norm, 1.0);
    assert!(
        matches!(loaded.algorithm, Algorithm::Sft(SftConfig { data, .. }) if data == file.parent().unwrap().join("data.txt"))
    );
}

/// A document may leave `[model]` out entirely when the frontend supplies
/// it - that is what `train --model` is. The override is an input to the
/// build, so the document that has no path still has to build; and the
/// override's path is the caller's, not resolved against the document's
/// directory the way a written one is.
#[test]
fn the_model_override_stands_in_for_a_missing_model_section() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n",
    );
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("[model].path is missing"), "{error}");

    let loaded = load_with(
        &file,
        ModelOverride {
            path: Some(PathBuf::from("elsewhere/model.gguf")),
            device: Some(Device::Cpu),
        },
    )
    .unwrap();
    assert_eq!(loaded.model, PathBuf::from("elsewhere/model.gguf"));
    assert_eq!(loaded.training.device, Device::Cpu);
}

/// `--model` wins over a written `[model].path`, and `--device` over
/// `[model].device`: the flag exists to swap a model without editing the
/// TOML, which it would not do if the document had the last word.
#[test]
fn the_model_override_outranks_a_written_model_section() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\ndevice='gpu'\n\
         [output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n",
    );
    let loaded = load_with(
        &file,
        ModelOverride {
            path: Some(PathBuf::from("/other/model.gguf")),
            device: Some(Device::Cpu),
        },
    )
    .unwrap();
    assert_eq!(loaded.model, PathBuf::from("/other/model.gguf"));
    assert_eq!(loaded.training.device, Device::Cpu);
}

#[test]
fn algorithm_sections_no_longer_accept_evaluation_data() {
    let (_tmp, file) = write_config(concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[sft]\ndata='train.txt'\neval_data='eval.txt'\n",
    ));
    assert!(
        load(&file)
            .unwrap_err()
            .to_string()
            .contains("invalid TOML")
    );
}

#[test]
fn scientific_notation_is_accepted_for_float_settings() {
    let (_tmp, file) = write_config(concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\nalpha=1.6e1\n",
        "[training]\nlr=5e-6\nweight_decay=1E-2\nmax_grad_norm=1.5e0\n",
        "[sft]\ndata='data.txt'\n",
    ));
    let loaded = load(&file).unwrap();
    assert_eq!(loaded.training.learning_rate, 5e-6);
    assert_eq!(loaded.training.weight_decay, 1e-2);
    assert_eq!(loaded.training.max_grad_norm, 1.5);
    assert_eq!(loaded.lora.unwrap().config.alpha, 16.0);
}

#[test]
fn rejects_unknown_keys_before_model_loading() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\nunknown=true\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n",
    );
    assert!(
        load(&file)
            .unwrap_err()
            .to_string()
            .contains("invalid TOML")
    );
}

#[test]
fn parsers_accept_documented_aliases_and_reject_unknown_values() {
    assert_eq!(
        parse_scheduler(" CONSTANT ").unwrap(),
        LrScheduler::Constant
    );
    assert_eq!(parse_scheduler("linear").unwrap(), LrScheduler::Linear);
    assert_eq!(parse_scheduler("Cosine").unwrap(), LrScheduler::Cosine);
    assert!(parse_scheduler("cyclic").is_err());

    for alias in ["text", "txt"] {
        assert_eq!(parse_data_format(alias).unwrap(), DataFormat::Text);
    }
    for alias in ["jsonl", "chat", "chat-jsonl"] {
        assert_eq!(parse_data_format(alias).unwrap(), DataFormat::ChatJsonl);
    }
    assert!(parse_data_format("csv").is_err());
}

#[test]
fn selected_algorithm_requires_exactly_its_own_section() {
    for (algorithm, section, expected) in [
        ("sft", "", "[sft] is required"),
        ("ppo", "", "[ppo] is required"),
        ("grpo", "", "[grpo] is required"),
        ("agent_grpo", "", "[agent] is required"),
        ("unknown", "", "must be one of"),
        (
            "sft",
            "[sft]\ndata='data.txt'\n[ppo]\nprompts='p.jsonl'\nreward_command=['r']\nupdates=1\nrollout_batch_size=1\nppo_epochs=1\nclip_range=0.2\nkl_coefficient=0.0\n[ppo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=1\nseed=1\n",
            "only the section",
        ),
    ] {
        let source = format!(
            "[run]\nalgorithm='{algorithm}'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n{section}"
        );
        let (_tmp, file) = write_config(&source);
        let error = load(&file).unwrap_err();
        assert!(error.to_string().contains(expected), "{algorithm}: {error}");
    }
}
