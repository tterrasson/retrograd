use retrograd_core::{LoraDtype, TargetSet};

use super::write_config;
use crate::*;

#[test]
fn targets_expand_aliases() {
    let TargetSet::Patterns(patterns) = parse_targets(&[
        "q".into(),
        "v".into(),
        "ffn_gate".into(),
        "blk.0.ffn_up.weight".into(),
    ])
    .unwrap() else {
        panic!("explicit targets should produce patterns")
    };
    assert_eq!(
        patterns,
        [
            "blk.*.attn_q.weight",
            "blk.*.attn_v.weight",
            "blk.*.ffn_gate.weight",
            "blk.0.ffn_up.weight",
        ]
    );
    assert!(matches!(parse_targets(&[]).unwrap(), TargetSet::Auto));
    assert!(parse_targets(&["auto".into(), "q".into()]).is_err());
    assert!(parse_targets(&["not-a-target".into()]).is_err());
}

/// An omitted `lora.targets` trains every projection; only an explicit
/// `['auto']` hands the choice back to the runtime.
#[test]
fn omitted_targets_default_to_every_projection() {
    let base =
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n";
    let (_tmp, default_file) = write_config(&format!("{base}[sft]\ndata='data.txt'\n"));
    assert_eq!(
        load(&default_file).unwrap().lora.unwrap().config.targets,
        TargetSet::Patterns(vec![
            "blk.*.attn_q.weight".into(),
            "blk.*.attn_k.weight".into(),
            "blk.*.attn_v.weight".into(),
            "blk.*.attn_output.weight".into(),
            "blk.*.ffn_up.weight".into(),
            "blk.*.ffn_down.weight".into(),
            "blk.*.ffn_gate.weight".into(),
        ])
    );

    let (_tmp, auto_file) =
        write_config(&format!("{base}targets=['auto']\n[sft]\ndata='data.txt'\n"));
    assert_eq!(
        load(&auto_file).unwrap().lora.unwrap().config.targets,
        TargetSet::Auto
    );
}

#[test]
fn lora_dtype_defaults_to_f16_and_accepts_only_f16_or_f32() {
    let (_tmp, default_file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n",
    );
    assert_eq!(
        load(&default_file).unwrap().lora.unwrap().config.dtype,
        LoraDtype::F16
    );

    let (_tmp, f32_file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\ndtype='f32'\n[sft]\ndata='data.txt'\n",
    );
    assert_eq!(
        load(&f32_file).unwrap().lora.unwrap().config.dtype,
        LoraDtype::F32
    );

    let (_tmp, invalid_file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\ndtype='bf16'\n[sft]\ndata='data.txt'\n",
    );
    assert!(
        load(&invalid_file)
            .unwrap_err()
            .to_string()
            .contains("dtype")
    );
}

#[test]
fn init_adapter_resolves_and_rejects_creation_keys() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\ninit_adapter='adapter.gguf'\n[sft]\ndata='data.txt'\n",
    );
    let loaded = load(&file).unwrap();
    assert_eq!(
        loaded.lora.unwrap().init_adapter,
        Some(file.parent().unwrap().join("adapter.gguf"))
    );

    for conflicting in [
        "rank=4",
        "alpha=8.0",
        "seed=1",
        "dtype='f16'",
        "targets=['q']",
    ] {
        let source = format!(
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\ninit_adapter='adapter.gguf'\n{conflicting}\n[sft]\ndata='data.txt'\n"
        );
        let (_tmp, file) = write_config(&source);
        let error = load(&file).unwrap_err();
        assert!(
            error.to_string().contains("init_adapter"),
            "{conflicting}: {error}"
        );
    }
}
