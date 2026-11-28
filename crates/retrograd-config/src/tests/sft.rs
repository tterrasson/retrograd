use super::write_config;
use crate::*;

#[test]
fn sft_template_variables_reach_the_run_as_a_json_object() {
    let (_tmp, file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\ntemplate_variables={ enable_thinking = false }\n",
    );
    let loaded = load(&file).unwrap();
    let Algorithm::Sft(sft) = &loaded.algorithm else {
        panic!("an SFT config");
    };
    // Same crossing as `[agent] template_variables`: `false` stays a boolean.
    assert_eq!(
        sft.template_variables_json(),
        r#"{"enable_thinking":false}"#
    );
}

#[test]
fn sft_shuffles_by_default_seeded_from_the_lora_seed() {
    let (_tmp, default_file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\nseed=7\n[sft]\ndata='data.txt'\n",
    );
    let loaded = load(&default_file).unwrap();
    assert!(matches!(loaded.algorithm, Algorithm::Sft(SftConfig { shuffle, .. }) if shuffle));
    assert!(loaded.training.shuffle_dataset);
    // The runtime reads the seed from `training`, so the two must agree: a
    // shuffle silently running on 42 while the config names 7 is exactly
    // the class of bug this pair exists to prevent.
    assert_eq!(loaded.training.shuffle_seed, 7);

    let (_tmp, off_file) = write_config(
        "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\nshuffle=false\n",
    );
    let loaded = load(&off_file).unwrap();
    assert!(matches!(loaded.algorithm, Algorithm::Sft(SftConfig { shuffle, .. }) if !shuffle));
    assert!(!loaded.training.shuffle_dataset);
    assert_eq!(loaded.training.shuffle_seed, 42, "the lora.seed default");
}
