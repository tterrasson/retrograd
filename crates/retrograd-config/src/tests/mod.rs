mod agent;
mod document;
mod evaluation_checkpoint;
mod grpo;
mod lora;
mod ppo;
mod preference;
mod sampling;
mod serving;
mod sft;
mod training;

use std::fs;
use std::path::PathBuf;

use crate::SamplingToml;

fn write_config(source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create the config directory");
    let file = dir.path().join("run.toml");
    fs::write(&file, source).unwrap();
    (dir, file)
}

fn valid_sampling() -> SamplingToml {
    SamplingToml {
        temperature: 1.0,
        top_p: 1.0,
        max_new_tokens: 8,
        seed: 7,
    }
}
