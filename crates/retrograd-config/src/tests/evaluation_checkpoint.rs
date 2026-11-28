use super::write_config;
use crate::*;

#[test]
fn evaluation_and_checkpoint_policy_are_shared_and_resolve_paths() {
    let (_tmp, file) = write_config(concat!(
        "[run]\nalgorithm='sft'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[evaluation]\ndata='eval.txt'\nevery_iterations=2\npatience=3\nmin_delta=0.01\nmax_examples=16\n",
        "[checkpoint]\ndirectory='checkpoints'\nmode='steps_and_best_eval'\nevery_steps=10\n",
        "[sft]\ndata='train.txt'\n",
    ));
    let loaded = load(&file).unwrap();
    let evaluation = loaded.evaluation.unwrap();
    assert_eq!(evaluation.data, file.parent().unwrap().join("eval.txt"));
    assert_eq!(evaluation.every_iterations, 2);
    assert_eq!(evaluation.patience, Some(3));
    assert_eq!(evaluation.min_delta, 0.01);
    assert_eq!(evaluation.max_examples, Some(16));
    let checkpoint = loaded.checkpoint.unwrap();
    assert_eq!(
        checkpoint.directory,
        file.parent().unwrap().join("checkpoints")
    );
    assert_eq!(checkpoint.mode, CheckpointMode::StepsAndBestEval);
    assert_eq!(checkpoint.every_steps, Some(10));
}

#[test]
fn resume_from_resolves_and_excludes_a_cold_adapter_load() {
    let base = "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[sft]\ndata='train.txt'\n";
    let checkpoint = "[checkpoint]\ndirectory='ckpt'\nmode='steps'\nevery_steps=2\nresume_from='ckpt/step-000000000010.state'\n";

    let (_tmp, file) = write_config(&format!(
        "{base}[output]\npath='out.gguf'\n[lora]\n{checkpoint}"
    ));
    let loaded = load(&file).unwrap();
    assert_eq!(
        loaded.checkpoint.unwrap().resume_from,
        Some(file.parent().unwrap().join("ckpt/step-000000000010.state"))
    );

    // A resume restores its own adapter, so pairing it with a cold adapter
    // load would leave which weights actually train ambiguous.
    let (_tmp, file) = write_config(&format!(
        "{base}[output]\npath='out.gguf'\n[lora]\ninit_adapter='adapter.gguf'\n{checkpoint}"
    ));
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("mutually exclusive"), "{error}");
}

#[test]
fn evaluation_and_checkpoint_defaults_and_dependencies_are_validated() {
    let base = "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='train.txt'\n";

    let (_tmp, file) = write_config(&format!("{base}[evaluation]\ndata='eval.txt'\n"));
    let evaluation = load(&file).unwrap().evaluation.unwrap();
    assert_eq!(evaluation.every_iterations, 1);
    assert_eq!(evaluation.patience, None);
    assert_eq!(evaluation.min_delta, 0.0);
    assert_eq!(evaluation.max_examples, None);

    for section in [
        "[evaluation]\ndata='eval.txt'\nevery_iterations=0\n",
        "[evaluation]\ndata='eval.txt'\npatience=0\n",
        "[evaluation]\ndata='eval.txt'\nmin_delta=-0.1\n",
        "[evaluation]\ndata='eval.txt'\nmax_examples=0\n",
        "[checkpoint]\ndirectory='ckpt'\nmode='steps'\n",
        "[checkpoint]\ndirectory='ckpt'\nmode='best_eval'\n",
        "[checkpoint]\ndirectory='ckpt'\nmode='best_eval'\nevery_steps=2\n[evaluation]\ndata='eval.txt'\n",
        "[checkpoint]\ndirectory='ckpt'\nmode='sometimes'\n",
    ] {
        let (_tmp, file) = write_config(&format!("{base}{section}"));
        assert!(
            load(&file).is_err(),
            "section should be rejected: {section}"
        );
    }
}
