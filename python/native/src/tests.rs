//! Unit tests for the pure helpers: the export-coverage refusal and the
//! trainable-policy selection rules.

use crate::parse::parse_trainable;
use crate::trainer::adapter::check_model_export;


    // No fixture reaches this branch, so it is exercised here.
    #[test]
    fn a_model_export_is_refused_for_an_architecture_no_row_covers() {
        let message = check_model_export(Some("gpt2")).expect_err("gpt2 has no row");
        assert!(message.contains("'gpt2'"), "{message}");
        assert!(
            message.contains("qwen2"),
            "the refusal names what is covered"
        );
        // Being listed is not enough: the row must grant the export.
        assert!(check_model_export(Some("llama")).is_err());
        assert!(check_model_export(Some("qwen2")).is_ok());
        assert!(check_model_export(None).is_ok());
    }

    #[test]
    fn a_selection_the_policy_would_ignore_is_refused_on_both_sides() {
        assert!(parse_trainable("lora", "all", vec![], false, false, false).is_ok());
        assert!(parse_trainable("lora", "all", vec![], true, false, false).is_err());
        assert!(parse_trainable("lora", "last:2", vec![], false, false, false).is_err());
        assert!(parse_trainable("full", "all", vec![], false, false, false).is_ok());
        assert!(parse_trainable("full", "all", vec![], false, true, false).is_err());
        assert!(parse_trainable("partial", "all", vec![], false, false, false).is_err());
        assert!(
            parse_trainable("partial", "all", vec!["attn".into()], false, false, false).is_ok()
        );
        // Hybrid takes norms and biases beside the adapter, and nothing else.
        assert!(parse_trainable("hybrid", "all", vec![], true, true, false).is_ok());
        assert!(parse_trainable("hybrid", "all", vec!["attn".into()], true, false, false).is_err());
        assert!(parse_trainable("hybrid", "all", vec![], true, false, true).is_err());
    }

    // The frontend must accept exactly the strings the runtime's parser accepts.
    #[test]
    fn a_layer_range_accepts_here_what_the_runtime_accepts() {
        let range = |layers: &str| {
            parse_trainable("partial", layers, vec!["attn".into()], false, false, false)
        };
        assert!(range("1..abc").is_err());
        assert!(range("1..4294967296").is_err());
        assert!(range("last:99999999999999999999").is_err());
        assert!(range("00..02").is_ok());
        assert!(range("last:+2").is_ok());
        assert!(range("0..4294967295").is_ok());
    }
