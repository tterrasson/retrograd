use retrograd_core::LrScheduler;

use super::write_config;
use crate::*;

#[test]
fn the_collection_endpoint_is_read_and_its_required_keys_are_checked() {
    let base = concat!(
        "[run]\nalgorithm='agent_grpo'\n[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[agent]\nscenarios='s.jsonl'\n",
        "[agent.environment]\ntype='http'\nbase_url='http://127.0.0.1:1'\n",
    );
    let (_tmp, file) = write_config(&format!(
        "{base}[agent.collect_api]\nbase_url='https://api.example/v1'\nmodel='teacher'\n\
         api_key_env='TEACHER_KEY'\ntemperature=0.7\n"
    ));
    let config = load(&file).expect("a document with a collection endpoint");
    let Algorithm::AgentGrpo(agent) = &config.algorithm else {
        panic!("expected an agentic algorithm");
    };
    let api = agent.collect_api.as_ref().expect("the endpoint is kept");
    assert_eq!(api.model, "teacher");
    assert_eq!(api.api_key_env, "TEACHER_KEY");
    assert_eq!(api.timeout_secs, 120);
    assert_eq!(api.temperature, Some(0.7));

    let (_tmp, file) = write_config(&format!(
        "{base}[agent.collect_api]\nbase_url='https://api.example/v1'\nmodel='teacher'\n"
    ));
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("api_key_env"), "{error}");
}

/// The agentic loop shares one document with the other algorithms. Shared
/// sections use the common schema, while sections it cannot honor are
/// rejected explicitly.
#[test]
fn an_agentic_document_shares_every_section_it_can_and_refuses_the_rest() {
    let base = concat!(
        "[run]\nalgorithm='agent_grpo'\n",
        "[model]\npath='model.gguf'\ndevice='cpu'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nctx=2048\nmicro_batch=64\nlr=1e-5\nlr_scheduler='constant'\n",
        "[metrics]\ntensorboard_dir='tb'\n",
        "[agent]\nscenarios='s.jsonl'\nupdates=3\nscenarios_per_update=2\n",
        "group_size=4\nepochs_per_update=2\nmax_new_tokens_per_turn=128\n",
        "system_suffix='Reply with one tool call.'\n",
        "template_variables={ enable_thinking = false }\n",
        "[agent.judge]\ntype='command'\ncommand=['python','judge.py']\n",
    );
    let (_tmp, file) = write_config(base);
    let config = load(&file).expect("the agentic document must load");
    let Algorithm::AgentGrpo(agent) = &config.algorithm else {
        panic!("expected an agentic algorithm");
    };
    assert_eq!(agent.config.updates, 3);
    assert_eq!(agent.config.epochs, 2);
    assert_eq!(agent.config.limits.max_new_tokens_per_turn, 128);
    assert_eq!(agent.system_suffix, "Reply with one tool call.");
    // A TOML table crosses into the JSON object the runtime hands the template; `false`
    // must stay a boolean, not become the string "false", because a template branching on
    // it would read any string as truthy.
    assert_eq!(
        agent.template_variables_json(),
        r#"{"enable_thinking":false}"#
    );
    assert!(agent.scenarios.ends_with("s.jsonl"));
    // The shared sections are read by the same code as every other
    // algorithm.
    assert_eq!(config.training.lr_scheduler, LrScheduler::Constant);
    assert_eq!(config.training.device, retrograd_core::Device::Cpu);
    assert!(config.metrics.tensorboard_dir.is_some());
    // A rollout objective: one optimizer step spans the whole context.
    assert_eq!(config.training.n_batch, config.training.n_ctx);
    // Agent GRPO uses the same batched generation geometry as single-turn
    // GRPO: both scenarios' four-member groups fit in one decode wave.
    assert_eq!(config.training.n_seq_max, 4);
    assert_eq!(config.training.generation_concurrency, 8);
    // Unset means "the whole context", decided against the loaded model.
    assert_eq!(agent.trajectory_limit(2048).unwrap(), 2048);

    for (extra, expected) in [
        // Nothing grades a trajectory here, so there is no evaluation to be
        // had - see the loader's comment on why the judge cannot stand in.
        (
            "[evaluation]\ndata='eval.jsonl'\n",
            "needs [agent.environment]",
        ),
        (
            "[grpo]\nprompts='p.jsonl'\nreward_command=['r']\nupdates=1\nprompts_per_update=1\ngroup_size=2\ngrpo_epochs=1\nclip_range_low=0.2\nclip_range_high=0.28\nkl_coefficient=0.0\n[grpo.sampling]\ntemperature=1.0\ntop_p=1.0\nmax_new_tokens=1\nseed=1\n",
            "only the section",
        ),
        // An unknown key is rejected rather than treated as a second dialect.
        (
            "[agent.environment]\ntype='local'\nallow_unsandboxd=true\n",
            "invalid TOML",
        ),
    ] {
        let (_tmp, file) = write_config(&format!("{base}{extra}"));
        let error = load(&file).unwrap_err().to_string();
        assert!(error.contains(expected), "expected {expected}, got {error}");
    }
}

/// Evaluation and checkpointing are shared machinery, and an agentic run
/// uses the same sections for them as every other algorithm - as long as
/// something grades its trajectories.
#[test]
fn an_agentic_run_evaluates_and_checkpoints_like_any_other() {
    let source = concat!(
        "[run]\nalgorithm='agent_grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nctx=2048\nmicro_batch=64\n",
        "[agent]\nscenarios='s.jsonl'\ngroup_size=4\n",
        "[agent.judge]\ntype='command'\ncommand=['judge']\n",
        "[agent.environment]\ntype='local'\nallow_unsandboxed=true\n",
        "[agent.environment.tools]\ndefault='mine'\nfiles=['tools.toml']\n",
        "[[agent.environment.tools.tool]]\nid='t'\nversion=1\ndescription='d'\n",
        "exec={ argv=['python3', '-c'], script='t.py' }\n",
        "[evaluation]\ndata='eval.jsonl'\nevery_iterations=2\npatience=3\n",
        "[checkpoint]\ndirectory='ckpt'\nmode='steps_and_best_eval'\nevery_steps=10\n",
    );
    let (_tmp, file) = write_config(source);
    let config = load(&file).expect("an environment-graded agentic run may be evaluated");
    let evaluation = config.evaluation.expect("[evaluation] is kept");
    assert_eq!(evaluation.every_iterations, 2);
    assert_eq!(evaluation.patience, Some(3));
    let checkpoint = config.checkpoint.expect("[checkpoint] is kept");
    assert!(checkpoint.mode.includes_steps() && checkpoint.mode.includes_best_eval());
    // The toolsets' files and scripts are relative to the document, like every
    // other path in it, and the plan carries the same table the world does.
    let Algorithm::AgentGrpo(agent) = &config.algorithm else {
        panic!("an agent_grpo run");
    };
    let root = file.parent().unwrap();
    let tools = agent
        .tool_plan
        .session
        .as_ref()
        .expect("a sandbox declares tools");
    assert_eq!(tools.files, [root.join("tools.toml")]);
    assert_eq!(
        tools.tools[0].exec.as_ref().unwrap().script.as_deref(),
        Some(root.join("t.py").as_path())
    );
    let environment = agent.environment.as_ref().unwrap();
    assert_eq!(environment.tools(), Some(tools));
}

/// A trajectory budget the model cannot hold is a configuration to fix, not
/// a number to clamp: the loss denominator is derived from it.
#[test]
fn an_explicit_trajectory_budget_is_checked_against_the_model_context() {
    let source = concat!(
        "[run]\nalgorithm='agent_grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nctx=2048\nmicro_batch=64\n",
        "[agent]\nscenarios='s.jsonl'\nmax_trajectory_tokens=4096\n",
        "[agent.judge]\ntype='command'\ncommand=['judge']\n",
    );
    let (_tmp, file) = write_config(source);
    let config = load(&file).expect("the document itself is valid");
    let Algorithm::AgentGrpo(agent) = &config.algorithm else {
        panic!("expected an agentic algorithm");
    };
    assert_eq!(agent.trajectory_limit(8192).unwrap(), 4096);
    assert!(
        agent
            .trajectory_limit(2048)
            .unwrap_err()
            .to_string()
            .contains("exceeds the model context")
    );
}

/// Scenarios and *a source of reward* are the two things a rollout cannot
/// invent, and `[agent]`'s defaults would otherwise stand in for both. The
/// second is a pair: a judge, an environment that grades its own steps, or
/// both - never neither.
#[test]
fn an_agentic_run_without_scenarios_or_any_reward_is_refused() {
    for (section, expected) in [
        ("[agent]\nupdates=1\n", "agent.scenarios is required"),
        (
            "[agent]\nscenarios='s.jsonl'\n",
            "neither a judge nor an environment",
        ),
        // Declared and empty is a mistake, not a way of asking for no
        // judge: the way of asking is not to declare the table.
        (
            "[agent]\nscenarios='s.jsonl'\n[agent.judge]\ntype='command'\ncommand=[]\n",
            "declares an empty command",
        ),
    ] {
        let source = format!(
            "[run]\nalgorithm='agent_grpo'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n{section}"
        );
        let (_tmp, file) = write_config(&source);
        let error = load(&file).unwrap_err().to_string();
        assert!(error.contains(expected), "expected {expected}, got {error}");
    }
}

/// The point of the change: a verifiable task declares an environment and
/// no judge, and that is a complete document.
#[test]
fn an_environment_graded_agentic_run_needs_no_judge() {
    let source = concat!(
        "[run]\nalgorithm='agent_grpo'\n",
        "[model]\npath='model.gguf'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[training]\nctx=2048\nmicro_batch=64\n",
        "[agent]\nscenarios='s.jsonl'\ngroup_size=4\n",
        "[agent.environment]\ntype='http'\nbase_url='http://127.0.0.1:8099'\n",
    );
    let (_tmp, file) = write_config(source);
    let config = load(&file).expect("an environment grades this run on its own");
    let Algorithm::AgentGrpo(agent) = &config.algorithm else {
        panic!("expected an agentic algorithm");
    };
    assert!(agent.judge.is_none(), "no [agent.judge] was declared");
}

/// `-1` is llama.cpp's "the model decides"; a count caps the block; any other
/// negative is a typo the document has to own.
#[test]
fn agent_reasoning_budget_reads_minus_one_as_no_budget() {
    let document = |budget: Option<&str>| {
        format!(
            "[run]\nalgorithm='agent_grpo'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n\
             [lora]\n[agent]\nscenarios='s.jsonl'\n{}\
             [agent.judge]\ntype='command'\ncommand=['python','judge.py']\n",
            budget
                .map(|budget| format!("reasoning_budget={budget}\n"))
                .unwrap_or_default()
        )
    };
    let budget = |budget: Option<&str>| {
        let (_tmp, file) = write_config(&document(budget));
        let loaded = load(&file);
        loaded.map(|config| match config.algorithm {
            Algorithm::AgentGrpo(agent) => agent.reasoning_budget,
            _ => panic!("expected an agentic algorithm"),
        })
    };
    assert_eq!(budget(None).expect("default"), None);
    assert_eq!(budget(Some("-1")).expect("explicit default"), None);
    assert_eq!(budget(Some("0")).expect("zero"), Some(0));
    assert_eq!(budget(Some("512")).expect("a count"), Some(512));
    let error = budget(Some("-2")).expect_err("a negative other than -1");
    assert!(
        error.to_string().contains("agent.reasoning_budget"),
        "{error}"
    );
}

/// `[agent.judge]` refuses `local = { … }` at load, with the field named:
/// nothing on the agentic path could run it.
#[test]
fn agent_judge_local_is_refused_at_load() {
    let base = concat!(
        "[run]\nalgorithm='agent_grpo'\n",
        "[model]\npath='model.gguf'\ndevice='cpu'\n",
        "[output]\npath='out.gguf'\n[lora]\n",
        "[agent]\nscenarios='s.jsonl'\nupdates=1\nscenarios_per_update=1\ngroup_size=2\n",
    );
    let source = format!("{base}[agent.judge]\ntype='ruler'\nlocal={{weights='base'}}\n");
    let (_tmp, file) = write_config(&source);
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("[agent.judge] local"), "{error}");

    let source = format!(
        "{base}[agent.judge]\ntype='ruler'\nbase_url='http://x/v1'\nmodel='m'\nlocal={{}}\n"
    );
    let (_tmp, file) = write_config(&source);
    let error = load(&file).unwrap_err().to_string();
    assert!(error.contains("mutually exclusive"), "{error}");
}
