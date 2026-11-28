//! The serving session over a real engine, on the CPU fixture: a chat
//! completion served through `retrograd-openai`'s session (which drives the
//! `retrograd-infer` scheduler over the inference engine) must match the
//! engine's own generation bit for bit, and switching LoRA checkpoints must
//! select the adapter without reloading the base model. Skipped when no
//! local model exists (override with `RETRO_CPU_FIXTURE`).

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::serialize_models;
use retrograd::{Device, Engine, EngineConfig, EngineKvDtype, LoraConfig, TargetSet, Trainer};
use retrograd_infer::AdmissionMode;
use retrograd_openai::backend::adapter_name;
use retrograd_openai::{
    EngineLoader, ParserCache, Session, SessionOptions, Unshared, WeightsSpec, prepare,
    render_prompt,
};

/// The engine geometry of `infer_runtime`: 4 slots over a 256-cell pool,
/// generation batch 64, F16 KV with flash attention, CPU.
fn engine_config() -> EngineConfig {
    EngineConfig {
        n_ctx: 256,
        n_seq_max: 4,
        n_batch: 64,
        n_ubatch: 64,
        kv_dtype: EngineKvDtype::F16,
        flash_attn: true,
        kv_unified: true,
        device: Device::Cpu,
        threads: 0,
        verbose: false,
    }
}

fn spec(fixture: &Path, adapter: Option<PathBuf>) -> WeightsSpec {
    WeightsSpec {
        model: fixture.to_path_buf(),
        adapter,
        n_ctx: 256,
        device: Device::Cpu,
        n_seq_max: Some(4),
        chat_template_variables: None,
        decision: Default::default(),
        experts: Default::default(),
        expert_history: None,
    }
}

fn chat_prompt() -> retrograd_openai::GenerationRequest {
    prepare(
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "max_tokens": 8,
            "seed": 7,
        }))
        .expect("a valid request"),
    )
    .expect("the request prepares")
    .request
}

fn completion_text(engine: &Engine, tokens: &[i32], unparse_special: bool) -> String {
    let mut end = tokens.len();
    while end > 0
        && engine
            .is_eog_token(tokens[end - 1])
            .expect("token is in the vocabulary")
    {
        end -= 1;
    }
    engine
        .detokenize(&tokens[..end], unparse_special)
        .expect("generated tokens detokenize")
}

fn session() -> Session {
    Session::new(
        Arc::new(EngineLoader),
        Arc::new(Unshared),
        SessionOptions {
            idle: None,
            admission: AdmissionMode::Continuous,
            ..SessionOptions::default()
        },
    )
    .expect("the serving thread starts")
}

#[tokio::test]
async fn a_served_completion_matches_the_engines_own_generation_bit_for_bit() {
    let _guard = serialize_models();
    let Some(fixture) = common::model_path_if_available() else {
        eprintln!("no CPU fixture; skipping");
        return;
    };
    let base = spec(&fixture, None);
    let prompt = chat_prompt();

    // What the engine itself would answer for the same rendered prompt.
    let mut engine = Engine::new(&fixture, &engine_config()).expect("engine loads");
    let mut parsers = ParserCache::default();
    let rendered = render_prompt(&engine, &prompt, &mut parsers).expect("prompt renders");
    let params = retrograd_core::SamplingParams {
        temperature: prompt.sampling.temperature,
        top_p: prompt.sampling.top_p,
        max_new_tokens: prompt.sampling.max_new_tokens,
        seed: prompt.sampling.seed,
    };
    let expected = engine
        .generate(&rendered.tokens, &params)
        .expect("engine generates");
    let expected_text = completion_text(&engine, &expected.tokens, rendered.unparse_special);

    let session = session();
    let sampled = session
        .complete(base.clone(), prompt.clone())
        .await
        .expect("the session serves the request")
        .pop()
        .expect("one choice");
    assert_eq!(sampled.text, expected_text);
    assert_eq!(sampled.completion_tokens, expected.tokens.len());
    assert_eq!(sampled.prompt_tokens, rendered.tokens.len());
    assert_eq!(
        sampled.stopped_at_eog,
        expected
            .tokens
            .last()
            .is_some_and(|t| engine.is_eog_token(*t).unwrap())
    );

    // The stats endpoint's view: one model loaded, no adapter, one served
    // request done.
    let stats = session.stats().await.expect("a model is loaded");
    assert_eq!(stats.spec.model, fixture);
    assert_eq!(stats.adapter, None);
    assert!(stats.adapters.is_empty());
}

#[tokio::test]
async fn switching_checkpoints_selects_the_adapter_without_reloading_the_base() {
    let _guard = serialize_models();
    let Some(fixture) = common::model_path_if_available() else {
        eprintln!("no CPU fixture; skipping");
        return;
    };
    // Two LoRA checkpoints of the fixture, written by a trainer.
    let mut trainer = Trainer::new(&fixture, Default::default()).expect("trainer loads");
    let mut lora = LoraConfig::qv(2, 4.0);
    lora.seed = 7;
    lora.targets = TargetSet::Patterns(
        common::block_targets(&trainer, &["attn_q"]).expect("the fixture has attention blocks"),
    );
    trainer.create_lora(&lora).expect("create lora");
    let scratch = common::scratch("serve-runtime-lora");
    let adapter_a = scratch.path().join("a.gguf");
    let adapter_b = scratch.path().join("b.gguf");
    trainer.save_lora(&adapter_a).expect("save adapter a");
    // A second, different adapter: a different seed draws different factors.
    lora.seed = 8;
    trainer.create_lora(&lora).expect("recreate lora");
    trainer.save_lora(&adapter_b).expect("save adapter b");

    let session = session();
    let prompt = chat_prompt();

    // Under adapter A, the served answer matches an engine with A attached.
    let mut engine_a = Engine::new(&fixture, &engine_config()).expect("engine loads");
    engine_a.load_lora(&adapter_a).expect("load A");
    let mut parsers = ParserCache::default();
    let rendered = render_prompt(&engine_a, &prompt, &mut parsers).expect("prompt renders");
    let params = retrograd_core::SamplingParams {
        temperature: prompt.sampling.temperature,
        top_p: prompt.sampling.top_p,
        max_new_tokens: prompt.sampling.max_new_tokens,
        seed: prompt.sampling.seed,
    };
    let expected_a = engine_a
        .generate(&rendered.tokens, &params)
        .expect("generate with A");
    let expected_text_a = completion_text(&engine_a, &expected_a.tokens, rendered.unparse_special);

    let sampled_a = session
        .complete(spec(&fixture, Some(adapter_a.clone())), prompt.clone())
        .await
        .expect("served under A")
        .pop()
        .expect("one choice");
    assert_eq!(sampled_a.text, expected_text_a);

    // Switch to B. The session selects the adapter for each request.
    // Its answer must match an engine with B attached.
    let mut engine_b = Engine::new(&fixture, &engine_config()).expect("engine loads");
    engine_b.load_lora(&adapter_b).expect("load B");
    let expected_b = engine_b
        .generate(&rendered.tokens, &params)
        .expect("generate with B");
    let expected_text_b = completion_text(&engine_b, &expected_b.tokens, rendered.unparse_special);
    let sampled_b = session
        .complete(spec(&fixture, Some(adapter_b.clone())), prompt.clone())
        .await
        .expect("served under B")
        .pop()
        .expect("one choice");
    assert_eq!(
        sampled_b.text, expected_text_b,
        "B was used for this request"
    );
    let stats = session.stats().await.expect("loaded");
    assert_eq!(stats.adapters.len(), 2, "both checkpoints registered");
    let name_a = adapter_name(&adapter_a);
    let name_b = adapter_name(&adapter_b);
    assert!(stats.adapters.contains(&name_a));
    assert!(stats.adapters.contains(&name_b));
    // Row adapters leave the context's active adapter unset.
    let expected_active = (!stats.row_adapters.contains(&name_b)).then_some(name_b.as_str());
    assert_eq!(stats.adapter.as_deref(), expected_active);
    // And back to the base model.
    let sampled_base = session
        .complete(spec(&fixture, None), prompt.clone())
        .await
        .expect("served under the base")
        .pop()
        .expect("one choice");
    let mut engine_base = Engine::new(&fixture, &engine_config()).expect("engine loads");
    let expected_base = engine_base
        .generate(&rendered.tokens, &params)
        .expect("generate base");
    let expected_text_base = completion_text(
        &engine_base,
        &expected_base.tokens,
        rendered.unparse_special,
    );
    assert_eq!(sampled_base.text, expected_text_base);
}

#[tokio::test]
async fn a_structured_response_obeys_its_schema_on_the_real_engine() {
    let _guard = serialize_models();
    let Some(fixture) = common::model_path_if_available() else {
        return;
    };
    let prepared = retrograd_openai::responses::prepare(
        serde_json::from_value(serde_json::json!({
            "model":"m", "input":"Give me a point", "store":false, "max_output_tokens":32,
            "text":{"format":{"type":"json_schema","name":"point","schema":{"const":{"x":1}}}},
            "include":["message.output_text.logprobs"], "top_logprobs":3
        }))
        .unwrap(),
    )
    .unwrap();
    let session = session();
    let sampled = session
        .complete(spec(&fixture, None), prepared.request)
        .await
        .unwrap()
        .pop()
        .unwrap();
    let completion = retrograd_openai::finish(sampled, &[]);
    let text = completion.content.unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&text).unwrap(),
        serde_json::json!({"x":1})
    );
    let logprobs = serde_json::to_value(completion.logprobs.unwrap()).unwrap();
    for entry in logprobs["content"].as_array().unwrap() {
        assert!(entry["logprob"].as_f64().is_some());
        for top in entry["top_logprobs"].as_array().unwrap() {
            assert!(
                top["logprob"].as_f64().is_some(),
                "zero-mass probabilities use a numeric sentinel"
            );
        }
    }
}

#[tokio::test]
async fn serving_flushes_moe_routing_history_and_merges_only_new_counts_after_restart() {
    let _guard = serialize_models();
    let Some(model) = common::tiny_moe_model_path_if_available() else {
        return;
    };
    let state = tempfile::tempdir().unwrap();
    let mut weights = spec(&model, None);
    weights.expert_history = Some(retrograd_infer::experts::ExpertHistoryOptions {
        dir: state.path().to_path_buf(),
        sample_every: std::num::NonZeroU32::MIN,
        repin_every: None,
    });
    let mut request = chat_prompt();
    request.messages.clear();
    request.raw_prompt = Some("The quick brown fox".into());

    let mut previous = 0;
    for _ in 0..2 {
        let server = session();
        let response = server
            .complete(weights.clone(), request.clone())
            .await
            .unwrap();
        server.shutdown().await;

        let history = std::fs::read_dir(state.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("routing-")
                    && path.extension().is_some_and(|ext| ext == "json")
            })
            .expect("routing history is persisted at shutdown");
        let history: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(history).unwrap()).unwrap();
        // The first layer routes the prefill and every emitted token fed back
        // into the context, excluding the final token of the response.
        let response = &response[0];
        let routed =
            u64::try_from(response.prompt_tokens + response.completion_tokens - 1).unwrap();
        let first = history["counts"][0][0].as_u64().unwrap();
        assert_eq!(first, previous + routed);
        assert_eq!(history["counts"][0][1].as_u64(), Some(first));
        previous = first;
    }
}

/// The pin driver runs between steps (seeded from the history, repinned at
/// every row here) and changes nothing a client sees.
#[cfg(retro_metal)]
#[tokio::test]
async fn serving_with_expert_pins_answers_as_without_them() {
    if !common::gpu_device_present() {
        eprintln!("skipping: no GPU device registered at runtime");
        return;
    }
    let _guard = serialize_models();
    let Some(model) = common::tiny_moe_model_path_if_available() else {
        return;
    };
    let state = tempfile::tempdir().unwrap();
    let mut weights = spec(&model, None);
    weights.device = Device::Gpu;
    // Every slot of the fixture's cache group: three banks, sixteen slots
    // plus the padding slot, 64x64 f32 experts.
    weights.experts = retrograd_core::ExpertPlacement {
        mode: retrograd_core::ExpertPlacementMode::Host,
        host_layers: 0,
        device_cache_bytes: 3 * 17 * 64 * 64 * 4,
    };
    let history = |repin_every| {
        Some(retrograd_infer::experts::ExpertHistoryOptions {
            dir: state.path().to_path_buf(),
            sample_every: std::num::NonZeroU32::MIN,
            repin_every,
        })
    };
    let mut request = chat_prompt();
    request.messages.clear();
    request.raw_prompt = Some("The quick brown fox".into());

    let mut answers = Vec::new();
    // Without pins first, so the pinned runs start from a written history.
    for repin_every in [
        None,
        std::num::NonZeroU32::new(1),
        std::num::NonZeroU32::new(1),
    ] {
        weights.expert_history = history(repin_every);
        let server = session();
        let sampled = server
            .complete(weights.clone(), request.clone())
            .await
            .unwrap()
            .pop()
            .unwrap();
        server.shutdown().await;
        answers.push(retrograd_openai::finish(sampled, &[]).content);
    }
    assert_eq!(answers[0], answers[1]);
    assert_eq!(answers[0], answers[2]);
}
