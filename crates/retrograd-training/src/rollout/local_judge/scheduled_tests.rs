//! The judge's generation path through the step-wise scheduler: same
//! backend, same admission as the rollouts, one request per sequence, on
//! the backend's own thread - exercised on a fake pool, no model.

use std::path::Path;
use std::time::Duration;

use retrograd_engine::{EngineMemory, StepOutput, StepRow};
use retrograd_infer::{
    AdmissionMode, DecodeBackend, FakeBackend, InferError, SchedulerOptions, fake_sampling_v2,
};

use super::*;

fn pieces(vocab: usize) -> Vec<String> {
    (0..vocab)
        .map(|index| {
            char::from_u32('a' as u32 + (index as u32 % 26))
                .expect("a letter")
                .to_string()
        })
        .collect()
}

/// A `FakeBackend` that is also a [`JudgeModel`]: the text surface is
/// canned, and the batched generator refuses loudly - the scheduled model
/// must drive the scheduler, never that fallback.
struct FakeJudgeBackend {
    fake: FakeBackend,
    prompts: Vec<String>,
    batched_called: bool,
}

impl FakeJudgeBackend {
    fn new() -> Self {
        Self::with_ctx(32, 128)
    }

    fn with_ctx(n_ctx_seq: u32, cells_total: u64) -> Self {
        Self {
            fake: FakeBackend::new(4, n_ctx_seq, cells_total, 100, 99, pieces(100)),
            prompts: Vec::new(),
            batched_called: false,
        }
    }
}

impl DecodeBackend for FakeJudgeBackend {
    fn step(
        &mut self,
        rows: &[StepRow<'_>],
        out: &mut StepOutput,
    ) -> std::result::Result<(), InferError> {
        self.fake.step(rows, out)
    }
    fn seq_rm(&mut self, slot: i32, p0: i32, p1: i32) -> std::result::Result<(), InferError> {
        self.fake.seq_rm(slot, p0, p1)
    }
    fn seq_cp(
        &mut self,
        src: i32,
        dst: i32,
        p0: i32,
        p1: i32,
    ) -> std::result::Result<(), InferError> {
        self.fake.seq_cp(src, dst, p0, p1)
    }
    fn seq_pos(&self, slot: i32) -> std::result::Result<(i32, i32), InferError> {
        self.fake.seq_pos(slot)
    }
    fn seq_save_len(&self, slot: i32, flags: u32) -> std::result::Result<usize, InferError> {
        self.fake.seq_save_len(slot, flags)
    }
    fn seq_save_into(
        &mut self,
        slot: i32,
        flags: u32,
        buffer: &mut [u8],
    ) -> std::result::Result<usize, InferError> {
        self.fake.seq_save_into(slot, flags, buffer)
    }
    fn seq_load(
        &mut self,
        slot: i32,
        flags: u32,
        data: &[u8],
    ) -> std::result::Result<usize, InferError> {
        self.fake.seq_load(slot, flags, data)
    }
    fn kv_unified(&self) -> std::result::Result<bool, InferError> {
        self.fake.kv_unified()
    }
    fn weights_version(&self) -> std::result::Result<u64, InferError> {
        self.fake.weights_version()
    }
    fn model_fingerprint(&self) -> std::result::Result<u64, InferError> {
        self.fake.model_fingerprint()
    }
    fn is_hybrid(&self) -> std::result::Result<bool, InferError> {
        self.fake.is_hybrid()
    }
    fn memory(&self) -> std::result::Result<EngineMemory, InferError> {
        self.fake.memory()
    }
    fn request_free(&mut self, request: i32) -> std::result::Result<(), InferError> {
        self.fake.request_free(request)
    }
    fn is_eog_token(&self, token: i32) -> std::result::Result<bool, InferError> {
        self.fake.is_eog_token(token)
    }
    fn detokenize_bytes(
        &self,
        tokens: &[i32],
        unparse_special: bool,
    ) -> std::result::Result<Vec<u8>, InferError> {
        self.fake.detokenize_bytes(tokens, unparse_special)
    }
    fn context_size(&self) -> std::result::Result<u32, InferError> {
        self.fake.context_size()
    }
    fn vocab_size(&self) -> std::result::Result<u32, InferError> {
        self.fake.vocab_size()
    }
    fn load_adapter(&mut self, name: &str, path: &Path) -> std::result::Result<(), InferError> {
        self.fake.load_adapter(name, path)
    }
    fn activate_adapter(&mut self, name: Option<&str>) -> std::result::Result<(), InferError> {
        self.fake.activate_adapter(name)
    }
    fn active_adapter(&self) -> std::result::Result<Option<String>, InferError> {
        self.fake.active_adapter()
    }
}

impl JudgeModel for FakeJudgeBackend {
    fn render_chat_text(&mut self, prompt: &str) -> Result<String> {
        self.prompts.push(prompt.to_owned());
        Ok(format!("<chat>{prompt} "))
    }
    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        Ok(vec![0_i32; text.split_whitespace().count().max(1)])
    }
    fn generate(&mut self, _: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
        self.batched_called = true;
        Err(Error::runtime(
            "the batched generator must not be called behind the scheduler",
        ))
    }
    fn score_next_logprobs(&mut self, _: &[i32], targets: &[i32]) -> Result<Vec<f32>> {
        Ok(vec![0.0; targets.len()])
    }
    fn detokenize(&self, _tokens: &[i32]) -> Result<String> {
        // The listwise verdict format the protocol parses.
        Ok(r#"{"scores":[{"trajectory_id":0,"explanation":"e","score":0.8},{"trajectory_id":1,"explanation":"e","score":0.2}]}"#.to_owned())
    }
    fn context_size(&self) -> Result<usize> {
        Ok(DecodeBackend::context_size(&self.fake)? as usize)
    }
}

fn options() -> SchedulerOptions {
    SchedulerOptions {
        mode: AdmissionMode::Lockstep,
        n_batch: 16,
        queue_capacity: 8,
        event_capacity: 8,
        slow_client_timeout: Duration::ZERO,
        ..SchedulerOptions::default()
    }
}

#[test]
fn judge_generation_runs_through_the_scheduler_in_request_order() {
    let mut model = ScheduledJudgeModel::new(FakeJudgeBackend::new(), options()).unwrap();
    // The text surface delegates to the backend's model.
    let rendered = model.render_chat_text("judge this").unwrap();
    assert_eq!(rendered, "<chat>judge this ");
    let prompt = model.tokenize_text(&rendered).unwrap();
    assert!(!prompt.is_empty());
    assert_eq!(
        model.context_size().unwrap(),
        DecodeBackend::context_size(&model.scheduler().backend().fake).unwrap() as usize
    );
    let params = [fake_sampling_v2(1, 4), fake_sampling_v2(2, 6)];
    let sequences: Vec<(&[i32], SamplingParamsV2)> = params
        .iter()
        .map(|params| (prompt.as_slice(), params.clone()))
        .collect();
    let rows = model.generate(&sequences).unwrap();
    // One completion per sequence, in request order, sized by each
    // request's own budget.
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].len(), 4);
    assert_eq!(rows[1].len(), 6);
    // The requests went through the scheduler (steps recorded, both
    // request ids seen), and the batched generator was never called.
    let backend = model.scheduler().backend();
    assert!(!backend.batched_called);
    assert!(!backend.fake.steps.is_empty());
    assert_eq!(backend.fake.request_order.len(), 2);
}

#[test]
fn an_unreservable_judge_prompt_fails_the_call_instead_of_hanging() {
    let mut model = ScheduledJudgeModel::new(FakeJudgeBackend::new(), options()).unwrap();
    // n_ctx_seq is 32: a 40-token prompt can never be reserved.
    let good = vec![1_i32; 4];
    let bad = vec![1_i32; 40];
    let params = fake_sampling_v2(9, 3);
    let sequences: Vec<(&[i32], SamplingParamsV2)> =
        vec![(good.as_slice(), params.clone()), (bad.as_slice(), params)];
    let error = model.generate(&sequences).unwrap_err();
    assert!(
        error.to_string().contains("judge request failed"),
        "{error}"
    );
}

#[test]
fn the_transport_drives_the_scheduled_model_end_to_end() {
    // The full path a local judge takes: render through the template,
    // plan the wave, generate through the scheduler, detokenize.
    let judge = RulerJudge::new(RulerConfig {
        strategy: JudgeStrategy::Listwise,
        max_retries: 0,
        ..RulerConfig {
            base_url: String::new(),
            model: "local".into(),
            ..Default::default()
        }
    })
    .unwrap();
    // A wide pool: the rendered RULER prompt is ~50 tokens.
    let mut model =
        ScheduledJudgeModel::new(FakeJudgeBackend::with_ctx(256, 1024), options()).unwrap();
    let scores = judge
        .score_group_via(
            &mut LocalJudgeTransport::new(&mut model, sampling(), 8, 4),
            &group(),
        )
        .unwrap();
    assert_eq!(scores.len(), 2);
    assert!(scores.iter().all(|score| score.valid));
    let backend = model.scheduler().backend();
    assert!(!backend.batched_called);
    assert!(!backend.fake.steps.is_empty());
    // The judge prompt was rendered through the template exactly once.
    assert_eq!(backend.prompts.len(), 1);
    assert!(backend.prompts[0].contains("question"));
}

use super::tests::{group, sampling};
use retrograd_judge::JudgeStrategy;
