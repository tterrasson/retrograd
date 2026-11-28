//! The model surface the local transport drives: the [`JudgeModel`] trait,
//! its implementations on the trainer and on the scheduler's backend, and
//! [`ScheduledJudgeModel`], whose generations go through the step-wise
//! scheduler instead of one batched generator call per wave.

use retrograd_core::{Error, Result, SamplingParamsV2};
use retrograd_engine::Trainer;
use retrograd_infer::{
    DecodeBackend, Request, Scheduler, SchedulerOptions, TrainerBackend, run_requests_with,
};

/// The model surface the local transport drives. `Trainer` implements it; a
/// fake implements it in tests, which is how the transport is exercised
/// without a GGUF.
pub trait JudgeModel {
    /// Renders one judge prompt through the model's chat template (a single
    /// user turn, assistant turn opened), as text, exactly as a serving
    /// request would be. Scoring needs the text too: a label is tokenized in
    /// the context of the rendered prompt, not in isolation.
    fn render_chat_text(&mut self, prompt: &str) -> Result<String>;
    /// Tokenizes raw text with the model's tokenizer.
    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>>;
    /// Renders one judge prompt through the model's chat template and
    /// tokenizes the result.
    fn render_chat(&mut self, prompt: &str) -> Result<Vec<i32>> {
        let rendered = self.render_chat_text(prompt)?;
        self.tokenize_text(&rendered)
    }
    /// Samples one completion per `(prompt, params)`, batched into a single
    /// call. Returns only the tokens; the judge trains on nothing. The
    /// extended parameters carry the output grammar of a structured answer.
    fn generate(&mut self, sequences: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>>;
    /// Teacher-forced log-probabilities of each of `targets` as the next
    /// token after `prompt`: `log p(targets[i] | prompt)`. The two label
    /// suffixes of one scoring request share the prompt, so the runtime
    /// branches them off one decoded prefix.
    fn score_next_logprobs(&mut self, prompt: &[i32], targets: &[i32]) -> Result<Vec<f32>>;
    fn detokenize(&self, tokens: &[i32]) -> Result<String>;
    fn context_size(&self) -> Result<usize>;
}

impl JudgeModel for Trainer {
    fn render_chat_text(&mut self, prompt: &str) -> Result<String> {
        let messages = serde_json::json!([{"role": "user", "content": prompt}]).to_string();
        self.format_chat_messages(&messages, None, true)
    }

    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        Trainer::tokenize_text(self, text)
    }

    fn generate(&mut self, sequences: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
        // Forced reasoning tokens are kept in the reply rather than refused:
        // the judge does not train on its own output, so a forced token is
        // just part of the answer it reads.
        Ok(self
            .generate_sampled_continuous_v2(sequences)?
            .into_iter()
            .map(|row| row.tokens)
            .collect())
    }

    fn score_next_logprobs(&mut self, prompt: &[i32], targets: &[i32]) -> Result<Vec<f32>> {
        if targets.is_empty() {
            return Err(Error::invalid("scoring needs at least one target token"));
        }
        // Each target is scored as the single completion token of
        // `prompt + [target]`: all rows share the prompt, so one batched call
        // decodes the prefix once and branches per candidate.
        let sequences: Vec<(Vec<i32>, usize)> = targets
            .iter()
            .map(|target| {
                let mut tokens = prompt.to_vec();
                tokens.push(*target);
                (tokens, prompt.len())
            })
            .collect();
        let refs: Vec<(&[i32], usize)> = sequences
            .iter()
            .map(|(tokens, n_prompt)| (tokens.as_slice(), *n_prompt))
            .collect();
        let rows = self.score_token_suffix_batch(&refs)?;
        Ok(rows.into_iter().map(|mut row| row.remove(0)).collect())
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.detokenize(tokens, false)
    }

    fn context_size(&self) -> Result<usize> {
        Trainer::context_size(self)
    }
}

/// A `&mut Trainer` as a [`JudgeModel`]: the text and scoring surface of the
/// model the scheduler drives, reached through the scheduler's backend.
impl JudgeModel for TrainerBackend<'_> {
    fn render_chat_text(&mut self, prompt: &str) -> Result<String> {
        JudgeModel::render_chat_text(self.0, prompt)
    }

    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        JudgeModel::tokenize_text(self.0, text)
    }

    fn generate(&mut self, sequences: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
        JudgeModel::generate(self.0, sequences)
    }

    fn score_next_logprobs(&mut self, prompt: &[i32], targets: &[i32]) -> Result<Vec<f32>> {
        JudgeModel::score_next_logprobs(self.0, prompt, targets)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        JudgeModel::detokenize(self.0, tokens)
    }

    fn context_size(&self) -> Result<usize> {
        JudgeModel::context_size(self.0)
    }
}

/// A [`JudgeModel`] whose generations go through the step-wise scheduler
/// ([`retrograd_infer::Scheduler`]) on the same decode backend the rollouts
/// use, instead of one batched FFI generator call per wave: the judge's
/// requests are admitted, packed and prefix-cached exactly like rollout
/// requests, under the same slot and token budgets, on the backend's own
/// thread.
///
/// Everything but `generate` is delegated to the backend's model surface
/// (render, tokenize, detokenize, scoring). `generate` submits one
/// single-completion request per sequence and returns the sampled tokens in
/// request order; a request the pool cannot admit comes back as that
/// request's error, never as a hang. Forced reasoning tokens are kept - the
/// judge reads its own forced markers - unlike the rollout driver, which
/// refuses them.
pub struct ScheduledJudgeModel<B: DecodeBackend> {
    scheduler: Scheduler<B>,
}

impl<B: DecodeBackend> ScheduledJudgeModel<B> {
    /// Builds the scheduler over `backend` and initializes it, which clears
    /// every pool slot once - matching the batched generators, which clear
    /// the generation context on entry.
    pub fn new(backend: B, options: SchedulerOptions) -> Result<Self> {
        let mut scheduler = Scheduler::new(backend, options);
        scheduler.initialize()?;
        Ok(Self { scheduler })
    }

    pub fn scheduler(&self) -> &Scheduler<B> {
        &self.scheduler
    }
}

impl<B> JudgeModel for ScheduledJudgeModel<B>
where
    B: DecodeBackend + JudgeModel,
{
    fn render_chat_text(&mut self, prompt: &str) -> Result<String> {
        self.scheduler.backend_mut().render_chat_text(prompt)
    }

    fn tokenize_text(&self, text: &str) -> Result<Vec<i32>> {
        self.scheduler.backend().tokenize_text(text)
    }

    fn generate(&mut self, sequences: &[(&[i32], SamplingParamsV2)]) -> Result<Vec<Vec<i32>>> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let requests: Vec<Request> = sequences
            .iter()
            .map(|(prompt, params)| Request::single((*prompt).to_vec(), params.clone()))
            .collect();
        let outcomes = run_requests_with(&mut self.scheduler, requests, |_| {})?;
        outcomes
            .into_iter()
            .map(|outcome| {
                if let Some(error) = &outcome.error {
                    return Err(Error::runtime(format!("the judge request failed: {error}")));
                }
                match outcome.completions.as_slice() {
                    // Forced tokens stay in: the judge reads them as part of
                    // its answer, it trains on none of them.
                    [single] => Ok(single.tokens.clone()),
                    _ => Err(Error::runtime(
                        "a single-completion judge request returned no completion",
                    )),
                }
            })
            .collect()
    }

    fn score_next_logprobs(&mut self, prompt: &[i32], targets: &[i32]) -> Result<Vec<f32>> {
        self.scheduler
            .backend_mut()
            .score_next_logprobs(prompt, targets)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.scheduler.backend().detokenize(tokens)
    }

    fn context_size(&self) -> Result<usize> {
        // The generation pool's per-sequence limit - what the scheduler can
        // actually reserve - not the training context's row width.
        Ok(DecodeBackend::context_size(self.scheduler.backend())? as usize)
    }
}
