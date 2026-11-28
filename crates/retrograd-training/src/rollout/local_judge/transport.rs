//! The in-process transport: the pure wave planner ([`plan_wave`]), the
//! output grammar a wire request asks for, and [`LocalJudgeTransport`],
//! which renders, samples and detokenizes a wave of judge requests against
//! any [`JudgeModel`] - generating for the verdict strategies, scoring
//! labels teacher-forced for `pointwise_logprob`.

use retrograd_core::{SamplingParams, SamplingParamsV2};
use retrograd_judge::{
    JudgeReply, JudgeRequest, JudgeTransport, JudgeTransportError, ScoreRequest,
};

use super::model::JudgeModel;

/// The batching decision for one wave of judge requests, as a pure function.
///
/// A request is feasible when its rendered prompt plus the generation budget
/// fits the model's context window; infeasible ones come back as per-request
/// errors and are never sent. The feasible ones are packed `batch_len` at a
/// time - `batch_len` is the run's `generation_concurrency`, the number of
/// sequences the runtime decodes together - so no wave ever asks for an
/// unbounded number of sequences in one call.
#[derive(Clone, Debug, PartialEq)]
pub struct WavePlan {
    /// Batches of request indices, in request order within each batch.
    pub batches: Vec<Vec<usize>>,
    /// Requests that cannot be served, with the reason.
    pub errors: Vec<(usize, String)>,
}

pub fn plan_wave(
    prompts: &[std::result::Result<Vec<i32>, String>],
    batch_len: usize,
    context: usize,
    max_new_tokens: u32,
) -> WavePlan {
    let batch_len = batch_len.max(1);
    let budget = max_new_tokens as usize;
    let mut plan = WavePlan {
        batches: Vec::new(),
        errors: Vec::new(),
    };
    let mut current: Vec<usize> = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        let tokens = match prompt {
            Ok(tokens) => tokens,
            Err(message) => {
                plan.errors
                    .push((index, format!("render the judge prompt: {message}")));
                continue;
            }
        };
        if tokens.is_empty() {
            plan.errors.push((
                index,
                "the chat template rendered an empty prompt".to_owned(),
            ));
            continue;
        }
        if tokens
            .len()
            .checked_add(budget)
            .is_none_or(|total| total > context)
        {
            plan.errors.push((
                index,
                format!(
                    "judge prompt of {} tokens plus the {} token budget exceeds the {} token \
                     context window",
                    tokens.len(),
                    budget,
                    context
                ),
            ));
            continue;
        }
        if current.len() >= batch_len {
            plan.batches.push(std::mem::take(&mut current));
        }
        current.push(index);
    }
    if !current.is_empty() {
        plan.batches.push(current);
    }
    plan
}

/// The output grammar a wire request asks for, as GBNF text: a strict
/// `json_schema` attempt constrains to the request's schema, the degraded
/// `json_object` retry to any JSON object. A request with no structured
/// format is generated unconstrained (the schema is still stated in the
/// prompt text, as the protocol always does).
fn grammar_of(request: &JudgeRequest) -> Option<std::result::Result<std::sync::Arc<str>, String>> {
    let format = request.response_format.as_ref()?;
    match format.get("type").and_then(|value| value.as_str()) {
        Some("json_schema") => Some(
            retrograd_engine::grammar_from_json_schema(&request.schema.to_string())
                .map(|gbnf| std::sync::Arc::from(gbnf.as_str()))
                .map_err(|error| error.to_string()),
        ),
        Some("json_object") => Some(
            retrograd_engine::json_object_grammar()
                .map(|gbnf| std::sync::Arc::from(gbnf.as_str()))
                .map_err(|error| error.to_string()),
        ),
        _ => None,
    }
}

/// The in-process [`JudgeTransport`]: renders each request through the model's
/// template, plans the wave, samples every batch with the extended sampler
/// (structured answers are grammar-constrained), and detokenizes each reply.
///
/// Borrows the model mutably for the duration of the call - which is exactly
/// why the protocol takes the transport as a parameter instead of storing it.
pub struct LocalJudgeTransport<'a, M: JudgeModel + ?Sized> {
    model: &'a mut M,
    sampling: SamplingParamsV2,
    max_new_tokens: u32,
    batch_len: usize,
}

impl<'a, M: JudgeModel + ?Sized> LocalJudgeTransport<'a, M> {
    pub fn new(
        model: &'a mut M,
        sampling: SamplingParams,
        max_new_tokens: u32,
        batch_len: usize,
    ) -> Self {
        Self {
            model,
            sampling: SamplingParamsV2::from(sampling),
            max_new_tokens,
            batch_len,
        }
    }
}

impl<M: JudgeModel + ?Sized> JudgeTransport for LocalJudgeTransport<'_, M> {
    fn complete(
        &mut self,
        requests: &[JudgeRequest],
    ) -> Vec<std::result::Result<JudgeReply, JudgeTransportError>> {
        if requests.is_empty() {
            return Vec::new();
        }
        let prompts: Vec<std::result::Result<Vec<i32>, String>> = requests
            .iter()
            .map(|request| {
                self.model
                    .render_chat(&request.prompt)
                    .map_err(|error| error.to_string())
            })
            .collect();
        let context = match self.model.context_size() {
            Ok(context) => context,
            Err(error) => {
                return requests
                    .iter()
                    .map(|_| {
                        Err(JudgeTransportError::Failed(format!(
                            "read the judge context window: {error}"
                        )))
                    })
                    .collect();
            }
        };
        let plan = plan_wave(&prompts, self.batch_len, context, self.max_new_tokens);
        let mut replies: Vec<Option<std::result::Result<JudgeReply, JudgeTransportError>>> =
            (0..requests.len()).map(|_| None).collect();
        for (index, message) in plan.errors {
            replies[index] = Some(Err(JudgeTransportError::Failed(message)));
        }
        for batch in &plan.batches {
            let mut sequences = Vec::with_capacity(batch.len());
            let mut slots = Vec::with_capacity(batch.len());
            for &index in batch {
                // Feasible prompts are `Ok` by construction of the plan.
                let tokens = prompts[index]
                    .as_ref()
                    .expect("plan_wave only batches feasible prompts");
                // Each request draws its own seed, derived from the wave's, so
                // a replay of the same wave reproduces the same draws. The
                // seed is a wrapping bit pattern, so retaining its low 32 bits
                // is intentional even for a larger request index.
                let mut params = self.sampling.clone();
                params.temperature = requests[index]
                    .temperature
                    .unwrap_or(self.sampling.temperature);
                // The wire protocol uses zero for greedy decoding. The native
                // sampler requires positive temperature; top_k=1 implements
                // greedy selection after grammar masking without division by zero.
                if params.temperature == 0.0 {
                    params.temperature = 1.0;
                    params.top_k = 1;
                }
                params.max_new_tokens = self.max_new_tokens;
                params.seed = self.sampling.seed.wrapping_add(index as u32);
                // A structured answer is constrained by its grammar, not only
                // by the schema stated in the prompt: that is what keeps the
                // syntax failures the failure policy would otherwise count.
                match grammar_of(&requests[index]) {
                    Some(Ok(gbnf)) => params.grammar_gbnf = Some(gbnf),
                    Some(Err(message)) => {
                        replies[index] = Some(Err(JudgeTransportError::Failed(format!(
                            "build the output grammar: {message}"
                        ))));
                        continue;
                    }
                    None => {}
                }
                sequences.push((tokens.as_slice(), params));
                slots.push(index);
            }
            if sequences.is_empty() {
                continue;
            }
            match self.model.generate(&sequences) {
                Ok(rows) if rows.len() != slots.len() => {
                    for &index in &slots {
                        replies[index] = Some(Err(JudgeTransportError::Arity {
                            requested: slots.len(),
                            returned: rows.len(),
                        }));
                    }
                }
                Ok(rows) => {
                    for (row, &index) in rows.iter().zip(&slots) {
                        replies[index] = Some(match self.model.detokenize(row) {
                            Ok(content) => Ok(JudgeReply { content }),
                            Err(error) => Err(JudgeTransportError::Failed(format!(
                                "detokenize the judge reply: {error}"
                            ))),
                        });
                    }
                }
                Err(error) => {
                    for &index in &slots {
                        replies[index] = Some(Err(JudgeTransportError::Failed(error.to_string())));
                    }
                }
            }
        }
        replies
            .into_iter()
            .map(|reply| reply.expect("every request got a slot in the wave"))
            .collect()
    }

    /// Scores each request's target labels: the prompt is rendered through the
    /// template, each label is tokenized *in the context of that render* -
    /// spacing and case included - and refused when it is not a single token
    /// there, then the logprobs come from one branched teacher-forced call.
    fn score(
        &mut self,
        requests: &[ScoreRequest],
    ) -> Vec<std::result::Result<Vec<f32>, JudgeTransportError>> {
        let context = match self.model.context_size() {
            Ok(context) => context,
            Err(error) => {
                return requests
                    .iter()
                    .map(|_| {
                        Err(JudgeTransportError::Failed(format!(
                            "read the judge context window: {error}"
                        )))
                    })
                    .collect();
            }
        };
        requests
            .iter()
            .map(|request| {
                let rendered = self
                    .model
                    .render_chat_text(&request.prompt)
                    .map_err(|error| {
                        JudgeTransportError::Failed(format!("render the judge prompt: {error}"))
                    })?;
                let base = self.model.tokenize_text(&rendered).map_err(|error| {
                    JudgeTransportError::Failed(format!("tokenize the judge prompt: {error}"))
                })?;
                if base.is_empty() {
                    return Err(JudgeTransportError::Failed(
                        "the chat template rendered an empty prompt".to_owned(),
                    ));
                }
                if base.len() >= context {
                    return Err(JudgeTransportError::Failed(format!(
                        "judge prompt of {} tokens fills the {} token context window, no room \
                         for the label",
                        base.len(),
                        context
                    )));
                }
                let mut targets = Vec::with_capacity(request.targets.len());
                for label in &request.targets {
                    let full = self
                        .model
                        .tokenize_text(&format!("{rendered}{label}"))
                        .map_err(|error| {
                            JudgeTransportError::Failed(format!(
                                "tokenize the label '{label}': {error}"
                            ))
                        })?;
                    match full.strip_prefix(base.as_slice()) {
                        Some([token]) => targets.push(*token),
                        other => {
                            return Err(JudgeTransportError::Failed(format!(
                                "the label '{label}' is not a single token in this template's \
                                 context ({} tokens added): pointwise_logprob refuses \
                                 multi-token labels rather than truncate to the first",
                                other.map_or(0, <[i32]>::len)
                            )));
                        }
                    }
                }
                self.model
                    .score_next_logprobs(&base, &targets)
                    .map_err(|error| JudgeTransportError::Failed(error.to_string()))
            })
            .collect()
    }
}
