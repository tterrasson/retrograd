//! The RULER protocol, separated from its transport.
//!
//! Everything in this module is pure protocol: render a group into
//! [`JudgeRequest`]s, execute them through whatever [`JudgeTransport`] the
//! caller binds, parse the replies into [`Score`]s. The crate's `http` feature
//! only adds one transport (an OpenAI-compatible endpoint) plus the blocking adapter that
//! drives it for the async API; the protocol itself - rendering, budgeting,
//! compaction, chunking, pairwise aggregation, the verdict cache and the
//! `judge/*` metrics - compiles and runs without it, so an in-process judge
//! links neither `reqwest` nor `rustls`.
//!
//! Execution is organized in *waves*: compaction is one wave of summary
//! requests, the verdict is another (one request per chunk, one per pair), and
//! a transport runs a wave's requests concurrently, bounded by its own
//! configuration. A request that fails - transport error or unparsable answer -
//! is retried on its own, with a degraded response format, exactly as the HTTP
//! path always did.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use retrograd_agent_core::trajectory::TrajectoryGroup;
use retrograd_agent_core::{Error, Result};
use retrograd_metrics::MetricValue;

#[cfg(feature = "http")]
use crate::RewardBackend;
use crate::Score;
use crate::render::compact;
use crate::render::prompt::{self, DEFAULT_PAIRWISE_RUBRIC, DEFAULT_RUBRIC, RenderedGroup};
use crate::transport::{JudgeRequest, JudgeTransport, JudgeTransportError};

#[cfg(feature = "http")]
mod http;
#[cfg(feature = "http")]
pub use http::HttpJudgeTransport;

mod chunked;
mod listwise;
mod pairwise;
mod pointwise;

/// [`pointwise::verdict`], re-exported at the crate root.
pub use pointwise::verdict as pointwise_verdict;

#[cfg(test)]
mod tests;

pub use retrograd_spec::judge::{JudgeStrategy, RulerConfig};

/// Version of the render/parse protocol, mixed into every cache key: a cached
/// verdict written by an older prompt or parser must not be read as today's.
/// v2 adds the `pointwise_logprob` strategy and the `local` transport of the
/// configuration.
pub const RULER_PROTOCOL_VERSION: u32 = 2;

/// How much of the verdict cache a judge uses.
///
/// The default is the historical behaviour (memory plus the on-disk JSONL
/// file) for a judge whose weights do not move - an HTTP endpoint. A judge
/// whose weights *do* move (the in-process policy, a snapshot that is refreshed)
/// must not read a verdict produced under other weights, so it drops the disk
/// cache by default and keys what it keeps on a weights fingerprint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JudgeCacheMode {
    /// In-memory plus the on-disk JSONL cache file.
    #[default]
    Persistent,
    /// In-memory only: verdicts are reusable while the weights that produced
    /// them are loaded, and nothing is written to disk.
    Memory,
    /// No cache at all.
    Disabled,
}

/// The rubric a rendered group is judged against.
///
/// It reads a `RenderedGroup`, which is this crate's rendering and not part of
/// the schema - so it is added to the declaration here rather than moved with
/// it.
trait Rubrics {
    fn listwise_rubric<'a>(&'a self, rendered: &'a RenderedGroup) -> &'a str;
    fn pairwise_rubric(&self, rendered: &RenderedGroup) -> String;
}

impl Rubrics for RulerConfig {
    /// The rubric a request should carry. A scenario that declares its own wins
    /// over the run-wide one: task-specific criteria are worth far more than a
    /// generic wording, and a scenario is the only place that knows them.
    fn listwise_rubric<'a>(&'a self, rendered: &'a RenderedGroup) -> &'a str {
        rendered
            .rubric
            .as_deref()
            .or(self.rubric.as_deref())
            .unwrap_or(DEFAULT_RUBRIC)
    }

    /// Same rule, one composition apart: a scenario rubric is *criteria*, while
    /// a pairwise rubric also carries the answer format ("a", "b" or "tie").
    /// Substituting one for the other would ask for a per-trajectory score in a
    /// two-way comparison, so the scenario's criteria are appended instead.
    fn pairwise_rubric(&self, rendered: &RenderedGroup) -> String {
        let base = self
            .pairwise_rubric
            .as_deref()
            .unwrap_or(DEFAULT_PAIRWISE_RUBRIC);
        match &rendered.rubric {
            Some(scenario) => format!("{base}\n\nTask-specific criteria:\n{scenario}"),
            None => base.to_owned(),
        }
    }
}

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    retries: AtomicU64,
    latency_micros: AtomicU64,
    cache_hits: AtomicU64,
    groups: AtomicU64,
    prompt_chars_max: AtomicU64,
    elided_chars: AtomicU64,
    rendered_chars: AtomicU64,
    compacted_chars: AtomicU64,
    pairs_judged: AtomicU64,
    position_disagreements: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RulerStats {
    pub requests: u64,
    pub retries: u64,
    pub latency_ms_mean: f32,
    pub cache_hits: u64,
    pub groups: u64,
    /// Largest prompt actually sent, in characters. The number to watch when
    /// tuning `JudgeContext`: close to the model's window means chunking is
    /// about to kick in (or already has).
    pub prompt_chars_max: u64,
    /// Share of rendered characters that budgeting had to drop. A judge reading
    /// mostly elided trajectories is judging summaries, not behaviour.
    pub elided_fraction: f32,
    /// Share of rendered characters replaced by an LLM summary. Watch it exactly
    /// like `elided_fraction`: a judge reading mostly summaries is judging
    /// summaries.
    pub compacted_fraction: f32,
    /// Share of both-order comparisons where the judge contradicted itself once
    /// the trajectories were exchanged. The single number that says whether the
    /// chosen judge is reading the trajectories or their positions; near 0.5 it
    /// is answering at random.
    pub position_disagreement: f32,
    pub requests_per_group: f32,
}

/// One cached judge response. Verdicts and compaction summaries share the file:
/// they share a model, a determinism requirement and a lifetime, and two files
/// would be two things to keep in step.
#[derive(Serialize, Deserialize)]
struct CacheRow {
    key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scores: Option<Vec<Score>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

/// The protocol state a judge carries from one group to the next: the
/// configuration, the verdict caches and the counters. Shared with the HTTP
/// blocking jobs through an `Arc`, which is why the caches are behind mutexes
/// and the counters atomics.
struct RulerCore {
    config: RulerConfig,
    /// Mixed into every cache key in place of the model name when the judge is
    /// not an endpoint: the transport identity, the weights fingerprint, the
    /// sampling parameters, the protocol version. Behind a mutex because an
    /// in-process judge re-keys its cache when its snapshot is refreshed.
    cache_identity: Mutex<String>,
    cache_mode: JudgeCacheMode,
    cache: Mutex<HashMap<String, Vec<Score>>>,
    text_cache: Mutex<HashMap<String, String>>,
    stats: Stats,
}

/// A RULER judge: the protocol, plus an optional bound transport.
///
/// Built with [`RulerJudge::new`], the judge is transport-agnostic and scores
/// groups through [`RulerJudge::score_group_via`], the transport being passed
/// at execution time - an in-process transport borrows the model mutably, so
/// it cannot live inside the judge. Built with `RulerJudge::with_http` (the
/// `http` feature), the OpenAI-compatible transport is bound and driven by a
/// blocking job, which is what keeps the async
/// [`crate::RewardBackend`] API free of any nested runtime.
pub struct RulerJudge {
    core: Arc<RulerCore>,
    #[cfg(feature = "http")]
    http: Option<http::HttpHandle>,
}

impl RulerJudge {
    /// Builds the protocol only: no transport is bound, and the transport
    /// fields of the configuration (`base_url`, `api_key_env`) are not checked,
    /// since there is no endpoint to check them for. Groups are scored with
    /// [`RulerJudge::score_group_via`].
    ///
    /// The transport is passed at execution time rather than captured here.
    pub fn new(config: RulerConfig) -> Result<Self> {
        Self::build(config, JudgeCacheMode::Persistent, None)
    }

    /// Same, with an explicit cache policy and cache-key identity. An
    /// in-process judge whose weights move uses this to keep its cache keyed on
    /// the weights fingerprint (or to disable it).
    pub fn with_cache(config: RulerConfig, mode: JudgeCacheMode, identity: String) -> Result<Self> {
        Self::build(config, mode, Some(identity))
    }

    fn build(
        config: RulerConfig,
        cache_mode: JudgeCacheMode,
        identity: Option<String>,
    ) -> Result<Self> {
        config.validate_protocol()?;
        let (cache, text_cache) = if cache_mode == JudgeCacheMode::Persistent {
            load_cache(config.cache_path.as_ref())?
        } else {
            Caches::default()
        };
        let identity = serde_json::json!([
            identity.unwrap_or_else(|| format!("{}|{}", config.base_url, config.model)),
            config.temperature,
            RULER_PROTOCOL_VERSION,
        ])
        .to_string();
        Ok(Self {
            core: Arc::new(RulerCore {
                config,
                cache_identity: Mutex::new(identity),
                cache_mode,
                cache: Mutex::new(cache),
                text_cache: Mutex::new(text_cache),
                stats: Stats::default(),
            }),
            #[cfg(feature = "http")]
            http: None,
        })
    }

    /// Binds the OpenAI-compatible HTTP transport, reading the API key from
    /// the configured environment variable. Blocking jobs drive its requests;
    /// the judge answers the async [`crate::RewardBackend`] API directly.
    #[cfg(feature = "http")]
    pub fn with_http(config: RulerConfig) -> Result<Self> {
        let api_key = std::env::var(&config.api_key_env).map_err(|_| {
            Error::invalid(format!(
                "RULER API key environment variable '{}' is not set",
                config.api_key_env
            ))
        })?;
        Self::with_http_api_key(config, api_key)
    }

    /// Builds a judge with an explicit key, bound to the HTTP transport.
    /// Intended for embedders and tests that already manage secrets outside
    /// serialized configuration.
    #[cfg(feature = "http")]
    pub fn with_api_key(config: RulerConfig, api_key: String) -> Result<Self> {
        Self::with_http_api_key(config, api_key)
    }

    #[cfg(feature = "http")]
    fn with_http_api_key(config: RulerConfig, api_key: String) -> Result<Self> {
        config.validate()?;
        let core = Self::build(config.clone(), JudgeCacheMode::Persistent, None)?.core;
        let http = Some(http::HttpHandle::new(Arc::clone(&core), &config, api_key)?);
        Ok(Self { core, http })
    }

    /// Scores one group through `transport`: render, execute the waves, parse.
    ///
    /// This is the whole execution phase, and the transport is its only
    /// parameter: nothing here knows or cares whether the requests went over
    /// HTTP or through an in-process model.
    pub fn score_group_via(
        &self,
        transport: &mut dyn JudgeTransport,
        group: &TrajectoryGroup,
    ) -> Result<Vec<Score>> {
        self.core.score_group_via(transport, group)
    }

    /// Scores one group over the bound HTTP transport, from an async context.
    ///
    /// The work runs on Tokio's blocking pool, so the calling executor is
    /// never blocked and no runtime is nested inside it.
    #[cfg(feature = "http")]
    pub async fn score_group(&self, group: &TrajectoryGroup) -> Result<Vec<Score>> {
        match &self.http {
            Some(handle) => handle.score_group(group).await,
            None => Err(Error::invalid(
                "this judge has no transport bound: score it with score_group_via and an \
                 explicit transport",
            )),
        }
    }

    pub fn stats(&self) -> RulerStats {
        self.core.stats()
    }

    /// Re-keys the verdict cache. An in-process judge whose weights moved
    /// (a refreshed snapshot) calls this so no verdict written under the old
    /// weights is ever read back.
    pub fn set_cache_identity(&self, identity: String) {
        let identity = serde_json::json!([
            identity,
            self.core.config.temperature,
            RULER_PROTOCOL_VERSION,
        ])
        .to_string();
        let mut current = self
            .core
            .cache_identity
            .lock()
            .expect("judge cache identity lock");
        if *current != identity {
            *current = identity;
            self.core
                .cache
                .lock()
                .expect("judge score cache lock")
                .clear();
            self.core
                .text_cache
                .lock()
                .expect("judge text cache lock")
                .clear();
        }
    }

    pub fn metric_values(&self) -> Vec<MetricValue> {
        self.core.metric_values()
    }
}

#[cfg(feature = "http")]
#[async_trait::async_trait]
impl RewardBackend for RulerJudge {
    async fn score_group(&self, group: &TrajectoryGroup) -> Result<Vec<Score>> {
        RulerJudge::score_group(self, group).await
    }

    fn metric_values(&self) -> Vec<MetricValue> {
        self.core.metric_values()
    }
}

impl RulerCore {
    fn cache_identity(&self) -> String {
        self.cache_identity
            .lock()
            .expect("judge cache identity lock")
            .clone()
    }

    fn score_group_via(
        &self,
        transport: &mut dyn JudgeTransport,
        group: &TrajectoryGroup,
    ) -> Result<Vec<Score>> {
        let mut rendered = prompt::render_group(group, &self.config.context)?;
        self.stats.groups.fetch_add(1, Ordering::Relaxed);
        self.stats
            .rendered_chars
            .fetch_add(rendered.stats.rendered_chars as u64, Ordering::Relaxed);
        self.stats
            .elided_chars
            .fetch_add(rendered.stats.elided_chars as u64, Ordering::Relaxed);
        self.compact_group_via(transport, &mut rendered)?;
        match self.config.strategy {
            JudgeStrategy::Listwise => self.score_listwise_via(transport, &rendered),
            JudgeStrategy::Auto => {
                let total =
                    prompt::request_overhead(self.config.listwise_rubric(&rendered), &rendered)
                        + rendered
                            .trajectories
                            .iter()
                            .map(|trajectory| trajectory.chars)
                            .sum::<usize>();
                if total <= self.config.context.max_request_chars {
                    self.score_listwise_via(transport, &rendered)
                } else {
                    self.score_chunked_via(transport, &rendered, true)
                }
            }
            JudgeStrategy::Chunked { anchor } => {
                self.score_chunked_via(transport, &rendered, anchor)
            }
            JudgeStrategy::Pairwise {
                max_pairs,
                both_orders,
                aggregation,
            } => self.score_pairwise_via(transport, &rendered, max_pairs, both_orders, aggregation),
            JudgeStrategy::PointwiseLogprob => self.score_pointwise_via(transport, &rendered),
        }
    }

    fn stats(&self) -> RulerStats {
        let requests = self.stats.requests.load(Ordering::Relaxed);
        let latency = self.stats.latency_micros.load(Ordering::Relaxed);
        let groups = self.stats.groups.load(Ordering::Relaxed);
        let rendered = self.stats.rendered_chars.load(Ordering::Relaxed);
        let elided = self.stats.elided_chars.load(Ordering::Relaxed);
        let compacted = self.stats.compacted_chars.load(Ordering::Relaxed);
        let pairs = self.stats.pairs_judged.load(Ordering::Relaxed);
        RulerStats {
            requests,
            retries: self.stats.retries.load(Ordering::Relaxed),
            latency_ms_mean: if requests == 0 {
                0.0
            } else {
                latency as f32 / requests as f32 / 1000.0
            },
            cache_hits: self.stats.cache_hits.load(Ordering::Relaxed),
            groups,
            prompt_chars_max: self.stats.prompt_chars_max.load(Ordering::Relaxed),
            elided_fraction: if rendered + elided == 0 {
                0.0
            } else {
                elided as f32 / (rendered + elided) as f32
            },
            compacted_fraction: if rendered == 0 {
                0.0
            } else {
                compacted as f32 / rendered as f32
            },
            position_disagreement: if pairs == 0 {
                0.0
            } else {
                self.stats.position_disagreements.load(Ordering::Relaxed) as f32 / pairs as f32
            },
            requests_per_group: if groups == 0 {
                0.0
            } else {
                requests as f32 / groups as f32
            },
        }
    }

    fn metric_values(&self) -> Vec<MetricValue> {
        let stats = self.stats();
        [
            ("judge/latency_ms_mean", stats.latency_ms_mean),
            ("judge/retry_count", stats.retries as f32),
            ("judge/requests_per_group", stats.requests_per_group),
            ("judge/prompt_chars_max", stats.prompt_chars_max as f32),
            ("judge/elided_fraction", stats.elided_fraction),
            ("judge/compacted_fraction", stats.compacted_fraction),
            ("judge/position_disagreement", stats.position_disagreement),
            (
                "judge/cache_hit_fraction",
                if stats.requests + stats.cache_hits == 0 {
                    0.0
                } else {
                    stats.cache_hits as f32 / (stats.requests + stats.cache_hits) as f32
                },
            ),
        ]
        .into_iter()
        .map(|(name, value)| MetricValue {
            name: name.into(),
            value,
        })
        .collect()
    }

    /// Sends `requests` as one wave and parses each reply with
    /// `parse(request_index, request, content)`, retrying the requests that
    /// fail - transport error or unparsable answer - on their own, with a
    /// degraded response format, exactly as the HTTP path always did.
    ///
    /// Returns one result per request, in request order.
    fn complete_wave<T>(
        &self,
        transport: &mut dyn JudgeTransport,
        requests: Vec<JudgeRequest>,
        parse: impl Fn(usize, &JudgeRequest, &str) -> Result<T>,
    ) -> Vec<Result<T>> {
        self.run_wave(
            transport,
            requests,
            |request, attempt| self.wire_request(request, attempt),
            |request| request.prompt.as_str(),
            |transport, wave| {
                transport
                    .complete(wave)
                    .into_iter()
                    .map(|reply| reply.map(|reply| reply.content))
                    .collect()
            },
            |index, request, content| parse(index, request, &content),
        )
    }

    /// The wave machinery shared by every execution shape: `wire` builds the
    /// attempt's wire form of a request (the degraded response format on
    /// retries), `prompt_of` reads the prompt for the size stats, `send` runs
    /// one wave through the transport, and `parse` turns a reply into the
    /// wave's value type. Requests that fail - transport error or unparsable
    /// reply - are retried on their own up to `max_retries`, exactly as the
    /// HTTP path always did.
    ///
    /// Returns one result per request, in request order.
    fn run_wave<T, W: Clone, R>(
        &self,
        transport: &mut dyn JudgeTransport,
        requests: Vec<W>,
        wire: impl Fn(&W, u32) -> W,
        prompt_of: impl Fn(&W) -> &str,
        send: impl Fn(&mut dyn JudgeTransport, &[W]) -> Vec<std::result::Result<R, JudgeTransportError>>,
        parse: impl Fn(usize, &W, R) -> Result<T>,
    ) -> Vec<Result<T>> {
        let started = Instant::now();
        let count = requests.len();
        let mut attempts = vec![0_u32; count];
        let mut results: Vec<Option<Result<T>>> = (0..count).map(|_| None).collect();
        let mut pending: Vec<usize> = (0..count).collect();
        while !pending.is_empty() {
            let wave: Vec<W> = pending
                .iter()
                .map(|&index| wire(&requests[index], attempts[index]))
                .collect();
            for request in &wave {
                let chars = prompt_of(request).chars().count() as u64;
                self.stats
                    .prompt_chars_max
                    .fetch_max(chars, Ordering::Relaxed);
            }
            let replies = send(transport, &wave);
            if replies.len() != wave.len() {
                for &index in &pending {
                    results[index] = Some(Err(JudgeTransportError::Arity {
                        requested: wave.len(),
                        returned: replies.len(),
                    }
                    .into()));
                }
                break;
            }
            let mut retry = Vec::new();
            for (slot, reply) in replies.into_iter().enumerate() {
                let index = pending[slot];
                let outcome = match reply {
                    Ok(reply) => parse(index, &requests[index], reply),
                    Err(error) => Err(Error::from(error)),
                };
                match outcome {
                    Ok(value) => results[index] = Some(Ok(value)),
                    Err(error) => {
                        if attempts[index] >= self.config.max_retries {
                            results[index] = Some(Err(error));
                        } else {
                            attempts[index] += 1;
                            self.stats.retries.fetch_add(1, Ordering::Relaxed);
                            retry.push(index);
                        }
                    }
                }
            }
            // All failures in this wave back off together; sleeping once
            // per failed request would multiply the delay by the wave size.
            if let Some(attempt) = retry.iter().map(|&index| attempts[index]).max() {
                let backoff = 100_u64
                    .saturating_mul(1_u64 << attempt.min(8))
                    .saturating_add((u64::from(attempt) * 37) % 53);
                std::thread::sleep(Duration::from_millis(backoff));
            }
            pending = retry;
        }
        self.stats
            .requests
            .fetch_add(count as u64, Ordering::Relaxed);
        self.stats.latency_micros.fetch_add(
            started.elapsed().as_micros().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        results
            .into_iter()
            .map(|result| result.expect("every request ends with a result"))
            .collect()
    }

    /// The request as the transport sees it: the protocol states the schema in
    /// the prompt text - not only in `response_format`, because an endpoint
    /// that renders that field into prompt text has nothing to say about a bare
    /// `json_object` and prints "any object" - and asks for structured output
    /// first, degrading to the widest format on retries.
    ///
    /// The cache keys on `request.prompt` *before* this suffix, so rewording it
    /// does not invalidate a single cached verdict.
    fn wire_request(&self, request: &JudgeRequest, attempt: u32) -> JudgeRequest {
        let mut wire = request.clone();
        let shape = format!(
            "\n\nAnswer with a single JSON object matching this schema exactly, and nothing \
             else - no prose, no markdown fence:\n{}",
            request.schema
        );
        wire.prompt = format!("{}{shape}", request.prompt);
        // Structured decoding first, then the widest format the OpenAI
        // protocol has: an endpoint that rejects `json_schema` outright gets
        // a second chance at answering. That degradation is about the
        // transport only - `shape` above carries the schema either way.
        wire.response_format = Some(if attempt == 0 {
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name,
                    "strict": true,
                    "schema": request.schema
                }
            })
        } else {
            serde_json::json!({"type": "json_object"})
        });
        wire
    }

    /// Summarises the middle of every member, or of none of them, in one wave
    /// through the same transport as the verdicts - a local judge must not hide
    /// an HTTP call in its compaction.
    ///
    /// The decision is taken once from the group's longest member, and the same
    /// budget is applied to all: a member compacted harder than its siblings
    /// would be handicapped for a reason that has nothing to do with what it
    /// did, and that handicap would land directly in the GRPO advantage. A
    /// member whose middle is empty simply costs no request.
    fn compact_group_via(
        &self,
        transport: &mut dyn JudgeTransport,
        rendered: &mut prompt::RenderedGroup,
    ) -> Result<()> {
        let Some(config) = &self.config.compaction else {
            return Ok(());
        };
        let sizes = rendered
            .trajectories
            .iter()
            .map(|trajectory| trajectory.chars)
            .collect::<Vec<_>>();
        if !compact::plan_group(config, &sizes) {
            return Ok(());
        }
        // One entry per member: (trajectory index, range, cache key, cached summary).
        let mut members: Vec<(usize, std::ops::Range<usize>, String, Option<String>)> = Vec::new();
        for (index, trajectory) in rendered.trajectories.iter().enumerate() {
            let range = config.middle(trajectory.messages.len());
            if range.is_empty() {
                continue;
            }
            let prompt = compact::compaction_prompt(config, &trajectory.messages[range.clone()])?;
            let key = cache_key(&self.cache_identity(), &prompt);
            let cached = self.cached_text(&key);
            members.push((index, range, key, cached));
        }
        // The wave carries only the members without a cached summary; a failed
        // summary is not a failed group: that member keeps its full transcript,
        // which is more context than its siblings rather than less, and the
        // request budget is the only thing that suffers.
        let unsent: Vec<usize> = members
            .iter()
            .enumerate()
            .filter(|(_, (_, _, _, cached))| cached.is_none())
            .map(|(position, _)| position)
            .collect();
        let requests: Vec<JudgeRequest> = unsent
            .iter()
            .map(|&position| {
                let (index, range, _, _) = &members[position];
                let prompt = compact::compaction_prompt(
                    config,
                    &rendered.trajectories[*index].messages[range.clone()],
                )
                .expect("the prompt was built once above for the same range");
                // A summary is never a verdict: temperature 0, whatever the
                // judge samples its verdicts at.
                JudgeRequest::structured(
                    prompt,
                    compact::compaction_schema(),
                    "ruler_summary",
                    Some(0.0),
                )
            })
            .collect();
        if !requests.is_empty() {
            let results = self.complete_wave(transport, requests, |_, _, content| {
                compact::parse_compaction(content)
            });
            for (&position, result) in unsent.iter().zip(results) {
                let (_, _, key, cached) = &mut members[position];
                match result {
                    Ok(summary) => {
                        // The budget is advisory for the model and enforced here,
                        // so one verbose summary cannot undo the budgeting the
                        // whole pipeline exists for.
                        let (summary, _) = crate::render::elide(
                            &summary,
                            config.target_chars,
                            self.config.context.head_ratio,
                        );
                        self.store_text(key.clone(), &summary)?;
                        *cached = Some(summary);
                    }
                    Err(error) => {
                        tracing::warn!("compacting a judge transcript failed: {error}");
                    }
                }
            }
        }
        for (index, range, _, summary) in members {
            let Some(summary) = summary else { continue };
            let trajectory = &mut rendered.trajectories[index];
            let before = trajectory
                .messages
                .iter()
                .map(|message| message.content.chars().count())
                .sum::<usize>();
            compact::splice(&mut trajectory.messages, range, &summary);
            let after = trajectory
                .messages
                .iter()
                .map(|message| message.content.chars().count())
                .sum::<usize>();
            self.stats
                .compacted_chars
                .fetch_add(before.saturating_sub(after) as u64, Ordering::Relaxed);
            trajectory.chars = after
                + trajectory
                    .env_summary
                    .as_ref()
                    .map_or(0, |summary| summary.chars().count());
        }
        Ok(())
    }

    fn cached(&self, key: &str) -> Option<Vec<Score>> {
        if self.cache_mode == JudgeCacheMode::Disabled {
            return None;
        }
        let hit = self
            .cache
            .lock()
            .expect("judge score cache lock")
            .get(key)
            .cloned();
        if hit.is_some() {
            self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    fn store(&self, key: String, scores: &[Score]) -> Result<()> {
        if self.cache_mode == JudgeCacheMode::Disabled {
            return Ok(());
        }
        if self.cache_mode == JudgeCacheMode::Persistent {
            append_cache(
                self.config.cache_path.as_ref(),
                CacheRow {
                    key: key.clone(),
                    scores: Some(scores.to_vec()),
                    text: None,
                },
            )?;
        }
        self.cache
            .lock()
            .expect("judge score cache lock")
            .insert(key, scores.to_vec());
        Ok(())
    }

    fn cached_text(&self, key: &str) -> Option<String> {
        if self.cache_mode == JudgeCacheMode::Disabled {
            return None;
        }
        let hit = self
            .text_cache
            .lock()
            .expect("judge text cache lock")
            .get(key)
            .cloned();
        if hit.is_some() {
            self.stats.cache_hits.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    fn store_text(&self, key: String, text: &str) -> Result<()> {
        if self.cache_mode == JudgeCacheMode::Disabled {
            return Ok(());
        }
        if self.cache_mode == JudgeCacheMode::Persistent {
            append_cache(
                self.config.cache_path.as_ref(),
                CacheRow {
                    key: key.clone(),
                    scores: None,
                    text: Some(text.to_owned()),
                },
            )?;
        }
        self.text_cache
            .lock()
            .expect("judge text cache lock")
            .insert(key, text.to_owned());
        Ok(())
    }
}

/// The cache key of one request: the judge identity (model, and for an
/// in-process judge the weights fingerprint and sampling parameters) plus the
/// prompt, hashed together.
pub(crate) fn cache_key(identity: &str, prompt: &str) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in identity.bytes().chain([0]).chain(prompt.bytes()) {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

type Caches = (HashMap<String, Vec<Score>>, HashMap<String, String>);

/// A failure of the on-disk verdict cache, naming the operation that hit it.
#[derive(Debug, thiserror::Error)]
pub(crate) enum JudgeCacheError {
    #[error("{op}: {source}")]
    Io {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("{op}: {source}")]
    Json {
        op: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("judge cache row '{key}' carries neither scores nor a summary")]
    EmptyRow { key: String },
}

/// The cache belongs to the reward backend, so a cache that cannot be read or
/// written is a reward failure.
impl From<JudgeCacheError> for Error {
    fn from(error: JudgeCacheError) -> Self {
        Error::Reward(error.to_string())
    }
}

fn load_cache(path: Option<&PathBuf>) -> Result<Caches> {
    let mut caches: Caches = (HashMap::new(), HashMap::new());
    let Some(path) = path else {
        return Ok(caches);
    };
    if !path.exists() {
        return Ok(caches);
    }
    let file = File::open(path).map_err(|source| JudgeCacheError::Io {
        op: "open judge cache",
        source,
    })?;
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|source| JudgeCacheError::Io {
            op: "read judge cache",
            source,
        })?;
        let row: CacheRow =
            serde_json::from_str(&line).map_err(|source| JudgeCacheError::Json {
                op: "parse judge cache",
                source,
            })?;
        match (row.scores, row.text) {
            (Some(scores), _) => {
                caches.0.insert(row.key, scores);
            }
            (None, Some(text)) => {
                caches.1.insert(row.key, text);
            }
            (None, None) => {
                return Err(JudgeCacheError::EmptyRow { key: row.key }.into());
            }
        }
    }
    Ok(caches)
}

fn append_cache(path: Option<&PathBuf>, row: CacheRow) -> Result<()> {
    static CACHE_FILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let Some(path) = path else {
        return Ok(());
    };
    let _guard = CACHE_FILE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("judge cache append lock");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| Error::Reward(format!("open judge cache for append: {error}")))?;
    let mut encoded = serde_json::to_vec(&row)
        .map_err(|error| Error::Reward(format!("encode judge cache: {error}")))?;
    encoded.push(b'\n');
    file.write_all(&encoded)
        .map_err(|error| Error::Reward(format!("write judge cache row: {error}")))
}
