//! Unit tests for the RULER protocol, split by judging mode: `listwise` the
//! default render/transport/parse path through any transport (with its
//! retries), `pairwise` and `pointwise` the other strategies, `chunked` the
//! compaction wave, `cache` the verdict cache, and `config` the configuration
//! serde round-trip. The helpers here are the ones several of those files
//! share.

mod cache;
mod chunked;
mod config;
mod listwise;
mod pairwise;
mod pointwise;

use super::*;
use crate::transport::JudgeReply;
use retrograd_agent_core::trajectory::{Message, Role, Trajectory};

type TransportResult = std::result::Result<JudgeReply, JudgeTransportError>;

/// A transport that answers from a queue of canned replies, recording the
/// prompts it was sent.
struct FakeTransport {
    replies: std::collections::VecDeque<TransportResult>,
    prompts: Vec<String>,
}

impl FakeTransport {
    fn new(replies: Vec<TransportResult>) -> Self {
        Self {
            replies: replies.into(),
            prompts: Vec::new(),
        }
    }
}

impl JudgeTransport for FakeTransport {
    fn complete(&mut self, requests: &[JudgeRequest]) -> Vec<TransportResult> {
        for request in requests {
            self.prompts.push(request.prompt.clone());
        }
        requests
            .iter()
            .map(|_| {
                self.replies
                    .pop_front()
                    .expect("the fake transport was given a reply per request")
            })
            .collect()
    }
}

fn trajectory(answer: &str) -> Trajectory {
    Trajectory {
        scenario_id: "s".into(),
        messages: vec![
            Message::text(Role::System, "common"),
            Message::text(Role::User, "question"),
            Message::text(Role::Assistant, answer),
        ],
        tokens: vec![1, 2],
        old_logprobs: vec![-1.0],
        train_mask: vec![false, true],
        steps: vec![],
        reward: None,
        truncated: false,
        metadata: Default::default(),
        provenance: None,
    }
}

fn group(answers: &[&str]) -> TrajectoryGroup {
    TrajectoryGroup {
        group_id: 1,
        scenario_id: "s".into(),
        trajectories: answers.iter().map(|answer| trajectory(answer)).collect(),
    }
}

/// A `{"scores":[...]}` listwise judge response, built from
/// `(trajectory_id, explanation, score)` triples.
fn scores_json(entries: &[(usize, &str, f64)]) -> String {
    let scores: Vec<_> = entries
        .iter()
        .map(|&(trajectory_id, explanation, score)| {
            serde_json::json!({
                "trajectory_id": trajectory_id,
                "explanation": explanation,
                "score": score,
            })
        })
        .collect();
    serde_json::json!({ "scores": scores }).to_string()
}

fn reply(content: &str) -> TransportResult {
    Ok(JudgeReply {
        content: content.to_owned(),
    })
}

/// The configuration a transport-agnostic judge is built with: the
/// transport fields are placeholders, they are validated only when a
/// transport is bound.
fn local_config() -> RulerConfig {
    RulerConfig {
        base_url: String::new(),
        model: "local".into(),
        api_key_env: String::new(),
        strategy: JudgeStrategy::Listwise,
        max_retries: 0,
        ..Default::default()
    }
}
