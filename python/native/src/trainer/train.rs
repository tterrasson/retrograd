//! The training calls: dataset preparation, the SFT, weighted and GRPO-batch
//! steps, and the `fit_*` loops (PPO, GRPO, distillation, preference,
//! agentic GRPO).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use retrograd::config::{
    AdvantageBaseline, CriticConfig, DEFAULT_MAX_STALLED_UPDATES, DistillConfig, DistillMode,
    GrpoConfig, PpoConfig, PreferenceConfig, PreferenceLoss, PromptOrder, ReferenceSource,
};
use retrograd::dataset;
use retrograd::training::{self, Progress};
use retrograd::{GrpoBatchParams, SamplingParams, TrainSequence, WeightedBatch};
use retrograd_agent::tools::{McpServerConfig, McpToolProvider, ToolProvider};
use retrograd_agent::{
    AgentGrpoConfig, AgenticRun, EnvironmentConfig, Environments, JudgeBackend, JudgeConfig,
    JudgeFailurePolicy, RolloutLimits, Scenario, SharedToolsFactory, TruncationPolicy,
};

use super::PyTrainer;
use crate::dataset::PyPreparedDataset;
use crate::error::{agent_python_error, python_error};
use crate::parse::{
    parse_feature_dtype, parse_format, parse_importance_sampling_level, parse_reward_protocol,
};
use crate::tuples::{MetricsTuple, metrics_tuple, progress_tuple};

#[pymethods]
impl PyTrainer {
    fn prepare_dataset(
        &self,
        path: String,
        format: &str,
        context_size: usize,
    ) -> PyResult<PyPreparedDataset> {
        let inner = dataset::prepare(self.trainer()?, path, parse_format(format)?, context_size)
            .map_err(python_error)?;
        Ok(PyPreparedDataset { inner })
    }

    #[pyo3(signature = (train, eval=None, callback=None))]
    fn fit_sft(
        &mut self,
        train: &PyPreparedDataset,
        eval: Option<&PyPreparedDataset>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        let mut callback_error = None;
        let result = self.trainer_mut()?.train_sft_with_progress(
            &train.inner,
            eval.map(|value| &value.inner),
            |metrics| {
                if callback_error.is_some() {
                    return;
                }
                if let Some(callback) = callback.as_ref() {
                    Python::attach(|py| {
                        if let Err(error) = callback.call1(py, (metrics_tuple(metrics),)) {
                            callback_error = Some(error);
                        }
                    });
                }
            },
        );
        if let Some(error) = callback_error {
            return Err(error);
        }
        result.map(metrics_tuple).map_err(python_error)
    }

    fn train_tokens(&mut self, tokens: Vec<i32>) -> PyResult<MetricsTuple> {
        self.trainer_mut()?
            .train_tokens(&tokens)
            .map(metrics_tuple)
            .map_err(python_error)
    }

    fn train_weighted(
        &mut self,
        tokens: Vec<i32>,
        labels: Vec<i32>,
        weights: Vec<f32>,
        n_rows: usize,
        n_ctx: usize,
        scheduler_total_steps: u64,
    ) -> PyResult<MetricsTuple> {
        self.trainer_mut()?
            .train_weighted(
                &WeightedBatch {
                    tokens,
                    labels,
                    weights,
                    n_rows,
                    n_ctx,
                    // One target per position: the Python weighted step is the
                    // policy-gradient objective, not offline top-k KD. That one
                    // has no binding of its own - it reads a corpus and a
                    // sidecar, so it arrives through a `[distill]
                    // mode = "topk_offline"` document.
                    n_topk: 1,
                },
                scheduler_total_steps,
            )
            .map(metrics_tuple)
            .map_err(python_error)
    }

    #[pyo3(signature = (
        token_ids,
        old_logprobs,
        train_masks,
        rewards,
        group_ids,
        *,
        intermediate_returns=None,
        epochs=4,
        clip_range_low=0.2,
        clip_range_high=0.28,
        kl_coefficient=0.0,
        importance_sampling_level="token",
        loss_denominator,
        seed=42,
        scheduler_total_rollouts=None,
        callback=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn train_grpo_batch(
        &mut self,
        token_ids: Vec<Vec<i32>>,
        old_logprobs: Vec<Vec<f32>>,
        train_masks: Vec<Vec<bool>>,
        rewards: Vec<f32>,
        group_ids: Vec<u64>,
        intermediate_returns: Option<Vec<Vec<f32>>>,
        epochs: u32,
        clip_range_low: f32,
        clip_range_high: f32,
        kl_coefficient: f32,
        importance_sampling_level: &str,
        loss_denominator: usize,
        seed: u64,
        scheduler_total_rollouts: Option<u64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        // Rollout training uses the full context for one optimizer step; SFT and
        // generation-only trainers do not have this restriction.
        self.training
            .validate_rollout_geometry()
            .map_err(python_error)?;
        let rows = token_ids.len();
        let intermediate_returns = intermediate_returns.unwrap_or_else(|| vec![Vec::new(); rows]);
        if rows == 0
            || old_logprobs.len() != rows
            || train_masks.len() != rows
            || rewards.len() != rows
            || group_ids.len() != rows
            || intermediate_returns.len() != rows
        {
            return Err(PyValueError::new_err(
                "token_ids, old_logprobs, train_masks, rewards, and group_ids must have the same non-zero length",
            ));
        }
        let sequences = token_ids
            .into_iter()
            .zip(old_logprobs)
            .zip(train_masks)
            .zip(rewards)
            .zip(group_ids)
            .zip(intermediate_returns)
            .map(
                |(
                    ((((tokens, old_logprobs), train_mask), reward), group_id),
                    intermediate_returns,
                )| TrainSequence {
                    tokens,
                    old_logprobs,
                    train_mask,
                    reward,
                    group_id,
                    intermediate_returns,
                },
            )
            .collect::<Vec<_>>();
        let params = GrpoBatchParams {
            epochs,
            clip_range_low,
            clip_range_high,
            kl_coefficient,
            loss_denominator,
            importance_sampling: parse_importance_sampling_level(importance_sampling_level)?,
            seed,
            scheduler_total_rollouts,
        };
        let training = self.training.clone();
        let mut callback_error = None;
        let result = training::batch::train_grpo_batch(
            self.trainer_mut()?,
            &sequences,
            &params,
            &training,
            &mut |progress| {
                if callback_error.is_some() {
                    return;
                }
                if let Some(callback) = callback.as_ref() {
                    Python::attach(|py| {
                        if let Err(error) = callback.call1(py, (progress_tuple(progress),)) {
                            callback_error = Some(error);
                        }
                    });
                }
            },
        );
        if let Some(error) = callback_error {
            return Err(error);
        }
        result.map(metrics_tuple).map_err(python_error)
    }

    #[pyo3(signature = (
        prompts,
        reward_command,
        *,
        reward_mode="persistent",
        reward_timeout_seconds=300,
        updates=1,
        rollout_batch_size=4,
        ppo_epochs=4,
        clip_range=0.2,
        kl_coefficient=0.01,
        critic_enabled=true,
        gamma=1.0,
        gae_lambda=0.95,
        value_learning_rate=0.01,
        value_epochs=8,
        feature_dtype="f32",
        temperature=1.0,
        top_p=1.0,
        max_new_tokens=128,
        seed=42,
        callback=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn fit_ppo(
        &mut self,
        prompts: String,
        reward_command: Vec<String>,
        reward_mode: &str,
        reward_timeout_seconds: u64,
        updates: u32,
        rollout_batch_size: usize,
        ppo_epochs: u32,
        clip_range: f32,
        kl_coefficient: f32,
        critic_enabled: bool,
        gamma: f32,
        gae_lambda: f32,
        value_learning_rate: f32,
        value_epochs: u32,
        feature_dtype: &str,
        temperature: f32,
        top_p: f32,
        max_new_tokens: u32,
        seed: u32,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        if !feature_dtype.trim().eq_ignore_ascii_case("f32") && !critic_enabled {
            return Err(PyValueError::new_err(
                "feature_dtype only applies to the critic's feature matrix; \
                 enable the critic or drop the argument",
            ));
        }
        let config = PpoConfig {
            prompts: prompts.into(),
            reward_command,
            reward_protocol: parse_reward_protocol(reward_mode, reward_timeout_seconds)?,
            updates,
            rollout_batch_size,
            ppo_epochs,
            clip_range,
            kl_coefficient,
            critic: CriticConfig {
                enabled: critic_enabled,
                gamma,
                gae_lambda,
                value_lr: value_learning_rate,
                value_epochs,
                feature_dtype: parse_feature_dtype(feature_dtype)?,
            },
            sampling: SamplingParams {
                temperature,
                top_p,
                max_new_tokens,
                seed,
            },
        };
        let training = self.training.clone();
        let mut callback_error = None;
        let result = training::ppo::run(self.trainer_mut()?, &config, &training, &mut |progress| {
            if callback_error.is_some() {
                return;
            }
            if let Some(callback) = callback.as_ref() {
                Python::attach(|py| {
                    if let Err(error) = callback.call1(py, (progress_tuple(progress),)) {
                        callback_error = Some(error);
                    }
                });
            }
        });
        if let Some(error) = callback_error {
            return Err(error);
        }
        result.map(metrics_tuple).map_err(python_error)
    }

    #[pyo3(signature = (
        prompts,
        reward_command,
        *,
        reward_mode="persistent",
        reward_timeout_seconds=300,
        updates=1,
        prompts_per_update=1,
        group_size=4,
        grpo_epochs=4,
        clip_range_low=0.2,
        clip_range_high=0.28,
        importance_sampling_level="token",
        kl_coefficient=0.0,
        mask_truncated=false,
        max_new_tokens=128,
        seed=42,
        callback=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn fit_grpo(
        &mut self,
        prompts: String,
        reward_command: Vec<String>,
        reward_mode: &str,
        reward_timeout_seconds: u64,
        updates: u32,
        prompts_per_update: usize,
        group_size: usize,
        grpo_epochs: u32,
        clip_range_low: f32,
        clip_range_high: f32,
        importance_sampling_level: &str,
        kl_coefficient: f32,
        mask_truncated: bool,
        max_new_tokens: u32,
        seed: u32,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        let config = GrpoConfig {
            prompts: prompts.into(),
            reward_command,
            reward_protocol: parse_reward_protocol(reward_mode, reward_timeout_seconds)?,
            updates,
            prompts_per_update,
            group_size,
            grpo_epochs,
            clip_range_low,
            clip_range_high,
            importance_sampling_level: parse_importance_sampling_level(importance_sampling_level)?,
            kl_coefficient,
            mask_truncated,
            baseline: AdvantageBaseline::Mean,
            prompt_order: PromptOrder::Sequential,
            overlong_penalty: None,
            kl_schedule: None,
            dynamic_sampling: None,
            // This binding accepts a reward command; judge configuration belongs
            // to the document-based APIs.
            judge: None,
            max_stalled_updates: DEFAULT_MAX_STALLED_UPDATES,
            sampling: SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                max_new_tokens,
                seed,
            },
        };
        let training = self.training.clone();
        let mut callback_error = None;
        let result =
            training::grpo::run(self.trainer_mut()?, &config, &training, &mut |progress| {
                if callback_error.is_some() {
                    return;
                }
                if let Some(callback) = callback.as_ref() {
                    Python::attach(|py| {
                        if let Err(error) = callback.call1(py, (progress_tuple(progress),)) {
                            callback_error = Some(error);
                        }
                    });
                }
            });
        if let Some(error) = callback_error {
            return Err(error);
        }
        result.map(metrics_tuple).map_err(python_error)
    }

    #[pyo3(signature = (
        teacher_path,
        prompts,
        *,
        updates=1,
        prompts_per_update=1,
        samples_per_prompt=1,
        distill_epochs=1,
        clip_range_low=0.2,
        clip_range_high=0.28,
        weight_clip=5.0,
        kl_coefficient=0.0,
        mask_truncated=false,
        max_new_tokens=128,
        seed=42,
        callback=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn fit_distill(
        &mut self,
        teacher_path: String,
        prompts: String,
        updates: u32,
        prompts_per_update: usize,
        samples_per_prompt: usize,
        distill_epochs: u32,
        clip_range_low: f32,
        clip_range_high: f32,
        weight_clip: f32,
        kl_coefficient: f32,
        mask_truncated: bool,
        max_new_tokens: u32,
        seed: u32,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        let config = DistillConfig {
            // `fit_distill` is the on-policy binding. Offline top-k reads two
            // files and runs no sampler, so it belongs to `distill-teacher` and
            // a `[distill] mode = "topk_offline"` document, not to a call that
            // hands over a prompt list and a sampling seed.
            mode: DistillMode::OnPolicy,
            teacher_path: teacher_path.into(),
            prompts: prompts.into(),
            updates,
            prompts_per_update,
            samples_per_prompt,
            distill_epochs,
            clip_range_low,
            clip_range_high,
            weight_clip,
            kl_coefficient,
            mask_truncated,
            prompt_order: PromptOrder::Sequential,
            // Strictly on-policy, and not a parameter: the advantage subtracts
            // the behaviour log-probability the sampler recorded, so a modified
            // sampling distribution would make the two terms describe two
            // different policies.
            sampling: SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                max_new_tokens,
                seed,
            },
        };
        let training = self.training.clone();
        let mut callback_error = None;
        let result =
            training::distill::run(self.trainer_mut()?, &config, &training, &mut |progress| {
                if callback_error.is_some() {
                    return;
                }
                if let Some(callback) = callback.as_ref() {
                    Python::attach(|py| {
                        if let Err(error) = callback.call1(py, (progress_tuple(progress),)) {
                            callback_error = Some(error);
                        }
                    });
                }
            });
        if let Some(error) = callback_error {
            return Err(error);
        }
        result.map(metrics_tuple).map_err(python_error)
    }

    /// Offline preference optimization over a file of chosen/rejected pairs.
    ///
    /// `beta` defaults per loss; `reference` is read by `dpo` and `ipo` only
    /// (`initial` by default, or `base`), and `label_smoothing` and
    /// `gamma_beta_ratio` by `dpo` and `simpo` only. A value set for a loss that
    /// does not read it is refused, as the TOML section refuses it. No resume:
    /// the reference is scored at the start of the call.
    #[pyo3(signature = (
        data,
        *,
        loss="dpo",
        beta=None,
        reference=None,
        label_smoothing=None,
        gamma_beta_ratio=None,
        epochs=1,
        shuffle=true,
        pairs_per_step=None,
        logps_drop_warn=2.0,
        seed=42,
        eval_data=None,
        callback=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn fit_preference(
        &mut self,
        data: String,
        loss: &str,
        beta: Option<f32>,
        reference: Option<&str>,
        label_smoothing: Option<f32>,
        gamma_beta_ratio: Option<f32>,
        epochs: u32,
        shuffle: bool,
        pairs_per_step: Option<u32>,
        logps_drop_warn: f32,
        seed: u32,
        eval_data: Option<String>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        let refuse = |key: &str, reader: &str| {
            PyValueError::new_err(format!(
                "{key} is only read by loss='{reader}', and this call's loss is '{loss}'"
            ))
        };
        let loss = match loss.trim().to_ascii_lowercase().as_str() {
            "dpo" => PreferenceLoss::Dpo {
                beta: beta.unwrap_or(0.1),
                label_smoothing: label_smoothing.unwrap_or(0.0),
            },
            "ipo" => PreferenceLoss::Ipo {
                beta: beta.unwrap_or(0.1),
            },
            "simpo" => PreferenceLoss::Simpo {
                beta: beta.unwrap_or(2.0),
                gamma_beta_ratio: gamma_beta_ratio.unwrap_or(0.5),
            },
            "orpo" => PreferenceLoss::Orpo {
                beta: beta.unwrap_or(0.1),
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown preference loss '{other}'; use dpo, ipo, simpo or orpo"
                )));
            }
        };
        if label_smoothing.is_some() && !matches!(loss, PreferenceLoss::Dpo { .. }) {
            return Err(refuse("label_smoothing", "dpo"));
        }
        if gamma_beta_ratio.is_some() && !matches!(loss, PreferenceLoss::Simpo { .. }) {
            return Err(refuse("gamma_beta_ratio", "simpo"));
        }
        let reference = match (loss.uses_reference(), reference) {
            (true, None | Some("initial")) => Some(ReferenceSource::Initial),
            (true, Some("base")) => Some(ReferenceSource::Base),
            (true, Some(other)) => {
                return Err(PyValueError::new_err(format!(
                    "unknown preference reference '{other}'; use initial or base"
                )));
            }
            (false, None) => None,
            (false, Some(_)) => {
                return Err(PyValueError::new_err(format!(
                    "reference is only read by a loss that compares against one (dpo, ipo), \
                     and loss='{}' is reference-free",
                    loss.name()
                )));
            }
        };
        if epochs == 0 {
            return Err(PyValueError::new_err("epochs must be greater than zero"));
        }
        let config = PreferenceConfig {
            data: data.into(),
            loss,
            reference,
            shuffle,
            seed,
            pairs_per_step,
            logps_drop_warn,
        };
        config.validate().map_err(python_error)?;
        // A step holds whole pairs, so it spans the whole trained window.
        self.training
            .validate_whole_window_step(
                "a preference step trains whole pairs, which a window narrower than the \
                 context would cut between two steps",
                "pair",
            )
            .map_err(python_error)?;
        let training = self.training.clone();
        let eval = eval_data.map(std::path::PathBuf::from);
        let mut callback_error = None;
        let result = training::preference::run(
            self.trainer_mut()?,
            &config,
            &training,
            epochs,
            eval.as_deref(),
            &mut |progress| {
                if callback_error.is_some() {
                    return;
                }
                if let Some(callback) = callback.as_ref() {
                    Python::attach(|py| {
                        if let Err(error) = callback.call1(py, (progress_tuple(progress),)) {
                            callback_error = Some(error);
                        }
                    });
                }
            },
        );
        if let Some(error) = callback_error {
            return Err(error);
        }
        result.map(metrics_tuple).map_err(python_error)
    }

    #[pyo3(signature = (
        scenarios_json,
        judge_json,
        mcp_servers_json,
        *,
        environment_json=None,
        updates=1,
        scenarios_per_update=1,
        group_size=8,
        epochs=4,
        max_turns=6,
        max_new_tokens=512,
        max_trajectory_tokens,
        max_rollout_secs=300,
        end_on_no_tool_call=true,
        max_failed_turns=0,
        clip_range_low=0.2,
        clip_range_high=0.28,
        importance_sampling_level="token",
        kl_coefficient=0.0,
        judge_failure="drop_group",
        max_dropped_fraction=0.5,
        drop_degenerate_groups=false,
        skip_empty_updates=false,
        truncation="drop",
        seed=42,
        callback=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn fit_agentic_grpo(
        &mut self,
        scenarios_json: &str,
        judge_json: Option<&str>,
        mcp_servers_json: &str,
        environment_json: Option<&str>,
        updates: u32,
        scenarios_per_update: usize,
        group_size: usize,
        epochs: u32,
        max_turns: usize,
        max_new_tokens: u32,
        max_trajectory_tokens: usize,
        max_rollout_secs: u64,
        end_on_no_tool_call: bool,
        max_failed_turns: usize,
        clip_range_low: f32,
        clip_range_high: f32,
        importance_sampling_level: &str,
        kl_coefficient: f32,
        judge_failure: &str,
        max_dropped_fraction: f32,
        drop_degenerate_groups: bool,
        skip_empty_updates: bool,
        truncation: &str,
        seed: u64,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<MetricsTuple> {
        let scenarios: Vec<Scenario> = serde_json::from_str(scenarios_json)
            .map_err(|error| PyValueError::new_err(format!("invalid scenarios JSON: {error}")))?;
        let mcp_configs: Vec<McpServerConfig> = serde_json::from_str(mcp_servers_json)
            .map_err(|error| PyValueError::new_err(format!("invalid MCP servers JSON: {error}")))?;
        // `None` is a run with no judge: only what the environment scored is
        // trained on. The pair is checked on the Python side, where the error
        // can name the two fields.
        let judge: Option<JudgeConfig> = judge_json
            .map(serde_json::from_str)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid judge JSON: {error}")))?;
        // Same serialized shape as the TOML frontend and the server catalogue,
        // so `type = "container"` means one thing across the three of them.
        let environment: Option<EnvironmentConfig> = environment_json
            .map(serde_json::from_str)
            .transpose()
            .map_err(|error| PyValueError::new_err(format!("invalid environment JSON: {error}")))?;
        // Shared servers must be stateless when an environment owns trajectory
        // session state.
        if environment.is_some()
            && let Some(server) = mcp_configs.iter().find(|server| !server.stateless)
        {
            return Err(PyValueError::new_err(format!(
                "MCP server '{}' must set stateless = true before it can be shared with an environment; otherwise group members may contaminate each other",
                server.name
            )));
        }
        let failure = match judge_failure {
            "drop_group" => JudgeFailurePolicy::DropGroup,
            "fail" => JudgeFailurePolicy::Fail,
            value => {
                return Err(PyValueError::new_err(format!(
                    "unknown judge_failure '{value}'"
                )));
            }
        };
        let truncation = match truncation {
            "drop" => TruncationPolicy::Drop,
            "min_reward" => TruncationPolicy::MinReward,
            value => {
                return Err(PyValueError::new_err(format!(
                    "unknown truncation '{value}'"
                )));
            }
        };
        let config = AgentGrpoConfig {
            updates,
            scenarios_per_update,
            group_size,
            epochs,
            clip_range_low,
            clip_range_high,
            importance_sampling_level: parse_importance_sampling_level(importance_sampling_level)?,
            kl_coefficient,
            seed,
            limits: RolloutLimits {
                max_turns,
                max_new_tokens_per_turn: max_new_tokens,
                max_trajectory_tokens,
                max_rollout_secs,
                end_on_no_tool_call,
                max_failed_turns,
            },
            judge_failure: failure,
            max_dropped_fraction,
            drop_degenerate_groups,
            skip_empty_updates,
            truncation,
        };
        config.validate().map_err(agent_python_error)?;
        // Python resolves paths before handing them over, so the judge's cache
        // path is already absolute.
        let reward = judge
            .map(|judge| judge.build(std::path::Path::to_path_buf))
            .transpose()
            .map_err(agent_python_error)?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|error| PyRuntimeError::new_err(format!("build agent runtime: {error}")))?;
        let local = tokio::task::LocalSet::new();
        // Connecting to a daemon, pulling an image and validating every task
        // declaration happens before a single token is generated.
        let mut environments = match &environment {
            Some(config) => {
                let toolsets = config
                    .resolve_tools(&retrograd_agent::tools::ToolRegistry::builtin())
                    .map_err(agent_python_error)?
                    .map(|session| session.toolsets);
                Some(
                    local
                        .block_on(&runtime, config.build(toolsets))
                        .map_err(agent_python_error)?,
                )
            }
            None => None,
        };
        let provider = if mcp_configs.is_empty() {
            None
        } else {
            Some(
                local
                    .block_on(&runtime, McpToolProvider::connect(mcp_configs))
                    .map_err(agent_python_error)?,
            )
        };
        // McpToolProvider is intentionally not Clone; wrap the concrete value
        // once and retain a second Arc for bounded shutdown.
        let provider = provider.map(std::sync::Arc::new);
        let tools: Option<std::sync::Arc<dyn ToolProvider>> = provider
            .as_ref()
            .map(|provider| provider.clone() as std::sync::Arc<dyn ToolProvider>);
        // Merge shared servers into the environment's catalogue so the model sees
        // only tools the environment can route.
        if let Some(shared) = tools.clone()
            && let Some(world) = environments.take()
        {
            environments = Some(std::sync::Arc::new(
                local
                    .block_on(&runtime, SharedToolsFactory::new(world, shared))
                    .map_err(agent_python_error)?,
            ));
        }
        let trainer = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("trainer is closed"))?;
        let training = self.training.clone();
        let mut callback_error = None;
        let mut on_progress = |progress: Progress| {
            if callback_error.is_some() {
                return;
            }
            if let Some(callback) = callback.as_ref() {
                Python::attach(|py| {
                    if let Err(error) = callback.call1(py, (progress_tuple(progress),)) {
                        callback_error = Some(error);
                    }
                });
            }
        };
        let mut run =
            AgenticRun::new(trainer, scenarios, config, training).on_progress(&mut on_progress);
        if let Some(reward) = reward {
            run = run.with_judge(reward);
        }
        if environments.is_none()
            && let Some(tools) = tools
        {
            run = run.with_tools(tools);
        }
        if let Some(environments) = environments {
            run = run.with_environments(environments);
        }
        let outcome = local.block_on(&runtime, run.run());
        if let Some(provider) = provider {
            local.block_on(&runtime, provider.shutdown());
        }
        self.inner = outcome.trainer;
        if let Some(error) = callback_error {
            return Err(error);
        }
        outcome
            .result
            .map(metrics_tuple)
            .map_err(agent_python_error)
    }
}
