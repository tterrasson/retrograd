use std::path::{Path, PathBuf};

use crate::error::{ApiError, ApiResult, ErrorCode, ProblemKind};

use super::app::AppState;

impl AppState {
    /// Validates a client-supplied path against the configured roots.
    ///
    /// Canonicalizes first, so `..` segments and symlinks are resolved before the
    /// containment check - comparing the strings as given would let
    /// `roots/../etc/passwd` through.
    pub fn resolve_path(&self, raw: &str, pointer: &str) -> ApiResult<PathBuf> {
        let candidate = PathBuf::from(raw);
        let canonical = candidate.canonicalize().map_err(|error| {
            ApiError::invalid(format!("path '{raw}' cannot be resolved: {error}"))
                .with_field(
                    pointer,
                    ErrorCode::PathNotFound,
                    "no such file or directory",
                )
                .with_hint(
                    "if this path is not reachable from the server's filesystem, \
                     upload it with POST /v1/datasets instead",
                )
        })?;
        if self.config.path_roots.is_empty() {
            return Ok(canonical);
        }
        let allowed = self.config.path_roots.iter().any(|root| {
            root.canonicalize()
                .map(|root| canonical.starts_with(root))
                .unwrap_or(false)
        });
        if allowed {
            Ok(canonical)
        } else {
            // The message names neither the roots nor the resolved path: both
            // would describe the server's filesystem to a caller who is being
            // told they may not read it.
            Err(ApiError::new(
                ProblemKind::ForbiddenPath,
                "path is outside every allowed root",
            )
            .with_field(
                pointer,
                ErrorCode::ForbiddenPath,
                "not under an allowed root",
            )
            .with_hint("upload the dataset instead"))
        }
    }

    /// Resolves a path that may not exist yet by canonicalizing its nearest
    /// existing ancestor. This applies the same component-aware root policy as
    /// [`Self::resolve_path`] without requiring an output file to pre-exist.
    pub fn resolve_output_path(&self, path: &Path, pointer: &str) -> ApiResult<PathBuf> {
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|error| {
                    ApiError::internal(format!("working directory is unavailable: {error}"))
                })?
                .join(path)
        };
        let mut ancestor = absolute.clone();
        let mut suffix = Vec::new();
        while !ancestor.exists() {
            let name = ancestor.file_name().ok_or_else(|| {
                ApiError::invalid("output path has no existing ancestor").with_field(
                    pointer,
                    ErrorCode::PathNotFound,
                    "no existing parent directory",
                )
            })?;
            suffix.push(name.to_os_string());
            if !ancestor.pop() {
                break;
            }
        }
        let mut canonical = ancestor.canonicalize().map_err(|error| {
            ApiError::invalid(format!("output parent cannot be resolved: {error}")).with_field(
                pointer,
                ErrorCode::PathNotFound,
                "parent directory cannot be resolved",
            )
        })?;
        for component in suffix.into_iter().rev() {
            canonical.push(component);
        }
        if self.config.path_roots.is_empty()
            || self.config.path_roots.iter().any(|root| {
                root.canonicalize()
                    .map(|root| canonical.starts_with(root))
                    .unwrap_or(false)
            })
        {
            Ok(canonical)
        } else {
            Err(ApiError::new(
                ProblemKind::ForbiddenPath,
                "output path is outside every allowed root",
            )
            .with_field(
                pointer,
                ErrorCode::ForbiddenPath,
                "not under an allowed root",
            ))
        }
    }

    pub(crate) fn resolve_expert_history_dir(&self, path: &Path) -> ApiResult<PathBuf> {
        self.resolve_output_path(path, "/config/serving/experts/history_dir")
    }

    /// Applies `path_roots` to every filesystem path a complete configuration
    /// can make the engine read or write. `managed_adapter` skips the recipe's
    /// placeholder: run creation replaces it with a server-owned run path.
    pub fn validate_run_paths(
        &self,
        config: &retrograd_config::RunConfig,
        managed: Managed,
    ) -> ApiResult<()> {
        self.resolve_path(&config.model.to_string_lossy(), "/config/model/path")?;
        if let Some(reference) = &config.reference {
            self.resolve_path(
                &reference.model.to_string_lossy(),
                "/config/reference/model",
            )?;
        }
        match &config.algorithm {
            retrograd_config::Algorithm::Sft(value) => {
                self.resolve_path(&value.data.to_string_lossy(), "/config/sft/data")?;
            }
            retrograd_config::Algorithm::Ppo(value) => {
                self.resolve_path(&value.prompts.to_string_lossy(), "/config/ppo/prompts")?;
            }
            retrograd_config::Algorithm::Preference(value) => {
                self.resolve_path(&value.data.to_string_lossy(), "/config/preference/data")?;
            }
            retrograd_config::Algorithm::Decision(value) => {
                self.resolve_path(&value.data.to_string_lossy(), "/config/decision/data")?;
                if let Some(path) = &value.template {
                    self.resolve_path(&path.to_string_lossy(), "/config/decision/template")?;
                }
                // A copy of the base model: an output like the run's own.
                if let Some(path) = &value.export_base {
                    self.resolve_output_path(path, "/config/decision/export_base")?;
                }
            }
            retrograd_config::Algorithm::Grpo(value) => {
                self.resolve_path(&value.prompts.to_string_lossy(), "/config/grpo/prompts")?;
            }
            retrograd_config::Algorithm::Distill(value) => {
                // The two modes read different files, and the sandbox has to
                // reach exactly the ones the run will open - a prompt list on one
                // path, a corpus and its sidecar on the other.
                match value.mode.offline() {
                    Some(offline) => {
                        self.resolve_path(&offline.data.to_string_lossy(), "/config/distill/data")?;
                        self.resolve_path(
                            &offline.sidecar.to_string_lossy(),
                            "/config/distill/sidecar",
                        )?;
                    }
                    None => {
                        self.resolve_path(
                            &value.prompts.to_string_lossy(),
                            "/config/distill/prompts",
                        )?;
                    }
                }
                // The teacher is an input the server must be able to reach, and
                // it is the one path of this section that is not a dataset: a
                // run whose teacher sits outside the sandbox fails here rather
                // than after the student is already loaded.
                self.resolve_path(
                    &value.teacher_path.to_string_lossy(),
                    "/config/distill/teacher_path",
                )?;
            }
            retrograd_config::Algorithm::AgentGrpo(value) => {
                self.resolve_path(
                    &value.scenarios.to_string_lossy(),
                    "/config/agent/scenarios",
                )?;
                for (index, path) in value.tool_plan.mcp_config_files.iter().enumerate() {
                    self.resolve_path(
                        &path.to_string_lossy(),
                        &format!("/config/agent/mcp_config/{index}"),
                    )?;
                }
            }
        }
        if !managed.adapter {
            self.resolve_output_path(&config.output.path, "/config/output/path")?;
        }
        if let Some(path) = config
            .lora
            .as_ref()
            .and_then(|lora| lora.init_adapter.as_ref())
        {
            self.resolve_path(&path.to_string_lossy(), "/config/lora/init_adapter")?;
        }
        if let Some(evaluation) = &config.evaluation {
            self.resolve_path(
                &evaluation.data.to_string_lossy(),
                "/config/evaluation/data",
            )?;
        }
        if let Some(checkpoint) = &config.checkpoint {
            self.resolve_output_path(&checkpoint.directory, "/config/checkpoint/directory")?;
            if let Some(path) = &checkpoint.resume_from {
                self.resolve_path(&path.to_string_lossy(), "/config/checkpoint/resume_from")?;
            }
        }
        if let Some(path) = &config.metrics.tensorboard_dir {
            self.resolve_output_path(path, "/config/metrics/tensorboard_dir")?;
        }
        if let Some(path) = &config.metrics.wandb_export_dir {
            self.resolve_output_path(path, "/config/metrics/wandb_export_dir")?;
        }
        if let Some(path) = config
            .serving
            .as_ref()
            .and_then(|serving| serving.experts.history_dir.as_deref())
        {
            self.resolve_expert_history_dir(path)?;
        }
        if let Some(observe) = &config.observe
            && !managed.observe
        {
            self.resolve_output_path(&observe.directory, "/config/observe/directory")?;
        }
        Ok(())
    }
}

/// Output paths the server chooses itself, under the run's own directory, and
/// which a path check therefore skips: they are placeholders until the run
/// exists.
#[derive(Clone, Copy, Debug, Default)]
pub struct Managed {
    pub adapter: bool,
    pub observe: bool,
}
