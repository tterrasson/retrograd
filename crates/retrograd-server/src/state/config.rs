use std::path::{Path, PathBuf};

use retrograd_core::Result as CoreResult;
use retrograd_plan::budget::{BudgetRequest, MarginPolicy};
use serde::Deserialize;

use crate::catalog::CatalogDeclaration;

/// The operator's configuration file, read once at startup.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Loopback by default: exposing a training API to a network is a decision,
    /// not a default.
    pub bind: Option<String>,
    pub state_dir: Option<PathBuf>,
    pub vram_budget: BudgetRequest,
    pub ram_budget: BudgetRequest,
    pub margin: MarginPolicy,
    /// A single run per process unless the operator has several devices: two
    /// trainers mean two sets of weights and KV caches on one device.
    pub max_concurrent_runs: Option<usize>,
    /// Measure a candidate configuration before creating a run.
    /// On by default: the model is about to be loaded anyway, so the measurement
    /// costs the load the run would pay, and it is what keeps the cost model
    /// honest on this machine. Turning it off trades that for a faster `201`.
    pub calibrate_runs: Option<bool>,
    /// Directory roots every client-supplied path must resolve inside. Empty
    /// means unrestricted, which turns the API into an arbitrary file reader; it
    /// is therefore allowed only on loopback, where the caller can already read
    /// the filesystem (see [`ServerConfig::validate`]).
    pub path_roots: Vec<PathBuf>,
    /// Whether `recipe.data.path` / `recipe.eval.path` - a literal filesystem
    /// path, as opposed to an uploaded dataset's id - is accepted at all.
    /// Default: on for a loopback bind, off otherwise:
    /// the same asymmetry `path_roots` and `auth_token` already draw. A caller
    /// on loopback can already read the filesystem, so the field costs
    /// nothing there; the moment the socket leaves the machine it is the
    /// difference between a training API and a way to name any file on disk.
    pub allow_local_paths: Option<bool>,
    /// Shared bearer token. Absent disables authentication, which is only
    /// accepted on a loopback bind.
    ///
    /// Read from `RETROGRAD_SERVER_TOKEN` when the file does not set it, so a
    /// deployment does not have to write its secret into a config file.
    pub auth_token: Option<String>,
    /// How long `evaluate` and `generate` may wait for the run's next progress
    /// callback. They are the only routes that wait at all.
    pub command_timeout_seconds: Option<u64>,
    /// How long any other request may take. The event streams are exempt: an SSE
    /// connection is meant to stay open, and a timeout layer over one would cut it
    /// every minute.
    pub request_timeout_seconds: Option<u64>,
    /// Largest request body accepted. A recipe or a configuration is kilobytes.
    pub max_body_bytes: Option<usize>,
    /// Requests served at once. Bounds what an unauthenticated caller on loopback
    /// can make the process do concurrently; runs have their own, much smaller,
    /// limit (`max_concurrent_runs`).
    pub max_concurrent_requests: Option<usize>,
    /// Trim absolute paths out of error responses, keeping them in the logs.
    /// Defaults to on for any bind that is not loopback: what leaves the
    /// machine is redacted, and a shared bearer token is not an identity.
    pub redact_error_paths: Option<bool>,
    /// Largest single dataset `POST /v1/datasets` accepts, in bytes. Default
    /// 1 GiB.
    pub max_dataset_bytes: Option<u64>,
    /// Total bytes every stored dataset may occupy together. Default 20 GiB.
    pub max_datasets_bytes: Option<u64>,
    /// Maximum pause between two chunks of a dataset upload. This is distinct
    /// from the total request timeout: a large upload may take hours while a
    /// stalled connection must eventually release its concurrency slot.
    pub upload_idle_timeout_seconds: Option<u64>,
    #[serde(rename = "reward")]
    pub rewards: Vec<CatalogDeclaration>,
    #[serde(rename = "judge")]
    pub judges: Vec<CatalogDeclaration>,
    #[serde(rename = "mcp_server")]
    pub mcp_servers: Vec<CatalogDeclaration>,
    /// `[[environment]]`: what a trajectory acts on. The operator declares the
    /// image, the limits and the pool; a client only ever names an id.
    #[serde(rename = "environment")]
    pub environments: Vec<CatalogDeclaration>,
    /// `[serving]`: `/v1/chat/completions` and `/v1/models` over the runs'
    /// weights.
    pub serving: ServingConfig,
    /// Whether the web interface is served under `/`, in a build that embeds
    /// one. On by default there; a build without it has nothing to turn on.
    pub ui: Option<bool>,
    /// How many updates of a rollout run export their texts when the client
    /// does not choose: `observe.every` is derived so the run exports about
    /// this many. Default 100.
    pub observe_target_updates: Option<u32>,
}

/// `[serving]`: the OpenAI-compatible endpoint.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServingConfig {
    /// On by default: it serves nothing a caller could not already reach
    /// through `generate` and the artefacts.
    pub enabled: Option<bool>,
    /// Seconds a loaded model may sit unused before the device is given back.
    pub idle_seconds: Option<u64>,
    /// Seconds a load waits for the device a run holds. Zero, the default,
    /// refuses at once with a 503 naming the run.
    pub device_wait_seconds: Option<u64>,
    /// Chat requests waiting for admission.
    pub queue: Option<usize>,
    /// Sequence slots of the serving pool: how many answers decode at once.
    /// Absent: the serving default.
    pub n_seq_max: Option<u32>,
    /// How queued chat requests are admitted: `continuous` (the default; a
    /// freed slot is refilled at the next step) or `lockstep` (canonical waves,
    /// for evaluation and tests).
    pub admission: Option<String>,
    /// Largest chat request accepted. A long conversation outgrows the
    /// small-request ceiling of the rest of the API.
    pub max_body_bytes: Option<usize>,
    /// Directory of the on-disk Responses store (one JSON per response, atomic
    /// writes, TTL purge). Absent: the bounded in-memory LRU, which never
    /// writes to disk.
    pub responses_store_dir: Option<PathBuf>,
    /// Seconds a stored response lives before the purge removes it. Default
    /// 86400 (a day); pinned ancestors of living chains are never purged.
    pub responses_store_ttl_seconds: Option<u64>,
}

impl ServingConfig {
    pub fn enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    pub fn idle(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.idle_seconds.unwrap_or(300))
    }

    pub fn device_wait(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.device_wait_seconds.unwrap_or(0))
    }

    pub fn queue(&self) -> usize {
        self.queue.unwrap_or(8)
    }

    pub fn admission(&self) -> retrograd_infer::AdmissionMode {
        match self.admission.as_deref() {
            Some("lockstep") => retrograd_infer::AdmissionMode::Lockstep,
            // `continuous` is the serving default; anything else falls back to
            // it rather than refusing to start over a typo'd string.
            _ => retrograd_infer::AdmissionMode::Continuous,
        }
    }

    pub fn max_body_bytes(&self) -> usize {
        self.max_body_bytes.unwrap_or(4 * 1024 * 1024)
    }

    /// How long a stored response lives before the purge removes it.
    pub fn responses_store_ttl(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.responses_store_ttl_seconds.unwrap_or(86400))
    }
}

impl ServerConfig {
    pub fn load(path: impl AsRef<Path>) -> CoreResult<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|error| {
            retrograd_core::Error::invalid(format!(
                "could not read server config {}: {error}",
                path.display()
            ))
        })?;
        let config: Self = toml::from_str(&text).map_err(|error| {
            retrograd_core::Error::invalid(format!(
                "invalid server config {}: {error}",
                path.display()
            ))
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Reads `RETROGRAD_SERVER_TOKEN` when the file left `auth_token` unset.
    ///
    /// Separate from [`Self::load`] so a test can build a configuration without
    /// the ambient environment deciding whether it is authenticated.
    pub fn with_token_from_env(mut self) -> Self {
        if self.auth_token.is_none() {
            self.auth_token = std::env::var("RETROGRAD_SERVER_TOKEN")
                .ok()
                .map(|token| token.trim().to_string())
                .filter(|token| !token.is_empty());
        }
        self
    }

    pub fn validate(&self) -> CoreResult<()> {
        self.margin.validate()?;
        if self.max_concurrent_runs == Some(0) {
            return Err(retrograd_core::Error::invalid(
                "max_concurrent_runs must be greater than zero",
            ));
        }
        for (name, value) in [
            ("max_concurrent_requests", self.max_concurrent_requests),
            ("max_body_bytes", self.max_body_bytes),
            ("serving.queue", self.serving.queue),
            (
                "serving.n_seq_max",
                self.serving.n_seq_max.map(|value| value as usize),
            ),
            ("serving.max_body_bytes", self.serving.max_body_bytes),
            (
                "observe_target_updates",
                self.observe_target_updates.map(|value| value as usize),
            ),
        ] {
            if value == Some(0) {
                return Err(retrograd_core::Error::invalid(format!(
                    "{name} must be greater than zero"
                )));
            }
        }
        if let Some(admission) = &self.serving.admission
            && !matches!(admission.as_str(), "continuous" | "lockstep")
        {
            return Err(retrograd_core::Error::invalid(format!(
                "serving.admission must be `continuous` or `lockstep`; got `{admission}`"
            )));
        }
        for (name, value) in [
            ("command_timeout_seconds", self.command_timeout_seconds),
            ("request_timeout_seconds", self.request_timeout_seconds),
            (
                "upload_idle_timeout_seconds",
                self.upload_idle_timeout_seconds,
            ),
            ("serving.idle_seconds", self.serving.idle_seconds),
        ] {
            if value == Some(0) {
                return Err(retrograd_core::Error::invalid(format!(
                    "{name} must be greater than zero"
                )));
            }
        }
        // The two refusals that make the defaults safe rather than merely
        // conservative. On loopback, a caller can already read the filesystem and
        // run processes, so neither a token nor a path root adds anything; the
        // moment the socket leaves the machine, both are the difference between a
        // training API and a remote file-and-process primitive.
        if !self.binds_loopback() {
            if self.auth_token.is_none() {
                return Err(retrograd_core::Error::invalid(format!(
                    "refusing to serve {} without auth_token: a training API reachable off \
                     this machine can read files and start processes",
                    self.bind_address()
                )));
            }
            if self.path_roots.is_empty() {
                return Err(retrograd_core::Error::invalid(format!(
                    "refusing to serve {} without path_roots: every model, dataset and output \
                     path comes from the client, so an empty root list is an arbitrary file \
                     reader",
                    self.bind_address()
                )));
            }
        }
        Ok(())
    }

    /// Whether the bind address is reachable only from this machine.
    ///
    /// Parsed rather than string-matched, so `[::1]:8471` and `127.0.0.2:0` are
    /// recognised as loopback and `0.0.0.0` is not. A host name that does not
    /// parse as an address is treated as **not** loopback: the safe reading of
    /// something we cannot confirm.
    pub fn binds_loopback(&self) -> bool {
        let address = self.bind_address();
        match address.parse::<std::net::SocketAddr>() {
            Ok(socket) => socket.ip().is_loopback(),
            Err(_) => address
                .rsplit_once(':')
                .map(|(host, _)| host.trim_matches(['[', ']']))
                .and_then(|host| host.parse::<std::net::IpAddr>().ok())
                .is_some_and(|ip| ip.is_loopback()),
        }
    }

    pub fn bind_address(&self) -> &str {
        self.bind.as_deref().unwrap_or("127.0.0.1:8471")
    }

    pub fn state_dir(&self) -> PathBuf {
        self.state_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("runs"))
    }

    pub fn concurrency(&self) -> usize {
        self.max_concurrent_runs.unwrap_or(1)
    }

    pub fn calibrate_runs(&self) -> bool {
        self.calibrate_runs.unwrap_or(true)
    }

    /// Default five minutes: long enough for a rollout update on a small model,
    /// short enough that a stuck run does not hold a client connection until it
    /// gives up on its own.
    pub fn command_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.command_timeout_seconds.unwrap_or(300))
    }

    /// Applies to everything except the event streams. Sixty seconds is generous
    /// for a plan (a geometry read and a cost model) and for a preflight behind
    /// the device queue it is not - which is the point: a preflight that waits for
    /// a training run to finish should fail, not hang.
    pub fn request_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.request_timeout_seconds.unwrap_or(60))
    }

    /// One minute without a body chunk is a stalled upload, independently of
    /// how long the complete transfer is allowed to take.
    pub fn upload_idle_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.upload_idle_timeout_seconds.unwrap_or(60))
    }

    pub fn max_body_bytes(&self) -> usize {
        self.max_body_bytes.unwrap_or(1024 * 1024)
    }

    pub fn max_concurrent_requests(&self) -> usize {
        self.max_concurrent_requests.unwrap_or(256)
    }

    pub fn redact_error_paths(&self) -> bool {
        self.redact_error_paths
            .unwrap_or_else(|| !self.binds_loopback())
    }

    pub fn allow_local_paths(&self) -> bool {
        self.allow_local_paths
            .unwrap_or_else(|| self.binds_loopback())
    }

    pub fn max_dataset_bytes(&self) -> u64 {
        self.max_dataset_bytes.unwrap_or(1024 * 1024 * 1024)
    }

    pub fn max_datasets_bytes(&self) -> u64 {
        self.max_datasets_bytes.unwrap_or(20 * 1024 * 1024 * 1024)
    }

    /// Whether `/` serves the web interface: asked for (the default) *and*
    /// compiled in.
    pub fn serves_ui(&self) -> bool {
        cfg!(feature = "ui") && self.ui.unwrap_or(true)
    }

    pub fn observe_target_updates(&self) -> u32 {
        self.observe_target_updates.unwrap_or(100)
    }
}
