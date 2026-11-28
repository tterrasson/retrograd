use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use retrograd_core::{Device, ExecutionProfile, PreflightReport};
use retrograd_plan::CalibrationStore;
use retrograd_plan::budget::{BudgetRequest, MemoryBaseline};
use tokio::sync::Semaphore;

use crate::catalog::Catalog;
use crate::error::{ApiError, ApiResult, ProblemKind};
use crate::lock::Recover as _;
use crate::runtime::{RunEngine, RunRegistry, TrainingEngine};

use super::backends::compiled_backends;
use super::baseline::measure_baseline;
use super::config::ServerConfig;
use super::probe::ModelProbe;

/// The serving session of one server: its weights loaded by `loader`, on the
/// device permit the runs queue on.
fn serving_session(
    config: &ServerConfig,
    device: &Arc<Semaphore>,
    registry: &Arc<RunRegistry>,
    loader: Arc<dyn retrograd_openai::Loader>,
) -> Arc<retrograd_openai::Session> {
    let lease = crate::api::openai::DevicePermit {
        device: device.clone(),
        registry: registry.clone(),
        wait: config.serving.device_wait(),
    };
    let session = retrograd_openai::Session::new(
        loader,
        Arc::new(lease),
        retrograd_openai::SessionOptions {
            idle: Some(config.serving.idle()),
            queue: config.serving.queue(),
            admission: config.serving.admission(),
        },
    )
    // Spawning one thread only fails when the process is out of resources, and
    // then nothing else in the server would start either.
    .expect("the serving thread starts");
    Arc::new(session)
}

/// How many model geometries may be read at once. Four because each one is an
/// mmap and a header parse: enough that a handful of clients planning at the same
/// time do not queue behind each other, few enough that a burst cannot pin an
/// unbounded number of file mappings.
const CONCURRENT_GEOMETRY_READS: usize = 4;

/// Everything a handler needs, cheap to clone.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServerConfig>,
    pub catalog: Arc<Catalog>,
    pub baseline: MemoryBaseline,
    pub probe: Arc<dyn ModelProbe>,
    /// One permit per concurrent device user. Resolutions and runs share it: two
    /// concurrent resolutions each loading a 4 GiB model would cause exactly the
    /// overflow the resolver exists to avoid.
    pub device: Arc<Semaphore>,
    /// Permits for reading a model's *geometry*, which is a host-only mmap and
    /// a header parse - no device allocation at all.
    ///
    /// Deliberately not the device semaphore: calibration really does build the
    /// training graph and must be serialized with runs, but a geometry read
    /// does not. Sharing one semaphore would mean no plan could be made while a
    /// run trains - hours of a `/v1/plan` blocking on a job it has nothing to
    /// do with. A separate, small pool bounds a burst of plans without
    /// coupling them to a run's lifetime.
    pub probes: Arc<Semaphore>,
    pub backends: Arc<Vec<String>>,
    /// Every run this process knows about, including the ones it read back from
    /// the state directory at startup.
    pub registry: Arc<RunRegistry>,
    /// What executes a configuration. Swapped for a fake in the fast lane, which
    /// is what lets the whole runtime be tested without a model.
    pub engine: Arc<dyn RunEngine>,
    /// The per-machine correction factors, read at startup and written
    /// back after every measurement. A `std` lock, not tokio's: it is never held
    /// across an await.
    pub calibration: Arc<RwLock<CalibrationStore>>,
    /// Immutable snapshots keyed by model file identity and requested device.
    /// A queued run must not wait for the active run merely to rediscover an
    /// identical capability set.
    pub(crate) execution_profiles: Arc<RwLock<BTreeMap<String, ExecutionProfile>>>,
    /// Exact graph preflights keyed by the V2 model/config/profile identity.
    /// Entries are invalidated naturally by engine, catalogue, model or shape
    /// changes because all of those facts are part of the key.
    pub(crate) preflights: Arc<RwLock<BTreeMap<String, PreflightReport>>>,
    /// Full model-content fingerprints, cached only while size and mtime agree.
    /// The tokenizer cache and resume contract need content identity; hashing a
    /// multi-gigabyte GGUF on every plan would make that correctness unusable.
    model_fingerprints: Arc<RwLock<FingerprintCache>>,
    /// Every dataset this server has stored, rebuilt from `state_dir/datasets/`
    /// at startup.
    pub datasets: Arc<crate::datasets::DatasetStore>,
    /// The thread that loads a run's weights to answer chat requests, on the
    /// device permit the runs queue on.
    pub serving: Arc<retrograd_openai::Session>,
    /// Where `store: true` responses live: the bounded in-memory LRU by
    /// default, the on-disk store when `serving.responses_store_dir` is set.
    pub responses_store: Arc<dyn retrograd_openai::ResponseStore>,
    /// What signs download links. Drawn at startup: a restart invalidates them.
    pub link_key: crate::links::LinkKey,
    /// The last listing of `GET /v1/model-files`, reused for a few seconds.
    pub(crate) model_files: Arc<std::sync::Mutex<Option<crate::model_files::Cached>>>,
}

/// What a cached fingerprint stays valid for: the file's size and modification
/// time. A model rewritten in place changes at least one of the two, and the
/// entry is recomputed rather than trusted.
type FileIdentity = (u64, Option<std::time::SystemTime>);

type FingerprintCache = BTreeMap<PathBuf, (FileIdentity, String)>;

impl AppState {
    pub fn new(config: ServerConfig, catalog: Catalog, probe: Arc<dyn ModelProbe>) -> Self {
        let concurrency = config.concurrency();
        let state_dir = config.state_dir();
        let calibration = CalibrationStore::load(state_dir.join("calibration.json"));
        let datasets = crate::datasets::DatasetStore::open(&state_dir);
        let device = Arc::new(Semaphore::new(concurrency));
        let registry = Arc::new(RunRegistry::open(state_dir));
        let serving = serving_session(
            &config,
            &device,
            &registry,
            // Cold targets are served by the inference engine, not a full
            // trainer: no optimizer, no training state on the device.
            Arc::new(retrograd_openai::EngineLoader),
        );
        let responses_store: Arc<dyn retrograd_openai::ResponseStore> =
            match &config.serving.responses_store_dir {
                Some(dir) => {
                    // A store directory that cannot be created is a startup
                    // configuration error, like a serving thread that cannot
                    // spawn: fail here rather than on a client's first
                    // `store: true` request.
                    let store = retrograd_openai::FileStore::new(
                        dir,
                        retrograd_openai::StoreOptions::default(),
                    )
                    .expect("the responses store directory can be created");
                    Arc::new(store)
                }
                None => Arc::new(retrograd_openai::MemoryStore::default()),
            };
        Self {
            catalog: Arc::new(catalog),
            baseline: measure_baseline(),
            probe,
            device,
            probes: Arc::new(Semaphore::new(CONCURRENT_GEOMETRY_READS)),
            backends: Arc::new(compiled_backends()),
            registry,
            engine: Arc::new(TrainingEngine),
            calibration: Arc::new(RwLock::new(calibration)),
            execution_profiles: Arc::new(RwLock::new(BTreeMap::new())),
            preflights: Arc::new(RwLock::new(BTreeMap::new())),
            model_fingerprints: Arc::new(RwLock::new(BTreeMap::new())),
            datasets: Arc::new(datasets),
            serving,
            responses_store,
            link_key: crate::links::LinkKey::generate(),
            model_files: Arc::new(std::sync::Mutex::new(None)),
            config: Arc::new(config),
        }
    }

    /// Replaces what the serving session loads weights with, keeping its
    /// device permit. For tests, which serve a fake model.
    pub fn with_serving_loader(mut self, loader: Arc<dyn retrograd_openai::Loader>) -> Self {
        self.serving = serving_session(&self.config, &self.device, &self.registry, loader);
        self
    }

    /// Replaces the engine. The one seam the tests need, and the only way to
    /// drive the runtime without a GGUF.
    pub fn with_engine(mut self, engine: Arc<dyn RunEngine>) -> Self {
        self.engine = engine;
        self
    }

    /// Where the correction table lives: one file for the whole state
    /// directory, not one per run - it describes the machine, not the job.
    pub fn calibration_path(&self) -> PathBuf {
        self.config.state_dir().join("calibration.json")
    }

    /// The server-wide budgets, before any per-run limit narrows them.
    pub fn budgets(&self) -> retrograd_plan::Budgets {
        retrograd_plan::Budgets::resolve(
            self.baseline,
            self.server_budgets(),
            (None, None),
            self.config.margin,
        )
    }

    pub fn server_budgets(&self) -> (BudgetRequest, BudgetRequest) {
        (self.config.vram_budget, self.config.ram_budget)
    }

    /// Stable identity of the complete GGUF bytes, computed off the async
    /// executor and reused while the filesystem identity remains unchanged.
    pub async fn model_fingerprint(&self, path: &Path) -> ApiResult<String> {
        let metadata = std::fs::metadata(path)
            .map_err(retrograd_core::Error::from)
            .map_err(ApiError::from)?;
        let identity = (metadata.len(), metadata.modified().ok());
        if let Some((_, fingerprint)) = self
            .model_fingerprints
            .read()
            .recover()
            .get(path)
            .filter(|(cached, _)| *cached == identity)
        {
            return Ok(fingerprint.clone());
        }
        let owned = path.to_path_buf();
        let fingerprint =
            tokio::task::spawn_blocking(move || retrograd_checkpoint::fingerprint_file(&owned))
                .await
                .map_err(|error| {
                    ApiError::internal(format!("model fingerprint task failed: {error}"))
                })?
                .map_err(ApiError::from)?;
        let after = std::fs::metadata(path)
            .map_err(retrograd_core::Error::from)
            .map_err(ApiError::from)?;
        if (after.len(), after.modified().ok()) != identity {
            return Err(ApiError::new(
                ProblemKind::Conflict,
                "model file changed while its content identity was being computed",
            ));
        }
        self.model_fingerprints
            .write()
            .recover()
            .insert(path.to_path_buf(), (identity, fingerprint.clone()));
        Ok(fingerprint)
    }

    /// What the resolver needs to know about this machine beyond its memory
    /// totals.
    ///
    /// The backend is read from the device list this build actually registered,
    /// not from a compile-time feature: `chunked_cross_entropy` is skipped by
    /// default on Metal because two of its nodes fall back to the CPU there, and
    /// a decision like that has to follow the hardware that will run the job. A
    /// run pinned to the CPU reports `cpu` whatever accelerators are present.
    pub fn hardware(&self, device: Device) -> retrograd_plan::HardwareFacts {
        let backend = if device == Device::Cpu {
            retrograd_plan::Backend::Cpu
        } else {
            // The first non-CPU family in the list, which is the one the runtime
            // itself picks (`retro_device_memory` reads the first GPU device).
            self.backends
                .iter()
                .filter(|name| name.as_str() != "cpu")
                .map(|name| retrograd_plan::Backend::from_family(name))
                .find(|backend| *backend != retrograd_plan::Backend::Unknown)
                // Not `Cpu`: the run is not pinned to the CPU, so claiming that
                // backend would hand every rule that keys on one a fact that is
                // wrong. `Unknown` is what an unrecognised accelerator is, and
                // it is the branch the rules treat conservatively.
                .unwrap_or_default()
        };
        retrograd_plan::HardwareFacts {
            backend,
            unified_memory: self.baseline.unified,
            device_total_bytes: self.baseline.device_total,
        }
    }
}
