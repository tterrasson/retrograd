//! Run orchestration, above `retrograd-training` and below every frontend.
//!
//! This crate owns what a run *is*: load the model, create or restore the
//! adapter, wire the metrics bus, drive the algorithm, evaluate and checkpoint
//! on the schedule, and save the adapter. It owns none of how a run is *shown*:
//! progress is exposed as events on [`RunObserver`], so the terminal and the
//! HTTP server observe the same run.
//!
//! The frontend keeps: argument or request parsing, rendering, and the final
//! summary line. Nothing else.

#[cfg(feature = "agent")]
mod agent;
#[cfg(feature = "agent")]
pub use agent::evaluate_judge;
mod algorithm;
#[cfg(feature = "agent")]
mod collect;
#[cfg(feature = "agent")]
pub use collect::{CollectOptions, CollectOutcome, collect};
mod control;
mod controller;
mod decision;
#[cfg(feature = "agent")]
mod interrupt;
mod observe;
mod observer;
mod resume;
mod signature;

use std::time::Instant;

use retrograd_config::{Algorithm, OutputKind, RunConfig};
use retrograd_core::{Error, MemoryReport, Result, TrainMetrics};
use retrograd_engine::Trainer;
use retrograd_memory::{self as memory, MemoryTracker};
use retrograd_metrics::{MetricEvent, MetricsBus, MetricsSink, TensorBoardSink, WandbExportSink};

pub use control::{
    AdHocEvaluation, ControlPoint, Flow, FreeRunning, GenerationOutput, GenerationRequest,
    RunControl, RunControls, TrainerTask,
};
pub use controller::{EvalDirection, RunController};
pub use observer::{
    EvalOutcome, EvaluationReport, LoopPlan, RolloutEpoch, RunObserver, SftEpoch, SftStep,
    SilentObserver,
};
pub use resume::{apply_resume_override, latest_checkpoint};
pub use signature::{
    checked_total_steps, dataset_fingerprint, metadata, model_bytes, prompts_dataset,
    scheduler_name, trajectory_signature,
};

/// The trainer, moved out for the duration of an algorithm that owns it.
///
/// Every synchronous algorithm borrows it; the agentic loop hands it to a
/// policy actor and hands it back, which is the one case the `Option` exists
/// for. `as_mut` panics rather than returning an error because the borrow-only
/// path never empties the slot.
struct TrainerSlot(Option<Trainer>);

impl TrainerSlot {
    fn as_mut(&mut self) -> &mut Trainer {
        self.0
            .as_mut()
            .expect("the trainer is only moved out by the agentic algorithm, which puts it back")
    }

    #[cfg(feature = "agent")]
    fn take(&mut self) -> Trainer {
        self.0
            .take()
            .expect("the trainer is taken exactly once, by the algorithm that owns it")
    }

    #[cfg(feature = "agent")]
    fn restore(&mut self, trainer: Option<Trainer>) {
        self.0 = trainer;
    }
}

/// What a finished run leaves behind for the frontend to report.
#[derive(Clone, Copy, Debug)]
pub struct RunOutcome {
    pub metrics: TrainMetrics,
    /// The run stopped because evaluation patience ran out, not because it
    /// reached its last iteration.
    pub early_stopped: bool,
}

/// Runs `config` to completion, reporting progress to `observer`.
///
/// The frontend prints its own header before the call and its own summary
/// after it. Nothing interrupts the run and its metrics go where the
/// configuration says.
pub fn execute(config: &RunConfig, observer: &mut dyn RunObserver) -> Result<RunOutcome> {
    execute_controlled(config, observer, &mut FreeRunning, Vec::new())
}

/// [`execute`], plus the two seams a control plane needs.
///
/// `control` is polled at every progress callback - the only safe interruption
/// point - and may pause, stop, or adjust the schedule. `sinks` are added to
/// the metrics bus alongside the ones the configuration declares, so a server can
/// watch the same values TensorBoard receives without the run knowing it exists.
pub fn execute_controlled(
    config: &RunConfig,
    observer: &mut dyn RunObserver,
    control: &mut dyn RunControl,
    sinks: Vec<Box<dyn MetricsSink>>,
) -> Result<RunOutcome> {
    let span = tracing::info_span!(target: "retrograd::run", "run");
    let _entered = span.enter();
    // Keep the document usable by bench, but reject an unsupported training
    // schedule before opening the model or creating any run outputs.
    if config.evaluation.is_some()
        && let Algorithm::Distill(distill) = &config.algorithm
        && distill.mode.offline().is_some()
    {
        return Err(Error::config(
            "[evaluation] is unsupported for distill.mode = 'topk_offline'. \
             Use `bench` to measure divergence from the teacher.",
        ));
    }
    let verbose = config.training.verbose;
    let started = Instant::now();
    let mut tracker = MemoryTracker::new();

    observer.model_load_started();
    let mut trainer = Trainer::new(&config.model, config.training.clone()).inspect_err(|_| {
        observer.model_load_failed();
    })?;
    observer.model_load_finished(started.elapsed());
    if let Some(line) = tracker.phase("model + context") {
        observer.info(&line);
    }

    // Which base tensors this run trains, resolved against the model's own
    // tensor table before the runtime is told anything. Declared first: the
    // parameter filter reads it at graph build, and the trainable signature a
    // resume compares comes from it rather than from the marked set, which does
    // not exist yet.
    if config.training.trainable.policy.trains_base_weights() {
        let inventory = retrograd_engine::tensor_inventory(&config.model, config.training.device)?;
        let set = retrograd_core::resolve_base(
            &inventory,
            config.training.trainable.policy,
            &config.training.trainable.selector,
        )?;
        observer.info(&trainable_selection_line(&set));
        trainer.declare_trainable_set(&set)?;
        // Checked now, not in save_output: this branch has the model's
        // architecture, and `[output]` alone cannot validate it.
        check_model_export(config, &inventory.architecture)?;
    }

    // The fixed reference, before anything reads one: an anchor that cannot
    // stand in (another tokenizer, a missing path) fails here, not an hour
    // into the run.
    if let Some(reference) = &config.reference {
        observer.info(&format!("fixed reference: {}", reference.model.display()));
        trainer.attach_reference(&reference.model, &config.training, reference.n_ctx)?;
        if let Some(line) = tracker.phase("reference model") {
            observer.info(&line);
        }
    }

    // A resume owns what it restores: the checkpoint brings back the adapter,
    // the trained base tensors, or both, together with the optimizer state,
    // once the dataset it was taken on has been validated.
    let resume_from = config
        .checkpoint
        .as_ref()
        .and_then(|checkpoint| checkpoint.resume_from.as_ref());
    let init_adapter = config
        .lora
        .as_ref()
        .and_then(|lora| lora.init_adapter.as_ref());
    match (resume_from, init_adapter, &config.lora) {
        (Some(path), _, _) => observer.info(&format!("resuming checkpoint: {}", path.display())),
        (None, Some(path), _) => {
            observer.info(&format!("resuming adapter: {}", path.display()));
            trainer.load_lora(path)?;
        }
        (None, None, Some(lora)) => trainer.create_lora(&lora.config)?,
        // A policy that trains base tensors and no adapter. Nothing to create:
        // the parameters are already in the model.
        (None, None, None) => {}
    }
    if config.lora.is_some()
        && let Some(line) = tracker.phase("lora adapter")
    {
        observer.info(&line);
    }
    // Report after the adapter exists: lora_dtype and optimizer_f16 describe
    // the effective training state, not their pre-LoRA defaults.
    observer.info(&memory_breakdown_line(&trainer.memory_report()?));
    if verbose {
        observer.diagnostic("backend", &trainer.backend_report()?);
    }
    if verbose && resume_from.is_none() {
        if config.lora.is_some() {
            observer.diagnostic("before training", &trainer.describe_lora()?);
        }
        observer.diagnostic("preflight", &trainer.train_preflight()?);
    }

    let metadata = signature::metadata(config);
    let mut bus = MetricsBus::new();
    if let Some(path) = &config.metrics.tensorboard_dir {
        bus.add(TensorBoardSink::new(path)?);
    }
    if let Some(path) = &config.metrics.wandb_export_dir {
        bus.add(WandbExportSink::new(path, &metadata)?);
    }
    for sink in sinks {
        bus.add_boxed(sink);
    }
    bus.emit(&MetricEvent::RunStarted { metadata })?;
    let mut controller = RunController::new(config)?;
    let mut trainer = TrainerSlot(Some(trainer));
    let mut decision_export = None;
    let result = {
        let mut ctx = algorithm::Context {
            config,
            bus: &mut bus,
            controller: &mut controller,
            memory: &mut tracker,
            observer,
            control,
        };
        match &config.algorithm {
            Algorithm::Sft(sft) => algorithm::run_sft(trainer.as_mut(), sft, &mut ctx),
            Algorithm::Ppo(ppo) => algorithm::run_ppo(trainer.as_mut(), ppo, &mut ctx),
            Algorithm::Grpo(grpo) => algorithm::run_grpo(trainer.as_mut(), grpo, &mut ctx),
            Algorithm::Distill(distill) => {
                algorithm::run_distill(trainer.as_mut(), distill, &mut ctx)
            }
            Algorithm::Preference(preference) => {
                algorithm::run_preference(trainer.as_mut(), preference, &mut ctx)
            }
            Algorithm::Decision(config) => {
                decision::run_decision(trainer.as_mut(), config, &mut ctx).map(
                    |(metrics, export)| {
                        decision_export = Some(export);
                        metrics
                    },
                )
            }
            // The agentic loop owns the trainer while it runs - the policy actor
            // holds it on its own task - so it is handed over and handed back
            // rather than borrowed.
            #[cfg(feature = "agent")]
            Algorithm::AgentGrpo(config) => {
                let outcome = agent::run_agent_grpo(trainer.take(), config, &mut ctx);
                trainer.restore(outcome.trainer);
                outcome.result
            }
            // The section still parses without the feature, so the answer is
            // "this build cannot run it" rather than "unknown field".
            #[cfg(not(feature = "agent"))]
            Algorithm::AgentGrpo(_) => Err(Error::config(
                "run.algorithm = 'agent_grpo' needs the agentic loop, which is not compiled \
                 into this binary: rebuild with `--features agent`",
            )),
        }
    };
    let metrics = match result {
        Ok(metrics) => metrics,
        Err(error) => {
            let _ = bus.emit(&MetricEvent::RunFailed {
                message: error.to_string(),
            });
            return Err(error);
        }
    };
    // Only an agentic run can come back without its trainer, and only when the
    // policy actor died holding it. There is then no adapter to save, and
    // saying so beats panicking on the slot.
    let mut trainer = trainer.0.ok_or_else(|| {
        Error::runtime("the policy actor failed before returning the trainer: nothing to save")
    })?;
    bus.emit(&MetricEvent::RunFinished {
        global_step: metrics.global_step,
    })?;
    if controller.early_stopped() {
        observer.info("early stopping: patience exhausted");
    }
    if verbose && config.lora.is_some() {
        observer.diagnostic("after training", &trainer.describe_lora()?);
    }
    if let Some(summary) = tracker.summary() {
        observer.diagnostic("memory", &summary);
    }
    save_output(&mut trainer, config, observer)?;
    if let Some(export) = &decision_export {
        export.write(config, observer)?;
    }
    Ok(RunOutcome {
        metrics,
        early_stopped: controller.early_stopped(),
    })
}

/// Writes what the run produced, in the shape `[output].kind` names.
///
/// The kind is not a rendering choice: an adapter GGUF and a trainable bundle
/// are different files that different loaders read, and the configuration has
/// already refused every pairing that would lose half of what a run trained.
fn save_output(
    trainer: &mut Trainer,
    config: &RunConfig,
    observer: &mut dyn RunObserver,
) -> Result<()> {
    match config.output.kind {
        OutputKind::Adapter => trainer.save_lora(&config.output.path)?,
        OutputKind::Trainable => {
            trainer.save_trainable(&config.output.path)?;
            // A hybrid run's bundle is the base half; its adapter is written
            // beside it, under the name the bundle's own path implies, because
            // one file cannot be loaded by both loaders.
            if config.lora.is_some() {
                let adapter = trainable_adapter_sibling(&config.output.path);
                trainer.save_lora(&adapter)?;
                observer.info(&format!("adapter written to {}", adapter.display()));
            }
        }
        OutputKind::Model => trainer.save_model(&config.output.path)?,
    }
    Ok(())
}

/// Refuses a `model` export before training starts: the architecture must be
/// covered by a round-trip test here, and the output filesystem must hold a
/// file the size of the model.
fn check_model_export(config: &RunConfig, architecture: &str) -> Result<()> {
    if config.output.kind != OutputKind::Model {
        return Ok(());
    }
    if !retrograd_core::architecture_exports_model(architecture) {
        let known: Vec<&str> = retrograd_core::model_export_architectures().collect();
        return Err(Error::config(format!(
            "output.kind = 'model' is not available for architecture '{architecture}': a \
             standalone GGUF is published only where writing one and loading it back is \
             covered here, which is [{}] today. Use 'trainable' for the bundle",
            known.join(", ")
        )));
    }
    let required = model_bytes(&config.model);
    let free = retrograd_checkpoint::free_space(&config.output.path)?;
    if free < required {
        return Err(Error::checkpoint(format!(
            "output.kind = 'model' writes {required} bytes to {} and its filesystem has \
             {free} free: a model export is the size of the model it was loaded from",
            config.output.path.display()
        )));
    }
    Ok(())
}

/// Where a composite export writes its adapter, given the bundle's path.
///
/// Public so readers and tests derive the same name the writer uses.
pub fn trainable_adapter_sibling(bundle: &std::path::Path) -> std::path::PathBuf {
    bundle.with_extension("adapter.gguf")
}

/// One line naming what a base-weight policy resolved to, including the
/// tensors it deliberately left out.
///
/// The exclusions are the half a user cannot infer: `full` means every
/// *supported* eligible tensor, and a run that silently froze the output head
/// looks exactly like one that trained it.
fn trainable_selection_line(set: &retrograd_core::TrainableSet) -> String {
    let mut line = format!(
        "trainable: {} ({} tensors, {} parameters)",
        set.policy,
        set.entries.len(),
        set.n_parameters()
    );
    if !set.exclusions.is_empty() {
        let named: Vec<String> = set
            .exclusions
            .iter()
            .take(4)
            .map(|exclusion| format!("{} ({})", exclusion.name, exclusion.reason))
            .collect();
        line.push_str(&format!("; excluded: {}", named.join(", ")));
        if set.exclusions.len() > named.len() {
            line.push_str(&format!(" and {} more", set.exclusions.len() - named.len()));
        }
    }
    line
}

/// One-line memory breakdown: the static allocations known before training
/// (weights, KV caches, LoRA state) and the device/host totals. Always emitted,
/// not only on `--verbose` runs, so every run says where memory goes.
///
/// Compute buffers are omitted: they are transient and read zero before the
/// preflight graph is reserved, which is where this line is printed.
pub fn memory_breakdown_line(report: &MemoryReport) -> String {
    let bytes = memory::format_bytes;
    let mut parts = vec![
        format!("model {}", bytes(report.model_weight_bytes)),
        format!("optim KV {}", bytes(report.optimizer_kv_bytes)),
    ];
    if report.has_generation_context {
        parts.push(format!("gen KV {}", bytes(report.generation_kv_bytes)));
    }
    parts.push(format!(
        "trainable+optim {}",
        bytes(report.trainable_total_bytes())
    ));
    parts.push(format!(
        "\u{2192} device {} / host {}",
        bytes(report.device_bytes),
        bytes(report.host_bytes)
    ));
    format!("memory: {}", parts.join(", "))
}

#[cfg(test)]
mod tests_support {
    use std::fs;
    use std::path::{Path, PathBuf};

    /// A scratch directory removed when the returned guard drops.
    pub fn temp_path(label: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::Builder::new()
            .prefix(&format!("retrograd-run-{label}-"))
            .tempdir()
            .expect("create the scratch directory");
        let path = dir.path().to_path_buf();
        (dir, path)
    }

    #[test]
    fn offline_distillation_refuses_evaluation_before_model_load() {
        let (_tmp, root) = temp_path("offline-evaluation");
        let path = root.join("run.toml");
        fs::write(
            &path,
            r#"
[run]
algorithm = "distill"
[model]
path = "missing.gguf"
[output]
path = "out.gguf"
[lora]
[distill]
mode = "topk_offline"
teacher_path = "teacher.gguf"
data = "corpus.jsonl"
sidecar = "corpus.topk"
[evaluation]
data = "eval.jsonl"
every_iterations = 1
"#,
        )
        .unwrap();
        let config = retrograd_config::load(path).unwrap();
        let error = super::execute(&config, &mut super::SilentObserver)
            .err()
            .unwrap();
        assert!(error.to_string().contains("[evaluation]"), "{error}");
        assert!(error.to_string().contains("topk_offline"), "{error}");
    }

    pub fn write_sft_config(root: &Path) -> PathBuf {
        fs::create_dir_all(root).unwrap();
        let config = root.join("run.toml");
        fs::write(
            &config,
            "[run]\nalgorithm='sft'\n[model]\npath='model.gguf'\n[output]\npath='out.gguf'\n[lora]\n[sft]\ndata='data.txt'\n",
        )
        .unwrap();
        config
    }
}
