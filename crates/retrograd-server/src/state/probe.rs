use std::path::Path;

use retrograd_config::RunConfig;
use retrograd_core::{
    Device, LoraConfig, MemoryReport, ModelCapabilities, ModelInfo, PreflightReport,
    Result as CoreResult, TargetSet,
};
use retrograd_engine::Trainer;

/// Loads a model just far enough to answer a question about it, on the caller's
/// thread.
///
/// A trait rather than a direct call because a `Trainer` needs a real GGUF and
/// several seconds, and the HTTP surface has to be testable without either. The
/// fake lives in the tests.
pub trait ModelProbe: Send + Sync {
    /// Builds the training graph for a throwaway adapter and returns the
    /// runtime's versioned, machine-readable preflight report.
    fn preflight(
        &self,
        model: &Path,
        device: Device,
        targets: TargetSet,
        profile_fingerprint: String,
    ) -> CoreResult<PreflightReport>;

    /// Exact candidate preflight used by planning. Test probes can reuse their
    /// request-oriented implementation; production overrides this to preserve
    /// every graph-changing training option.
    fn preflight_config(
        &self,
        model: &Path,
        config: &RunConfig,
        profile_fingerprint: String,
    ) -> CoreResult<PreflightReport> {
        self.preflight(
            model,
            config.training.device,
            config
                .lora
                .as_ref()
                .map_or(TargetSet::Auto, |lora| lora.config.targets.clone()),
            profile_fingerprint,
        )
    }

    /// Reads the model's geometry without building a context.
    fn geometry(&self, model: &Path, device: Device) -> CoreResult<ModelInfo>;

    /// Reads the model's per-tensor table, without allocating a weight.
    /// `None` when the probe cannot open a GGUF.
    fn tensor_inventory(
        &self,
        _model: &Path,
        _device: Device,
    ) -> CoreResult<Option<retrograd_core::TensorInventory>> {
        Ok(None)
    }

    /// Structured model/device capabilities. Synthetic probes may keep the
    /// conservative default; production never parses the human report.
    fn model_capabilities(&self, _model: &Path, _device: Device) -> CoreResult<ModelCapabilities> {
        Ok(ModelCapabilities::default())
    }

    /// Builds the candidate configuration for real and reports what it cost,
    /// phase 4 of the resolver.
    ///
    /// This is the expensive one: it loads the model, creates the adapter and
    /// reserves the optimizer graph, i.e. everything a run does before its first
    /// step. That is the point - the numbers analysis cannot predict are exactly
    /// the ones only an allocation produces.
    fn measure(&self, model: &Path, config: &RunConfig) -> CoreResult<MemoryReport>;

    /// Optional disposable optimizer benchmark. Test and remote probes that
    /// cannot execute packed graphs keep the analytical choice. A geometry the
    /// benchmark refuses is a sample with a `failure`; `Err` is the probe's own.
    fn benchmark_packing(
        &self,
        _model: &Path,
        _config: &RunConfig,
        _shape: retrograd_plan::packing_tuning::PackingShape,
    ) -> CoreResult<Option<retrograd_plan::packing_tuning::PackingMeasurement>> {
        Ok(None)
    }

    /// Real per-example token lengths of `path`, using `model`'s own
    /// tokenizer and chat template rather than the character heuristic.
    /// Host-only: never touches a device.
    fn tokenize_lengths(
        &self,
        model: &Path,
        path: &Path,
        format: crate::datasets::UploadFormat,
    ) -> CoreResult<Vec<u32>>;
}

/// A trainer with the trainable half declared: the parameter filter reads the
/// base set at graph build. Shared by the two graph-building probes below.
fn trainer_for(model: &Path, config: &RunConfig) -> CoreResult<Trainer> {
    let mut trainer = Trainer::new(model, config.training.clone())?;
    if config.training.trainable.policy.trains_base_weights() {
        let inventory = retrograd_engine::tensor_inventory(model, config.training.device)?;
        let set = retrograd_core::resolve_base(
            &inventory,
            config.training.trainable.policy,
            &config.training.trainable.selector,
        )?;
        trainer.declare_trainable_set(&set)?;
    }
    if let Some(lora) = &config.lora {
        trainer.create_lora(&lora.config)?;
    }
    Ok(trainer)
}

/// The real probe: what the `retrograd preflight` CLI command does.
pub struct EngineProbe;

impl ModelProbe for EngineProbe {
    fn benchmark_packing(
        &self,
        model: &Path,
        config: &RunConfig,
        shape: retrograd_plan::packing_tuning::PackingShape,
    ) -> CoreResult<Option<retrograd_plan::packing_tuning::PackingMeasurement>> {
        use retrograd_plan::packing_tuning::PackingMeasurement;
        use retrograd_training::packing_benchmark::{PackingBenchmark, benchmark};

        let Some(lora) = config.lora.as_ref() else {
            // The packing benchmark trains an adapter to time it. A run with
            // none is not planned here at all, so this is unreachable rather
            // than unsupported - and an empty measurement is the answer that
            // does not invent one.
            return Ok(None);
        };
        let sample = match benchmark(
            model,
            &config.training,
            &lora.config,
            shape.prompt_tokens,
            shape.completion_tokens,
            shape.group_size,
        )? {
            PackingBenchmark::Measured { seconds, memory } => PackingMeasurement {
                seconds,
                device_bytes: memory.device_bytes,
                failure: None,
            },
            PackingBenchmark::Refused(reason) => PackingMeasurement {
                seconds: Vec::new(),
                device_bytes: 0,
                failure: Some(reason),
            },
        };
        Ok(Some(sample))
    }

    fn preflight(
        &self,
        model: &Path,
        device: Device,
        targets: TargetSet,
        profile_fingerprint: String,
    ) -> CoreResult<PreflightReport> {
        let mut trainer = Trainer::new(
            model,
            retrograd_core::TrainConfig {
                device,
                ..Default::default()
            },
        )?;
        // The backward graph is defined by the trainable parameters, so the
        // preflight needs a (throwaway) LoRA adapter.
        let mut lora = LoraConfig::auto(2, 4.0);
        lora.targets = targets;
        trainer.create_lora(&lora)?;
        trainer.structured_preflight(profile_fingerprint)
    }

    fn geometry(&self, model: &Path, device: Device) -> CoreResult<ModelInfo> {
        retrograd_engine::model_info(model, device)
    }

    fn tensor_inventory(
        &self,
        model: &Path,
        device: Device,
    ) -> CoreResult<Option<retrograd_core::TensorInventory>> {
        retrograd_engine::tensor_inventory(model, device).map(Some)
    }

    fn model_capabilities(&self, model: &Path, device: Device) -> CoreResult<ModelCapabilities> {
        let mut trainer = Trainer::new(
            model,
            retrograd_core::TrainConfig {
                device,
                ..Default::default()
            },
        )?;
        trainer.model_capabilities()
    }

    fn preflight_config(
        &self,
        model: &Path,
        config: &RunConfig,
        profile_fingerprint: String,
    ) -> CoreResult<PreflightReport> {
        let mut trainer = trainer_for(model, config)?;
        trainer.structured_preflight(profile_fingerprint)
    }

    fn measure(&self, model: &Path, config: &RunConfig) -> CoreResult<MemoryReport> {
        let mut trainer = trainer_for(model, config)?;
        trainer.prepare_optimizer()?;
        // The compute buffers only exist once the backward graph has been
        // reserved, and the preflight is what reserves it. Reading the report
        // before this call would measure a run that has not allocated the
        // activations yet, and report them as free.
        trainer.train_preflight()?;
        trainer.memory_report()
    }

    fn tokenize_lengths(
        &self,
        model: &Path,
        path: &Path,
        format: crate::datasets::UploadFormat,
    ) -> CoreResult<Vec<u32>> {
        // CPU: the tokenizer and the chat template do not depend on where the
        // weights end up, and loading straight to the device this call
        // happens to run on would reserve VRAM for no reason.
        let trainer = Trainer::new(
            model,
            retrograd_core::TrainConfig {
                device: Device::Cpu,
                ..Default::default()
            },
        )?;
        crate::datasets::measured_lengths(&trainer, path, format)
    }
}
