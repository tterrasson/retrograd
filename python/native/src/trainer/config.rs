//! The `_Trainer` constructor: every keyword argument is validated and
//! resolved here before the Rust `Trainer` is built.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use retrograd::{
    DEFAULT_CE_SEQ_CHUNK, DEFAULT_CHECKPOINT_STRIDE, RolloutAdmission, SharedPrefixFanout,
    TrainConfig, Trainer, TrainableRunConfig,
};

use super::PyTrainer;
use crate::error::python_error;
use crate::parse::{
    parse_checkpoint_dtype, parse_device, parse_generation_kv_dtype, parse_kv_dtype,
    parse_master_weights, parse_scheduler, parse_trainable, resolve_optimizer,
};

#[pymethods]
impl PyTrainer {
    #[new]
    #[pyo3(signature = (
        model_path,
        *,
        n_ctx=128,
        n_batch=128,
        n_ubatch=32,
        n_seq_max=1,
        generation_concurrency=0,
        generation_batch=0,
        fast_generation_context=true,
        generation_kv_dtype="f16",
        kv_dtype="f16",
        threads=0,
        epochs=1,
        learning_rate=1.0e-4,
        weight_decay=0.0,
        max_grad_norm=1.0,
        scheduler="constant",
        warmup_steps=0,
        optimizer="adamw",
        muon=None,
        gefen=None,
        trainable_policy="lora",
        trainable_layers="all",
        trainable_modules=None,
        trainable_norms=false,
        trainable_biases=false,
        trainable_output_head=false,
        chunked_cross_entropy=true,
        chunked_ce_tiles=8,
        chunked_ce_seq_chunk=DEFAULT_CE_SEQ_CHUNK,
        gradient_checkpointing=false,
        checkpoint_every_n_layers=DEFAULT_CHECKPOINT_STRIDE,
        checkpoint_dtype="f32",
        master_weights="auto",
        require_gpu_resident=false,
        shuffle=true,
        shuffle_seed=42,
        max_gpu_duty_cycle=1.0,
        verbose=false,
        device="auto"
    ))]
    #[expect(clippy::too_many_arguments)]
    fn new(
        model_path: String,
        n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_seq_max: u32,
        generation_concurrency: u32,
        generation_batch: u32,
        fast_generation_context: bool,
        generation_kv_dtype: &str,
        kv_dtype: &str,
        threads: u32,
        epochs: u32,
        learning_rate: f32,
        weight_decay: f32,
        max_grad_norm: f32,
        scheduler: &str,
        warmup_steps: u64,
        optimizer: &str,
        muon: Option<&Bound<'_, pyo3::types::PyDict>>,
        gefen: Option<&Bound<'_, pyo3::types::PyDict>>,
        trainable_policy: &str,
        trainable_layers: &str,
        trainable_modules: Option<Vec<String>>,
        trainable_norms: bool,
        trainable_biases: bool,
        trainable_output_head: bool,
        chunked_cross_entropy: bool,
        chunked_ce_tiles: u32,
        chunked_ce_seq_chunk: u32,
        gradient_checkpointing: bool,
        checkpoint_every_n_layers: u32,
        checkpoint_dtype: &str,
        master_weights: &str,
        require_gpu_resident: bool,
        shuffle: bool,
        shuffle_seed: u64,
        max_gpu_duty_cycle: f32,
        verbose: bool,
        device: &str,
    ) -> PyResult<Self> {
        if chunked_ce_tiles == 0 {
            return Err(PyValueError::new_err(
                "chunked_ce_tiles must be greater than zero",
            ));
        }
        if checkpoint_every_n_layers == 0 {
            return Err(PyValueError::new_err(
                "checkpoint_every_n_layers must be greater than zero",
            ));
        }
        // A narrower checkpoint type is invalid when no checkpoints are retained.
        if checkpoint_dtype != "f32" && !gradient_checkpointing {
            return Err(PyValueError::new_err(
                "checkpoint_dtype only applies to retained activation checkpoints; \
                 pass gradient_checkpointing=True or leave it at 'f32'",
            ));
        }
        let generation_kv_dtype = parse_generation_kv_dtype(generation_kv_dtype)?;
        // Without the fast context the sampling cache inherits `kv_dtype`, and a
        // quantized V cache needs the Flash Attention path that context requests.
        if generation_kv_dtype.is_quantized() && !fast_generation_context {
            return Err(PyValueError::new_err(format!(
                "generation_kv_dtype='{}' stores the sampling cache in blocks only Flash \
                 Attention reads; pass fast_generation_context=True or leave it at 'f16'",
                generation_kv_dtype.as_str()
            )));
        }
        if !max_gpu_duty_cycle.is_finite() || max_gpu_duty_cycle <= 0.0 || max_gpu_duty_cycle > 1.0
        {
            return Err(PyValueError::new_err(
                "max_gpu_duty_cycle must be finite and in (0, 1]",
            ));
        }
        let (policy, selector) = parse_trainable(
            trainable_policy,
            trainable_layers,
            trainable_modules.unwrap_or_default(),
            trainable_norms,
            trainable_biases,
            trainable_output_head,
        )?;
        let (chosen_optimizer, optimizer_hyperparameters) = resolve_optimizer(
            optimizer,
            muon,
            gefen,
            learning_rate,
            weight_decay,
            max_grad_norm,
        )?;
        let config = TrainConfig {
            n_ctx,
            n_batch,
            n_ubatch,
            n_seq_max,
            shared_prefix_fanout: SharedPrefixFanout::Auto,
            generation_concurrency,
            rollout_admission: RolloutAdmission::default(),
            generation_batch,
            fast_generation_context,
            generation_kv_dtype,
            kv_dtype: parse_kv_dtype(kv_dtype)?,
            threads,
            epochs,
            learning_rate,
            weight_decay,
            max_grad_norm,
            lr_scheduler: parse_scheduler(scheduler)?,
            warmup_steps,
            trainable: TrainableRunConfig {
                policy,
                selector,
                optimizer: chosen_optimizer,
            },
            // Built by `resolve_optimizer`: the declared rows, with the
            // `muon=`/`gefen=` overrides.
            optimizer_hyperparameters,
            chunked_cross_entropy,
            chunked_ce_tiles,
            chunked_ce_seq_chunk,
            gradient_checkpointing,
            checkpoint_every_n_layers,
            checkpoint_dtype: parse_checkpoint_dtype(checkpoint_dtype)?,
            master_weights: parse_master_weights(master_weights)?,
            require_gpu_resident,
            shuffle_dataset: shuffle,
            shuffle_seed,
            // `1.0` is how C spells "no limit"; the Rust side keeps the
            // disabled state explicit so it never crosses the FFI boundary.
            max_gpu_duty_cycle: (max_gpu_duty_cycle < 1.0).then_some(max_gpu_duty_cycle),
            verbose,
            device: parse_device(device)?,
        };
        // Validate the same batch and context geometry enforced by the TOML API.
        config.validate_geometry().map_err(python_error)?;
        // Resolve which base tensors this run trains against the model's tensor
        // table and declare the set before any graph is built.
        let resolved = if policy.trains_base_weights() {
            let inventory =
                retrograd::tensor_inventory(&model_path, config.device).map_err(python_error)?;
            let set = retrograd::resolve_base(&inventory, policy, &config.trainable.selector)
                .map_err(python_error)?;
            Some((inventory.architecture, set))
        } else {
            None
        };
        let mut inner = Trainer::new(&model_path, config.clone()).map_err(python_error)?;
        let (architecture, trainable) = match resolved {
            Some((architecture, set)) => {
                inner.declare_trainable_set(&set).map_err(python_error)?;
                (Some(architecture), Some(set))
            }
            None => (None, None),
        };
        Ok(Self {
            inner: Some(inner),
            model_path: std::path::PathBuf::from(model_path),
            training: config,
            trainable,
            architecture,
        })
    }
}
