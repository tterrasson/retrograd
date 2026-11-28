//! Checkpoints and the reference anchor: the trajectory fingerprint and the
//! dataset record a resume compares, the footprint, save/resume, and the
//! frozen reference model.

use pyo3::prelude::*;

use retrograd::dataset::PreparedDataset;
use retrograd::{
    CheckpointMetadata, CheckpointProgress, DatasetRecord, GenerationKvDtype, LrScheduler,
    TrainConfig, checkpoint,
};

use super::PyTrainer;
use crate::dataset::PyPreparedDataset;
use crate::error::python_error;
use crate::tuples::ResumeTuple;

/// Fingerprint of everything in a Python run that can change the continued
/// trajectory; a resume compares it. It is its own namespace (not the
/// document frontend's `trajectory-v1`, which pins the algorithm section that
/// has no Python equivalent), and the caller's own algorithm settings are
/// appended as an opaque string.
fn python_trajectory_signature(config: &TrainConfig, algorithm: &str, extra: &str) -> String {
    // The distribution the rollouts are drawn from, like `fast_generation`.
    // Empty at the default, so existing signatures stay put.
    let generation_kv = match config.generation_kv_dtype {
        GenerationKvDtype::F16 => String::new(),
        dtype => format!("|generation_kv_dtype={}", dtype.as_str()),
    };
    let descriptor = format!(
        "trajectory-py-v1|n_ctx={}|n_batch={}|n_ubatch={}|n_seq_max={}|\
         generation_concurrency={}|fast_generation={}{generation_kv}|kv_dtype={:?}|\
         gradient_checkpointing={}|checkpoint_every_n_layers={}|checkpoint_dtype={:?}|\
         master_weights={}|threads={}|epochs={}|lr={:08x}|wd={:08x}|max_grad_norm={:08x}|scheduler={}|\
         warmup={}|device={:?}|algorithm={algorithm}|extra={extra}",
        config.n_ctx,
        config.n_batch,
        config.n_ubatch,
        config.n_seq_max,
        config.generation_concurrency,
        config.fast_generation_context,
        config.kv_dtype,
        config.gradient_checkpointing,
        config.checkpoint_every_n_layers,
        config.checkpoint_dtype,
        config.master_weights,
        config.threads,
        config.epochs,
        config.learning_rate.to_bits(),
        config.weight_decay.to_bits(),
        config.max_grad_norm.to_bits(),
        match config.lr_scheduler {
            LrScheduler::Constant => "constant",
            LrScheduler::Linear => "linear",
            LrScheduler::Cosine => "cosine",
        },
        config.warmup_steps,
        config.device,
    );
    checkpoint::fingerprint(descriptor.as_bytes())
}

/// The dataset identity a checkpoint records: over the prepared rows,
/// so a different tokenization or label mask is a different dataset.
fn dataset_record(dataset: &PreparedDataset, path: &str) -> DatasetRecord {
    DatasetRecord {
        version: checkpoint::FORMAT_VERSION,
        path: path.to_string(),
        fingerprint: retrograd::run::dataset_fingerprint(&dataset.tokens, &dataset.labels),
        examples: dataset.examples as u64,
        row_width: dataset.n_ctx as u64,
        format: "prepared".into(),
        permutation: Vec::new(),
        cursor: 0,
    }
}

#[pymethods]
impl PyTrainer {
    /// Loads the frozen model this run's reference term scores against.
    /// `n_ctx` overrides the training width for the anchor alone.
    #[pyo3(signature = (reference_path, *, n_ctx=None))]
    fn attach_reference(&mut self, reference_path: String, n_ctx: Option<u32>) -> PyResult<()> {
        let training = self.training.clone();
        self.trainer_mut()?
            .attach_reference(reference_path, &training, n_ctx)
            .map_err(python_error)
    }

    #[getter]
    fn reference_path(&self) -> PyResult<Option<String>> {
        Ok(self
            .trainer()?
            .reference_path()
            .map(|path| path.display().to_string()))
    }

    /// Adapter, trainable bundle and optimizer state size of one checkpoint.
    fn checkpoint_footprint(&mut self) -> PyResult<(u64, u64, u64)> {
        let footprint = self
            .trainer_mut()?
            .checkpoint_footprint()
            .map_err(python_error)?;
        Ok((
            footprint.adapter_bytes,
            footprint.trainable_bytes,
            footprint.optimizer_state_bytes,
        ))
    }

    /// Writes a complete training checkpoint into `directory`.
    ///
    /// The caller supplies the dataset, the stopping point and the algorithm;
    /// everything else is read from the live runtime.
    #[pyo3(signature = (
        directory,
        dataset,
        *,
        checkpoint_id,
        algorithm,
        global_step,
        epoch,
        cursor=0,
        dataset_path="",
        trajectory_extra="",
        phase="train",
        resume_boundary="epoch",
        seeds=None
    ))]
    #[expect(clippy::too_many_arguments)]
    fn save_checkpoint(
        &mut self,
        directory: String,
        dataset: &PyPreparedDataset,
        checkpoint_id: &str,
        algorithm: &str,
        global_step: u64,
        epoch: u64,
        cursor: u64,
        dataset_path: &str,
        trajectory_extra: &str,
        phase: &str,
        resume_boundary: &str,
        seeds: Option<std::collections::BTreeMap<String, u64>>,
    ) -> PyResult<()> {
        let metadata = CheckpointMetadata {
            checkpoint_id: checkpoint_id.to_string(),
            algorithm: algorithm.to_string(),
            trajectory_signature: python_trajectory_signature(
                &self.training,
                algorithm,
                trajectory_extra,
            ),
            resume_boundary: resume_boundary.to_string(),
            scheduler_kind: retrograd::run::scheduler_name(self.training.lr_scheduler).to_string(),
            warmup_steps: self.training.warmup_steps,
            progress: CheckpointProgress {
                version: checkpoint::FORMAT_VERSION,
                epoch,
                global_step,
                cursor,
                algorithm: algorithm.to_string(),
                phase: phase.to_string(),
                best_eval: None,
                stale_evaluations: 0,
                kl_multiplier: None,
            },
            dataset: dataset_record(&dataset.inner, dataset_path),
            seeds: seeds.unwrap_or_default(),
            // The Python driver writes its own files beside the checkpoint.
            artifacts: std::collections::BTreeMap::new(),
            model_path: self.model_path.clone(),
        };
        self.trainer_mut()?
            .save_checkpoint(&directory, &metadata)
            .map_err(python_error)
    }

    /// Restores a checkpoint from `directory`, refusing one that does not
    /// match this run.
    ///
    /// Returns `(global_step, epoch, cursor, seeds, adapter, trainable,
    /// had_optimizer_graph, restored_optimizer_slots)`.
    #[pyo3(signature = (
        directory,
        dataset,
        *,
        algorithm,
        dataset_path="",
        trajectory_extra="",
        total_steps=None
    ))]
    fn load_checkpoint(
        &mut self,
        directory: String,
        dataset: &PyPreparedDataset,
        algorithm: &str,
        dataset_path: &str,
        trajectory_extra: &str,
        total_steps: Option<u64>,
    ) -> PyResult<ResumeTuple> {
        let training = self.training.clone();
        let model_path = self.model_path.clone();
        let record = dataset_record(&dataset.inner, dataset_path);
        let trajectory_signature =
            python_trajectory_signature(&training, algorithm, trajectory_extra);
        let scheduler_kind = retrograd::run::scheduler_name(training.lr_scheduler).to_string();
        let model_fingerprint =
            checkpoint::fingerprint_file_cached(&model_path).map_err(python_error)?;
        let trainer = self.trainer_mut()?;
        let hyperparameters = trainer.optimizer_hyperparameters().map_err(python_error)?;
        // Every field is read from the live runtime, not from caller
        // arguments.
        let expected = checkpoint::Compatibility {
            model_signature: trainer.model_signature().map_err(python_error)?,
            model_bytes: retrograd::run::model_bytes(&model_path),
            model_fingerprint,
            reference_fingerprint: trainer.reference_fingerprint().map_err(python_error)?,
            algorithm: algorithm.to_string(),
            trajectory_signature,
            dataset_fingerprint: record.fingerprint.clone(),
            scheduler_kind,
            learning_rate: training.learning_rate,
            warmup_steps: training.warmup_steps,
            total_steps,
            optimizer_kind: hyperparameters.optimizer().to_string(),
            optimizer_layout_version: hyperparameters.optimizer().layout_version(),
            optimizer_hyperparameters: hyperparameters.lines(),
            weight_decay: training.weight_decay,
            max_grad_norm: training.max_grad_norm,
            trainable_policy: trainer.trainable_policy().as_str().to_string(),
            trainable_signature: trainer.trainable_signature().map_err(python_error)?,
        };
        let info = trainer
            .load_checkpoint(&directory, &expected)
            .map_err(python_error)?;
        Ok((
            info.progress.global_step,
            info.progress.epoch,
            info.progress.cursor,
            info.seeds.into_iter().collect(),
            info.adapter.map(|path| path.display().to_string()),
            info.trainable.map(|path| path.display().to_string()),
            info.had_optimizer_graph,
            info.restored_optimizer_slots,
        ))
    }
}
