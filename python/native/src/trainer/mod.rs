//! The `_Trainer` binding, one file per responsibility: `config` builds the
//! trainer from the keyword arguments, `adapter` owns the LoRA and trainable
//! bundles and the standalone model export, `checkpoint` the reference anchor
//! and the checkpoint save/resume, `train` the fit and step calls, `infer`
//! tokenization, chat formatting, generation and scoring, `inspect` the
//! read-only reports and the close handle. The class and its shared accessors
//! live here.

pub(crate) mod adapter;
pub(crate) mod checkpoint;
pub(crate) mod config;
pub(crate) mod infer;
pub(crate) mod inspect;
pub(crate) mod train;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use retrograd::{TrainConfig, TrainableSet, Trainer};

#[pyclass(name = "_Trainer", unsendable)]
pub(crate) struct PyTrainer {
    inner: Option<Trainer>,
    /// The file the trainer was opened on; kept because a resume compares the
    /// model's fingerprint and size.
    model_path: std::path::PathBuf,
    training: TrainConfig,
    /// Resolved base set, kept for the `trainable_set` getter. `None` for a LoRA run.
    trainable: Option<TrainableSet>,
    /// Model architecture, read from the same inventory. Used to check standalone export coverage.
    architecture: Option<String>,
}

impl PyTrainer {
    fn trainer(&self) -> PyResult<&Trainer> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("trainer is closed"))
    }

    fn trainer_mut(&mut self) -> PyResult<&mut Trainer> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("trainer is closed"))
    }
}
