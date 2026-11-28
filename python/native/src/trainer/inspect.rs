//! Read-only inspection of the loaded model and the run handle: the geometry
//! getters, the LoRA and backend reports, the training preflight, and closing
//! the trainer.

use pyo3::prelude::*;

use super::PyTrainer;
use crate::error::python_error;

#[pymethods]
impl PyTrainer {
    #[getter]
    fn context_size(&self) -> PyResult<usize> {
        self.trainer()?.context_size().map_err(python_error)
    }

    #[getter]
    fn eos_token(&self) -> PyResult<i32> {
        self.trainer()?.eos_token().map_err(python_error)
    }

    #[getter]
    fn hidden_size(&self) -> PyResult<usize> {
        self.trainer()?.hidden_size().map_err(python_error)
    }

    fn describe_lora(&self) -> PyResult<String> {
        self.trainer()?.describe_lora().map_err(python_error)
    }

    fn backend_report(&self) -> PyResult<String> {
        self.trainer()?.backend_report().map_err(python_error)
    }

    fn capability_report(&self) -> PyResult<String> {
        self.trainer()?.capability_report().map_err(python_error)
    }

    fn preflight(&mut self) -> PyResult<String> {
        self.trainer_mut()?.train_preflight().map_err(python_error)
    }

    fn close(&mut self) {
        self.inner = None;
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_none()
    }
}
