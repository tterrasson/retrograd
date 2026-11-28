//! Adapters and exports: the LoRA lifecycle, the resolved trainable set, the
//! trainable bundles and the standalone model GGUF.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use retrograd::{LoraConfig, TargetSet};

use super::PyTrainer;
use crate::error::python_error;
use crate::tuples::TrainableSetTuple;

/// Whether a standalone model GGUF may be written for `architecture`.
///
/// `None` is the LoRA case: no inventory was read and the runtime refuses the
/// export for its own reason.
pub(crate) fn check_model_export(architecture: Option<&str>) -> std::result::Result<(), String> {
    let Some(architecture) = architecture else {
        return Ok(());
    };
    if retrograd::architecture_exports_model(architecture) {
        return Ok(());
    }
    let known: Vec<&str> = retrograd::model_export_architectures().collect();
    Err(format!(
        "a standalone model export is not available for architecture '{architecture}': \
         it is covered for [{}] today. Save the trainable bundle instead",
        known.join(", ")
    ))
}

#[pymethods]
impl PyTrainer {
    #[pyo3(signature = (*, rank=8, alpha=16.0, dropout=0.0, seed=42, targets=None, dtype="f16"))]
    fn create_lora(
        &mut self,
        rank: u32,
        alpha: f32,
        dropout: f32,
        seed: u32,
        targets: Option<Vec<String>>,
        dtype: &str,
    ) -> PyResult<()> {
        let targets = match targets {
            None => TargetSet::Auto,
            Some(patterns) => TargetSet::Patterns(patterns),
        };
        self.trainer_mut()?
            .create_lora(&LoraConfig {
                rank,
                alpha,
                dropout,
                seed,
                targets,
                dtype: match dtype.to_ascii_lowercase().as_str() {
                    "f32" => retrograd::LoraDtype::F32,
                    "f16" => retrograd::LoraDtype::F16,
                    _ => return Err(PyValueError::new_err("dtype must be f32 or f16")),
                },
            })
            .map_err(python_error)
    }

    fn load_lora(&mut self, adapter_path: String) -> PyResult<()> {
        self.trainer_mut()?
            .load_lora(adapter_path)
            .map_err(python_error)
    }

    fn save_lora(&mut self, adapter_path: String) -> PyResult<()> {
        self.trainer_mut()?
            .save_lora(adapter_path)
            .map_err(python_error)
    }

    /// What the base-weight policy resolved to, or `None` for a LoRA run.
    #[getter]
    fn trainable_set(&self) -> Option<TrainableSetTuple> {
        let set = self.trainable.as_ref()?;
        let entries = set
            .entries
            .iter()
            .map(|entry| {
                (
                    entry.name.clone(),
                    entry.role.as_str().to_string(),
                    entry.dtype.name().to_string(),
                    entry.ne.to_vec(),
                    entry.n_elements,
                    entry.n_bytes,
                )
            })
            .collect();
        let exclusions = set
            .exclusions
            .iter()
            .map(|exclusion| (exclusion.name.clone(), exclusion.reason.to_string()))
            .collect();
        Some((set.policy.to_string(), entries, exclusions))
    }

    /// Writes the trained base tensors, by absolute value, as a GGUF bundle.
    fn save_trainable(&mut self, bundle_path: String) -> PyResult<()> {
        self.trainer_mut()?
            .save_trainable(bundle_path)
            .map_err(python_error)
    }

    /// Restores base tensor values from such a bundle onto the live model.
    fn load_trainable(&mut self, bundle_path: String) -> PyResult<()> {
        self.trainer_mut()?
            .load_trainable(bundle_path)
            .map_err(python_error)
    }

    /// Writes the whole model out as a standalone GGUF, trained weights included.
    fn save_model(&mut self, model_path: String) -> PyResult<()> {
        // Check export coverage before the file is opened rather than half written.
        check_model_export(self.architecture.as_deref()).map_err(PyValueError::new_err)?;
        self.trainer_mut()?
            .save_model(model_path)
            .map_err(python_error)
    }
}
