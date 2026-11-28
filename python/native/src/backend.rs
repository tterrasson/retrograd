//! The module-level function: what this build can run on.

use pyo3::prelude::*;

use retrograd::backend_list;

use crate::error::python_error;

#[pyfunction]
pub(crate) fn list_backends() -> PyResult<String> {
    backend_list().map_err(python_error)
}
