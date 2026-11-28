//! `retrograd._native`, the extension module behind the Python package.
//!
//! A thin PyO3 layer over the `retrograd` library and the agentic runner:
//! configuration crosses as keyword arguments and plain tuples, and every call
//! lands on the Rust `Trainer`, a training loop or `AgenticRun`. An error for
//! which `is_user_error()` holds becomes `ValueError`; anything else becomes
//! `RetrogradNativeError`.
//!
//! One file per domain: `error` maps the Rust errors onto Python's exception
//! hierarchy, `tuples` the tuple conversions, `parse` the keyword-argument
//! parsing, `dataset` the prepared-dataset handle, `backend` the module-level
//! function, and `trainer/` the `_Trainer` class by responsibility. The
//! `#[pymodule]` entry point stays here.

mod backend;
mod dataset;
mod error;
mod parse;
#[cfg(test)]
mod tests;
mod trainer;
mod tuples;

use pyo3::prelude::*;

use backend::list_backends;
use dataset::PyPreparedDataset;
use error::RetrogradNativeError;
use trainer::PyTrainer;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPreparedDataset>()?;
    module.add_class::<PyTrainer>()?;
    module.add_function(wrap_pyfunction!(list_backends, module)?)?;
    module.add(
        "RetrogradNativeError",
        module.py().get_type::<RetrogradNativeError>(),
    )?;
    Ok(())
}
