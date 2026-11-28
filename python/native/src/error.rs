//! The module-specific exception and the mapping from the Rust error types
//! onto Python's exception hierarchy.

use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use retrograd::Error;
use retrograd_agent::Error as AgentError;

create_exception!(_native, RetrogradNativeError, PyRuntimeError);

/// Map runtime errors to Python's exception hierarchy: user errors become
/// `ValueError`, I/O errors become `OSError`, and other failures keep the
/// module-specific exception.
pub(crate) fn python_error(error: Error) -> PyErr {
    match error {
        Error::Io(error) => PyOSError::new_err(error.to_string()),
        error if error.is_user_error() => PyValueError::new_err(error.to_string()),
        error => RetrogradNativeError::new_err(error.to_string()),
    }
}

pub(crate) fn agent_python_error(error: AgentError) -> PyErr {
    match error {
        AgentError::Core(error) => python_error(error),
        AgentError::Invalid(message) => PyValueError::new_err(message),
        other => RetrogradNativeError::new_err(other.to_string()),
    }
}
