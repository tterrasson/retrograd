//! The prepared-dataset handle: a frozen wrapper over `PreparedDataset` that
//! the trainer's dataset and checkpoint methods take.

use pyo3::prelude::*;

use retrograd::dataset::PreparedDataset;

#[pyclass(name = "_PreparedDataset", frozen)]
pub(crate) struct PyPreparedDataset {
    pub(crate) inner: PreparedDataset,
}

#[pymethods]
impl PyPreparedDataset {
    #[getter]
    fn context_size(&self) -> usize {
        self.inner.n_ctx
    }

    #[getter]
    fn examples(&self) -> usize {
        self.inner.examples
    }

    #[getter]
    fn supervised_tokens(&self) -> usize {
        self.inner.supervised_tokens
    }

    fn __len__(&self) -> usize {
        self.inner.examples
    }

    fn __repr__(&self) -> String {
        format!(
            "PreparedDataset(examples={}, context_size={}, supervised_tokens={})",
            self.inner.examples, self.inner.n_ctx, self.inner.supervised_tokens
        )
    }
}
