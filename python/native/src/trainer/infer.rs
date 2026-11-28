//! Inference on the loaded model: tokenization, chat formatting, generation
//! and scoring.

use pyo3::prelude::*;

use retrograd::SamplingParams;

use super::PyTrainer;
use crate::error::python_error;

#[pymethods]
impl PyTrainer {
    fn tokenize(&self, text: &str) -> PyResult<Vec<i32>> {
        self.trainer()?.tokenize_text(text).map_err(python_error)
    }

    fn detokenize(&self, tokens: Vec<i32>) -> PyResult<String> {
        self.trainer()?
            .detokenize(&tokens, false)
            .map_err(python_error)
    }

    #[pyo3(signature = (messages, add_assistant=false))]
    fn format_chat(
        &self,
        messages: Vec<(String, String)>,
        add_assistant: bool,
    ) -> PyResult<String> {
        let borrowed = messages
            .iter()
            .map(|(role, content)| (role.as_str(), content.as_str()))
            .collect::<Vec<_>>();
        self.trainer()?
            .format_chat(&borrowed, add_assistant)
            .map_err(python_error)
    }

    #[pyo3(signature = (prompt, *, temperature=1.0, top_p=1.0, max_new_tokens=128, seed=42))]
    fn generate(
        &mut self,
        prompt: Vec<i32>,
        temperature: f32,
        top_p: f32,
        max_new_tokens: u32,
        seed: u32,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        let generation = self
            .trainer_mut()?
            .generate(
                &prompt,
                &SamplingParams {
                    temperature,
                    top_p,
                    max_new_tokens,
                    seed,
                },
            )
            .map_err(python_error)?;
        Ok((generation.tokens, generation.logprobs))
    }

    fn score(&mut self, tokens: Vec<i32>) -> PyResult<Vec<f32>> {
        self.trainer_mut()?
            .score_tokens(&tokens)
            .map_err(python_error)
    }

    fn score_reference(&mut self, tokens: Vec<i32>) -> PyResult<Vec<f32>> {
        self.trainer_mut()?
            .score_reference_tokens(&tokens)
            .map_err(python_error)
    }

    fn hidden_states(&mut self, tokens: Vec<i32>) -> PyResult<Vec<f32>> {
        self.trainer_mut()?
            .hidden_states(&tokens)
            .map_err(python_error)
    }
}
