//! Execution devices and the KV-cache storage precisions.

use crate::error::{Error, Result};

/// Selects the execution backend for the training loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// Use a compiled GPU backend (Metal, Vulkan, or CUDA) when available,
    /// otherwise fall back to CPU.
    #[default]
    Auto,
    /// Force CPU-only execution.
    Cpu,
    /// Force GPU offload; trainer creation fails if no GPU backend is present.
    Gpu,
}

/// Storage precision requested for the differentiable training KV cache.
/// F16 is enabled only when the active device reports the differentiable Flash
/// Attention forward and backward ops for the model's head geometry; every
/// other device falls back explicitly to F32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum KvDtype {
    #[default]
    F32,
    F16,
}

impl KvDtype {
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
        }
    }
}

/// Storage of the dedicated generation context's KV cache.
///
/// Read only when the fast sampling context is on: the quantized types store V
/// in blocks that only Flash Attention reads, and that context is the one that
/// requests it. Sampling has no backward graph, so nothing here touches the
/// gradient - only the distribution the rollouts are drawn from, which drifts
/// further from the trained policy the coarser the cache. The cache grows as
/// `ctx × generation_concurrency`, and for a small model on a long agentic
/// context it is most of the device: `q8_0` halves it at a perturbation of the
/// order of the weights' own quantization, `q4_0` quarters it and is visible
/// in the samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum GenerationKvDtype {
    /// Two bytes per element.
    #[default]
    F16,
    /// ggml's Q8_0: 34 bytes per block of 32 elements.
    Q8_0,
    /// ggml's Q4_0: 18 bytes per block of 32 elements.
    Q4_0,
}

impl GenerationKvDtype {
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::F16 => 0,
            Self::Q8_0 => 1,
            Self::Q4_0 => 2,
        }
    }

    /// The spelling a document writes and a report prints.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// `(bytes, elements)` of one storage block, the ratio a cache budget
    /// multiplies by. ggml blocks a row along the head dimension, which every
    /// supported attention geometry divides into whole blocks.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F16 => (2, 1),
            Self::Q8_0 => (34, 32),
            Self::Q4_0 => (18, 32),
        }
    }

    /// Whether the type needs the Flash Attention path to be read at all.
    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::F16)
    }
}

/// Storage of an inference engine context's KV cache. Unlike the trainer's
/// generation cache, F32 is a first-class choice: the engine is the
/// bit-exactness reference for the trainer's fast generation context, so it
/// must be able to reproduce an F32 / no-flash-attention context exactly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum EngineKvDtype {
    /// Full precision: the bit-exact reference configuration.
    F32,
    /// Two bytes per element.
    #[default]
    F16,
    /// ggml's Q8_0: 34 bytes per block of 32 elements. Requires flash attention.
    Q8_0,
    /// ggml's Q4_0: 18 bytes per block of 32 elements. Requires flash attention.
    Q4_0,
}

impl EngineKvDtype {
    pub fn as_ffi(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8_0 => 2,
            Self::Q4_0 => 3,
        }
    }

    /// The spelling a document writes and a report prints.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Whether the type needs the Flash Attention path to be read at all.
    pub fn is_quantized(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q4_0)
    }
}

impl Device {
    /// The spellings [`Device::from_str`](std::str::FromStr) accepts.
    pub const NAMES: [&'static str; 3] = ["auto", "cpu", "gpu"];

    pub fn as_ffi(self) -> i32 {
        match self {
            Device::Auto => 0,
            Device::Cpu => 1,
            Device::Gpu => 2,
        }
    }
}

impl std::str::FromStr for Device {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            "gpu" => Ok(Device::Gpu),
            _ => Err(Error::invalid(format!(
                "unknown device '{value}'; use auto, cpu, or gpu"
            ))),
        }
    }
}
