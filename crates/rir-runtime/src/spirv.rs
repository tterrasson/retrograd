//! GLSL → SPIR-V at runtime, through the system compiler.
//!
//! SPIR-V is **not** committed: it depends on the compiler version, which would
//! break the property that regenerating produces no diff. The `.comp` remains
//! the generator output, and compilation is a runtime detail - the same one
//! already performed by the generation test.

use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use crate::RuntimeError;

/// Subgroup collectives require SPIR-V 1.3, hence a Vulkan 1.1 target.
const COMPILERS: [(&str, &[&str]); 2] = [
    (
        "glslc",
        &["-fshader-stage=comp", "--target-env=vulkan1.1", "-o"],
    ),
    (
        "glslangValidator",
        &["-S", "comp", "--target-env", "vulkan1.1", "-o"],
    ),
];

/// The compiler this machine has, probed once per process.
///
/// The probe spawns `<compiler> --version`; doing it on every compilation
/// paid one or two process spawns per shader for an answer that cannot change
/// during the process - the CUDA half caches its own `nvcc` probe the same way
/// (`nvcc_flags`).
fn compiler() -> Option<(&'static str, &'static [&'static str])> {
    static COMPILER: OnceLock<Option<(&'static str, &'static [&'static str])>> = OnceLock::new();
    *COMPILER.get_or_init(|| {
        COMPILERS
            .iter()
            .find(|(c, _)| {
                Command::new(c)
                    .arg("--version")
                    .output()
                    .is_ok_and(|output| output.status.success())
            })
            .copied()
    })
}

/// Compiles a generated `kernel.comp` and returns the SPIR-V words.
pub fn compile_glsl(comp: &Path) -> Result<Vec<u32>, RuntimeError> {
    let Some((cmd, args)) = compiler() else {
        return Err(RuntimeError::NoCompiler);
    };

    let scratch = tempfile::tempdir()?;
    let out = scratch.path().join("kernel.spv");
    let status = Command::new(cmd)
        .args(args)
        .arg(&out)
        .arg(comp)
        .output()
        .map_err(|e| RuntimeError::Compile(format!("executing {cmd}: {e}")))?;
    if !status.status.success() {
        return Err(RuntimeError::Compile(format!(
            "{cmd} on {}:\n{}{}",
            comp.display(),
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        )));
    }

    let bytes = std::fs::read(out)?;
    if bytes.len() % 4 != 0 {
        return Err(RuntimeError::Compile(
            "SPIR-V size is not a multiple of 4".into(),
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}
