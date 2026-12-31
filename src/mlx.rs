//! Shared device policy for v2 training and inference.
use anyhow::{bail, ensure, Result};
use std::env;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod native;

fn resolve(request: &str, os: &str, arch: &str) -> Result<Option<&'static str>> {
    match request {
        "cpu" => Ok(None),
        "auto" if os != "macos" => Ok(None),
        "auto" | "metal" | "mlx" | "mlx-cpu" => {
            ensure!(
                os == "macos" && arch == "aarch64",
                "Native mlx-rs requires Apple Silicon and an arm64 build. Use BACKEND=cpu on other machines"
            );
            Ok(Some(if request == "mlx-cpu" {
                "mlx-cpu"
            } else {
                "mlx"
            }))
        }
        _ => bail!("DICTRACT_BACKEND must be auto, cpu, metal, mlx or mlx-cpu"),
    }
}

pub(crate) fn requested() -> Result<Option<&'static str>> {
    let request = env::var("DICTRACT_BACKEND")
        .or_else(|_| env::var("MDX_BACKEND"))
        .unwrap_or_else(|_| "auto".into());
    resolve(&request, env::consts::OS, env::consts::ARCH)
}

pub(crate) fn probe() -> Result<()> {
    let backend = requested()?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(kind) = backend {
        native::checked_stream(kind)?;
        return Ok(());
    }
    ensure!(backend.is_none(), "mlx-rs unavailable on this build");
    println!("Candle CPU");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve;

    #[test]
    fn macos_defaults_to_metal_and_requires_an_explicit_cpu_override() {
        for request in ["auto", "metal", "mlx"] {
            assert_eq!(resolve(request, "macos", "aarch64").unwrap(), Some("mlx"));
            assert!(resolve(request, "macos", "x86_64").is_err());
        }
        for arch in ["aarch64", "x86_64"] {
            assert_eq!(resolve("cpu", "macos", arch).unwrap(), None);
        }
    }

    #[test]
    fn linux_defaults_to_candle_and_rejects_metal() {
        for arch in ["x86_64", "aarch64"] {
            assert_eq!(resolve("auto", "linux", arch).unwrap(), None);
            assert!(resolve("metal", "linux", arch).is_err());
        }
        assert!(resolve("mlx-cpu", "linux", "x86_64").is_err());
        assert_eq!(
            resolve("mlx-cpu", "macos", "aarch64").unwrap(),
            Some("mlx-cpu")
        );
    }
}
