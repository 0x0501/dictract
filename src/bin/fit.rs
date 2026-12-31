use anyhow::{ensure, Context, Result};
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args
        .get(1)
        .context("fit split|all output.safetensors [steps=0] [init] [skip=0] or fit adapt output.safetensors epochs init")?;
    ensure!(matches!(mode.as_str(), "split" | "all" | "adapt"));
    let path = args.get(2).context("provide output path")?;
    let num = |n: usize| args.get(n).map_or(Ok(0), |a| a.parse());
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "2")
    }
    if mode == "adapt" {
        return dictract::corpus::fit::adapt(
            path,
            args.get(4).context("provide a v2 checkpoint")?,
            num(3)?,
        );
    }
    dictract::corpus::fit::run(
        path,
        mode == "all",
        num(3)?,
        args.get(4).map(String::as_str),
        num(5)?,
    )
}
