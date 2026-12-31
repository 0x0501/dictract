//! Rust workflow behind the root Makefile.
mod audit;
mod verify;
use anyhow::{bail, ensure, Context, Result};
use dictract::{
    backend_name,
    corpus::{fit, sources},
    probe_backend, Extractor,
};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const MANIFEST: &str = "data/corpus/weak/manifest.json";
const EXTRA: &str = "data/corpus/mono-extra.jsonl";

fn read(path: impl AsRef<Path>) -> Result<Value> {
    let path = path.as_ref();
    Ok(serde_json::from_slice(
        &fs::read(path).with_context(|| path.display().to_string())?,
    )?)
}
fn write(path: impl AsRef<Path>, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}
fn checked(cmd: &mut Command) -> Result<()> {
    let status = cmd.status().with_context(|| format!("starting {cmd:?}"))?;
    ensure!(status.success(), "command failed ({status}): {cmd:?}");
    Ok(())
}
fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}
fn helper(name: &str) -> Result<()> {
    checked(cargo().args(["run", "--quiet", "--locked", "--release", "--bin", name]))
}
fn prepare(rebuild: bool) -> Result<()> {
    let generate = rebuild || !Path::new(MANIFEST).exists();
    if generate {
        helper("export")?;
        dictract::corpus::prepare()?;
    }
    verify::coverage()?;
    if generate || !Path::new(EXTRA).is_file() {
        helper("monolingual")?;
    }
    Ok(())
}

fn meta(path: &Path) -> PathBuf {
    path.with_extension("safetensors.json")
}
fn state(path: &Path) -> Result<Value> {
    ensure!(path.is_file(), "missing checkpoint {}", path.display());
    read(meta(path))
}
fn fresh(path: &Path) -> Result<()> {
    ensure!(
        path.extension().is_some_and(|e| e == "safetensors"),
        "expected .safetensors output"
    );
    ensure!(
        !path.exists() && !meta(path).exists(),
        "refusing to replace {}. Choose a new RUN_DIR or OUTPUT",
        path.display()
    );
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    Ok(())
}
fn status(path: &Path) -> Result<()> {
    let mut s = state(path)?;
    s["model"] = json!(path);
    if let Some(total) = s["available_blocks"].as_u64() {
        let books = s["blocks_by_book"]
            .as_object()
            .context("missing book counts")?;
        let seen: u64 = books
            .iter()
            .filter(|(id, _)| *id != "0")
            .filter_map(|(_, v)| v.as_u64())
            .sum();
        s["blocks"] = json!(seen);
        s["percent"] = json!((seen as f64 * 100000. / total.max(1) as f64).round() / 1000.);
    }
    println!("{}", serde_json::to_string_pretty(&s)?);
    Ok(())
}
fn full_pass(path: &Path) -> Result<()> {
    let s = state(path)?;
    ensure!(
        s["all"] == true && s["complete"] == true,
        "incomplete full pass in {}",
        path.display()
    );
    let mut counts = s["blocks_by_book"]
        .as_object()
        .context("missing counts")?
        .clone();
    counts.remove("0");
    let mut total = 0;
    for item in read(MANIFEST)?.as_array().context("bad manifest")? {
        let id = item["book"].to_string();
        ensure!(
            counts.remove(&id).as_ref() == Some(&item["blocks"]),
            "book {id} coverage mismatch"
        );
        total += item["blocks"].as_u64().context("missing blocks")?;
    }
    ensure!(
        total > 0 && s["available_blocks"] == total && counts.is_empty(),
        "inconsistent coverage"
    );
    Ok(())
}
fn validate(model: &Path, report: &Path) -> Result<()> {
    if state(model)?["all"] == true {
        full_pass(model)?;
    }
    fs::create_dir_all(report)?;
    let name = model
        .file_stem()
        .context("bad model name")?
        .to_string_lossy();
    for mode in ["full", "markup", "transfer"] {
        let result = audit::eval(model, Path::new("data/novel.jsonl"), mode)?;
        ensure!(result["overall"]["entries"] == 15);
        write(report.join(format!("novel-{name}-{mode}.json")), &result)?;
    }
    let net = Extractor::load(model.to_str().context("invalid model path")?)?;
    let rows = fs::read_to_string("data/multilingual.jsonl")?
        .lines()
        .map(serde_json::from_str)
        .collect::<serde_json::Result<Vec<_>>>()?;
    ensure!(rows.len() == 5);
    let mut out = fs::File::create(report.join(format!("multilingual-{name}.jsonl")))?;
    for (v, _) in net.predict_batch(&rows, false)? {
        ensure!(v["entries"].is_array());
        writeln!(out, "{v}")?;
    }
    Ok(())
}

fn adapt(base: &Path, out: &Path, epochs: usize, report: &Path) -> Result<()> {
    full_pass(base)?;
    fresh(out)?;
    if !Path::new(EXTRA).is_file() {
        helper("monolingual")?;
    }
    fit::adapt(as_str(out)?, as_str(base)?, epochs)?;
    ensure!(state(out)?["complete"] == true);
    audit::translations(out, report)
}

fn as_str(path: &Path) -> Result<&str> {
    path.to_str().context("expected a UTF-8 path")
}
fn latest(dir: &Path) -> Option<PathBuf> {
    fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors") && meta(p).is_file())
        .max_by_key(|p| fs::metadata(meta(p)).and_then(|m| m.modified()).ok())
}

fn benchmark(model: &Path, input: &str, steps: usize, size: usize) -> Result<()> {
    let kind = backend_name()?;
    let mut reports = json!({});
    for backend in ["cpu", kind] {
        if reports.get(backend).is_some() {
            continue;
        }
        let output = Command::new(env::current_exe()?)
            .env("DICTRACT_BACKEND", backend)
            .args([
                "bench-v2",
                input,
                as_str(model)?,
                &steps.to_string(),
                &size.to_string(),
            ])
            .stderr(Stdio::inherit())
            .output()?;
        ensure!(output.status.success(), "benchmark failed on {backend}");
        let value: Value = serde_json::from_slice(&output.stdout)?;
        ensure!(value["training"]["backend"] == backend, "backend mismatch");
        reports[backend] = value;
    }
    if kind != "cpu" {
        for (section, key) in [
            ("training", "blocks_per_second"),
            ("single", "pages_per_second"),
            ("batch", "pages_per_second"),
        ] {
            let rate = |b: &str| {
                reports[b][section][key]
                    .as_f64()
                    .context("invalid throughput")
            };
            reports["speedup_vs_cpu"][section] = json!(rate(kind)? / rate("cpu")?);
        }
    }
    println!("{}", serde_json::to_string_pretty(&reports)?);
    Ok(())
}

fn parity() -> Result<()> {
    ensure!(
        backend_name()? != "cpu",
        "make parity requires native mlx-rs on Apple Silicon"
    );
    checked(cargo().args([
        "test",
        "--locked",
        "--release",
        "--lib",
        "mlx_parity",
        "--",
        "--ignored",
        "--nocapture",
    ]))
}

pub fn run(args: &[String]) -> Result<()> {
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let mut options = BTreeMap::new();
    let mut it = args.iter().skip(1).map(String::as_str);
    let mut input = None;
    let mut rebuild = false;
    while let Some(arg) = it.next() {
        match arg {
            "--rebuild" => rebuild = true,
            "--model" | "--run-dir" | "--output" | "--workers" | "--backend" | "--epochs"
            | "--split-steps" | "--steps" | "--batch-size" | "--batch-tokens" | "--word"
            | "--input" => {
                let value = it.next().context("missing flag value")?;
                options.insert(arg, value);
            }
            s if !s.starts_with("--") && input.is_none() => input = Some(s),
            _ => bail!("unknown argument {arg}"),
        }
    }
    let get = |key: &str| options.get(key).copied();
    let number = |key: &str, default: usize| -> Result<usize> {
        let Some(v) = get(key) else {
            return Ok(default);
        };
        let n = v
            .parse::<usize>()
            .with_context(|| format!("invalid {key}"))?;
        ensure!(n > 0, "{key} must be positive");
        Ok(n)
    };
    let folder = Path::new(get("--run-dir").unwrap_or("runs/default"));
    let split = folder.join("split.safetensors");
    let full = folder.join("corpus.safetensors");
    let extra = folder.join("mono-corpus.safetensors");
    let report = folder.join("results");
    let output = get("--output").map(PathBuf::from);
    let model = get("--model").map(PathBuf::from).unwrap_or_else(|| {
        if cmd == "status" {
            if let Some(p) = latest(folder) {
                return p;
            }
        }
        if matches!(cmd, "html" | "predict" | "trace" | "benchmark" | "audit") {
            if extra.exists() && state(&extra).is_ok_and(|s| s["complete"] == true) {
                return extra.clone();
            }
            if full.exists() {
                return full.clone();
            }
            if split.exists() {
                return split.clone();
            }
            if get("--run-dir").is_none() {
                return PathBuf::from(super::default_weights());
            }
        }
        if cmd == "all" || cmd == "evaluate" {
            return if split.exists() || get("--run-dir").is_some() {
                split.clone()
            } else {
                "models/split.safetensors".into()
            };
        }
        if full.exists() || get("--run-dir").is_some() {
            full.clone()
        } else {
            "models/corpus.safetensors".into()
        }
    });
    if cmd == "status" {
        return status(&model);
    }
    if let Some(kind) = get("--backend") {
        env::set_var("DICTRACT_BACKEND", kind);
    }
    env::set_var("RAYON_NUM_THREADS", number("--workers", 2)?.to_string());
    let mut tokens = number("--batch-tokens", 512)?;
    if cmd == "resume" {
        ensure!(
            get("--model").is_some(),
            "set MODEL to the interrupted checkpoint"
        );
        tokens = state(&model)?["batch_tokens"].as_u64().unwrap_or(512) as usize;
    }
    ensure!(tokens >= 64, "--batch-tokens must be at least 64");
    env::set_var("DICTRACT_BATCH_TOKENS", tokens.to_string());
    let steps = number("--steps", 0)?;
    let epochs = number("--epochs", 2)?;
    let source = get("--input").or(input);
    let size = number(
        "--batch-size",
        if source.unwrap_or("-") == "-" && cmd != "benchmark" {
            1
        } else {
            32
        },
    )?;
    ensure!(size <= 32, "--batch-size must be at most 32");

    if matches!(cmd, "train" | "split" | "all" | "resume" | "adapt")
        && Path::new(MANIFEST).is_file()
    {
        let books = sources::registry()?;
        if Path::new("dicts").try_exists()? {
            sources::inventory(&books)?;
        }
        sources::check_manifest(
            &books,
            read(MANIFEST)?
                .as_array()
                .context("invalid weak manifest")?,
        )?;
    }
    match cmd {
        "help" | "--help" | "-h" => println!("Run make help from the project root."),
        "setup" | "doctor" => probe_backend()?,
        "sources" => {
            let books = sources::registry()?;
            let files = sources::inventory(&books)?;
            println!(
                "{} files, {} registered text sources",
                files.len(),
                books.len()
            );
            for (path, id) in books {
                println!("{id:02} {path}");
            }
        }
        "test" => {
            let use_mlx = backend_name()? != "cpu";
            checked(cargo().args(["test", "--release", "--locked", "--all-targets"]))?;
            if use_mlx {
                parity()?;
            }
        }
        "prepare" => prepare(rebuild)?,
        "verify" => verify::coverage()?,
        "train" => {
            fresh(&split)?;
            fresh(&full)?;
            fresh(&extra)?;
            let split_steps = number("--split-steps", 1600)?;
            // If preparation is needed, check the GPU before exporting any dictionaries.
            if !Path::new(MANIFEST).is_file() || !Path::new(EXTRA).is_file() {
                if backend_name()? != "cpu" {
                    probe_backend()?;
                }
                if !Path::new(MANIFEST).is_file() {
                    prepare(false)?;
                } else {
                    helper("monolingual")?;
                }
            }
            fit::run(as_str(&split)?, false, split_steps, None, 0)?;
            fit::run(as_str(&full)?, true, 0, Some(as_str(&split)?), 0)?;
            validate(&full, &report)?;
            adapt(&full, &extra, epochs, &report)?;
            status(&extra)?;
        }
        "split" | "all" => {
            let all = cmd == "all";
            let out = output.unwrap_or(if all { full } else { split });
            let limit = if all { steps } else { number("--steps", 1600)? };
            let initial = if all { Some(as_str(&model)?) } else { None };
            fresh(&out)?;
            fit::run(as_str(&out)?, all, limit, initial, 0)?;
            if all && limit == 0 {
                full_pass(&out)?;
            }
            status(&out)?;
        }
        "resume" => {
            let s = state(&model)?;
            let all = s["all"].as_bool().context("resume only split or all")?;
            ensure!(
                s["complete"] == false && s["seed"] == 71,
                "expected an unfinished checkpoint with the original seed"
            );
            let skip = s["step"].as_u64().context("missing resume step")? as usize;
            ensure!(
                steps == 0 || steps > skip,
                "target steps must exceed saved step"
            );
            let stem = model.file_stem().context("bad model")?.to_string_lossy();
            let out = output.unwrap_or_else(|| folder.join(format!("{stem}-resumed.safetensors")));
            fresh(&out)?;
            fit::run(as_str(&out)?, all, steps, Some(as_str(&model)?), skip)?;
            if all && steps == 0 {
                full_pass(&out)?;
            }
            status(&out)?;
        }
        "adapt" => adapt(&model, &output.unwrap_or(extra), epochs, &report)?,
        "validate" => validate(&model, &report)?,
        "audit" => audit::translations(&model, &report)?,
        "evaluate" => audit::heldout(&model, &report)?,
        "html" | "predict" | "trace" => {
            let mut child = Command::new(env::current_exe()?);
            child.arg(cmd);
            let file = source.unwrap_or("-");
            if cmd == "html" {
                child.args([file, get("--word").unwrap_or("-")]);
            } else if file != "-" {
                child.stdin(fs::File::open(file)?);
            }
            checked(
                child
                    .arg(&model)
                    .env("DICTRACT_INFERENCE_BATCH", size.to_string()),
            )?;
        }
        "benchmark" => benchmark(
            &model,
            source.unwrap_or("data/monolingual.jsonl"),
            number("--steps", 30)?,
            size,
        )?,
        "parity" => parity()?,
        _ => bail!("unknown action {cmd}"),
    }
    Ok(())
}
