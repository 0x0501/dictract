//! Keep the exact historical test memberships across OSes and Rust versions.
use super::{as_str, read, state, write, EXTRA, MANIFEST};
use anyhow::{ensure, Context, Result};
use dictract::{read_rows, Extractor, Row};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const ROOT: &str = "data/corpus";
pub(super) fn eval(model: &Path, data: &Path, variant: &str) -> Result<Value> {
    let net = crate::configure(Extractor::load(as_str(model)?)?, variant)?;
    let result = crate::evaluate(as_str(data)?, &net)?;
    let m = &result["overall"];
    eprintln!(
        "{} {variant} F1={} recall={} links={}",
        data.display(),
        m["positive_micro_f1"],
        m["positive_recall"],
        m["typed_link_micro_f1"]
    );
    Ok(result)
}

fn sample(name: &str, used: &mut HashSet<String>) -> Result<PathBuf> {
    let path = Path::new(ROOT).join(format!("{name}.jsonl"));
    let spec = read("config/audit-samples.json")?;
    let groups = spec[name].as_object().context("unknown audit sample")?;
    let mut expected = HashSet::new();
    for (book, group) in groups {
        for id in group["records"].as_array().context("missing sample")? {
            let id = id.as_u64().context("bad record id")?;
            ensure!(
                expected.insert(format!("{book}/{id}")),
                "duplicate sample in {name}"
            );
        }
    }
    ensure!(!expected.is_empty(), "empty audit sample {name}");
    let mut check = |file: &Path| -> Result<()> {
        for row in read_rows(as_str(file)?)? {
            ensure!(expected.remove(&row.id), "unexpected {} in {name}", row.id);
            ensure!(used.insert(row.id), "overlapping audit samples");
        }
        ensure!(
            expected.is_empty(),
            "{} missing pages in {name}",
            expected.len()
        );
        Ok(())
    };
    if path.is_file() {
        check(&path)?;
        return Ok(path);
    }
    let manifest = read(MANIFEST)?;
    let temp = path.with_extension("jsonl.tmp");
    let mut out = BufWriter::new(File::create(&temp)?);
    for source in manifest.as_array().context("missing book list")? {
        let book = source["book"].as_u64().context("bad book id")?;
        let group = &spec[name][book.to_string()];
        if group.is_null() {
            continue;
        }
        let records = group["records"].as_array().context("missing sample")?;
        let mut wanted = records
            .iter()
            .map(|v| v.as_u64().context("bad index"))
            .collect::<Result<HashSet<_>>>()?;
        let mut selected = BTreeMap::new();
        let mut raw = BufReader::new(File::open(
            Path::new(ROOT)
                .join("raw")
                .join(source["raw"].as_str().context("raw file")?),
        )?);
        let labels = File::open(format!("{ROOT}/weak/{book:02}.labels.jsonl"))?;
        for (i, line) in BufReader::new(labels).lines().enumerate() {
            let line = line?;
            if !wanted.remove(&(i as u64)) {
                continue;
            }
            let mut label: Value = serde_json::from_str(&line)?;
            raw.seek(SeekFrom::Start(
                label["offset"].as_u64().context("bad offset")?,
            ))?;
            let mut buf = String::new();
            raw.read_line(&mut buf)?;
            let mut row: Value = serde_json::from_str(&buf)?;
            ensure!(row["word"] == label["word"] && label["id"] == i);
            let mut ls = label["labels"].take();
            if let Some(manual) = group["manual"][i.to_string()].as_array() {
                let blocks = ls.as_array_mut().context("missing labels")?;
                ensure!(blocks.len() == manual.len(), "annotation drift {book}/{i}");
                for (block, entry) in blocks.iter_mut().zip(manual) {
                    block["role"] = entry[0].clone();
                    block["parent"] = entry[1].clone();
                }
            }
            row["labels"] = ls;
            row["id"] = json!(format!("{book}/{i}"));
            row["family"] = group["family"].clone();
            selected.insert(i as u64, row);
            if wanted.is_empty() {
                break;
            }
        }
        ensure!(wanted.is_empty(), "missing audit pages in {book}");
        for id in records {
            let row = selected
                .remove(&id.as_u64().context("record")?)
                .context("duplicate record")?;
            writeln!(out, "{row}")?;
        }
    }
    out.flush()?;
    drop(out);
    check(&temp)?;
    fs::rename(temp, &path)?;
    Ok(path)
}

pub(super) fn heldout(model: &Path, report: &Path) -> Result<()> {
    let s = state(model)?;
    ensure!(
        s["all"] == false
            && dictract::corpus::fit::HOLDOUT
                .iter()
                .all(|n| s["blocks_by_book"][n.to_string()].is_null()),
        "expected frozen split weights"
    );
    fs::create_dir_all(report)?;
    let mut metrics = json!({"checkpoint":model,"state":s});
    let mut used = HashSet::new();
    for name in ["reviewed", "heldout-weak", "confirm-weak", "check-pages"] {
        let file = sample(name, &mut used)?;
        for mode in ["full", "markup", "no-char", "no-dom", "neither", "transfer"] {
            if matches!(name, "confirm-weak" | "check-pages") && !matches!(mode, "full" | "markup")
            {
                continue;
            }
            let v = eval(model, &file, mode)?;
            write(report.join(format!("{name}-{mode}.json")), &v)?;
            metrics[name][mode] = v["overall"].clone();
            metrics[name][format!("{mode}-families")] = v["by_family"].clone();
        }
    }
    write(report.join("metrics.json"), &metrics)
}

pub(super) fn translations(model: &Path, report: &Path) -> Result<()> {
    fs::create_dir_all(report)?;
    let name = model.file_stem().context("model file")?.to_string_lossy();
    let net = Extractor::load(as_str(model)?)?;
    for kind in ["mono", "bilingual"] {
        let mut seen = HashSet::new();
        for suffix in ["audit", "confirm", "fresh"] {
            let prefix = format!("{kind}-{suffix}");
            let file = sample(&prefix, &mut seen)?;
            let mut result = crate::evaluate(as_str(&file)?, &net)?;
            result["model"] = json!(model);
            result["variant"] = json!("unified");
            write(
                report.join(format!("{prefix}-{name}-unified.json")),
                &result,
            )?;
            let m = &result["overall"];
            eprintln!(
                "{prefix} F1={} recall={} false translations={}/{}",
                m["positive_micro_f1"],
                m["positive_recall"],
                m["false_translation_pages"],
                m["untranslated_gold_pages"]
            );
        }
    }
    for (data, prefix) in [("novel", "mono-test-novel"), ("monolingual", "monolingual")] {
        let path = PathBuf::from(format!("data/{data}.jsonl"));
        for mode in ["unified", "full"] {
            let value = if mode == "full" {
                eval(model, &path, mode)?
            } else {
                crate::evaluate(as_str(&path)?, &net)?
            };
            write(report.join(format!("{prefix}-{name}-{mode}.json")), &value)?;
        }
    }
    let mut out = BufWriter::new(File::create(
        report.join(format!("predictions-{name}.jsonl")),
    )?);
    for (prediction, _) in net.predict_batch(&read_rows("data/monolingual.jsonl")?, false)? {
        writeln!(out, "{prediction}")?;
    }
    out.flush()?;
    let usage: Vec<Row> = read_rows(EXTRA)?
        .into_iter()
        .filter(|r| r.family == "ja-usage")
        .collect();
    let (mut groups, mut with, mut defs, mut count, mut translated, mut matched) =
        (0, 0, 0, 0, 0, 0);
    for batch in usage.chunks(32) {
        for (row, (v, _)) in batch.iter().zip(net.predict_batch(batch, false)?) {
            ensure!(v["id"] == row.id);
            let mut examples = vec![];
            let mut found = false;
            let mut has_defs = false;
            for entry in v["entries"].as_array().context("missing entries")? {
                has_defs |= entry["senses"].as_array().is_some_and(|a| !a.is_empty());
                if let Some(items) = entry["usage"]["examples"].as_array() {
                    found = true;
                    groups += 1;
                    for ex in items {
                        examples.push(ex["text"].as_str().context("example text")?);
                        translated += ex["translations"].as_array().context("translations")?.len();
                    }
                }
            }
            count += examples.len();
            with += usize::from(found);
            defs += usize::from(has_defs);
            matched += usize::from(
                examples.into_iter().eq(row
                    .labels
                    .iter()
                    .filter(|l| l.role == "ex")
                    .map(|l| l.text.as_str())),
            );
        }
    }
    write(
        report.join(format!("usage-{name}.json")),
        &json!({"pages":usage.len(),"with_usage":with,
      "unexpected_definitions":defs,"examples":count,"example_translations":translated,"matching_example_lists":matched,"groups":groups}),
    )
}
