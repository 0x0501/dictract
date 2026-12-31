use super::{read, write, MANIFEST};
use anyhow::{ensure, Context, Result};
use dictract::corpus::sources;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufReader, Read},
    path::Path,
};

fn lines(path: &Path) -> Result<u64> {
    let mut r = BufReader::new(fs::File::open(path)?);
    let mut buf = vec![0; 1 << 16];
    let mut n = 0;
    loop {
        let size = r.read(&mut buf)?;
        if size == 0 {
            return Ok(n);
        }
        n += buf[..size].iter().filter(|&&v| v == b'\n').count() as u64;
    }
}
fn count(v: &Value, key: &str) -> Result<u64> {
    v[key].as_u64().with_context(|| format!("missing {key}"))
}
fn source(v: &Value, key: &str) -> Result<String> {
    Ok(v[key]
        .as_str()
        .context("missing source")?
        .replace('\\', "/"))
}
pub(super) fn coverage() -> Result<()> {
    let raw = read("data/corpus/raw/manifest.json")?;
    let weak = read(MANIFEST)?;
    let books = sources::registry()?;
    sources::check_manifest(&books, weak.as_array().context("invalid weak manifest")?)?;
    let mut files_on_disk = BTreeMap::new();
    for path in sources::inventory(&books)? {
        files_on_disk.insert(
            path.to_string_lossy().replace('\\', "/"),
            path.metadata()?.len(),
        );
    }
    let mut report =
        json!({"files":files_on_disk.len(),"file_bytes":files_on_disk.values().sum::<u64>()});
    let mut indexed = BTreeMap::new();
    let mut totals = BTreeMap::<&str, u64>::new();
    let mut kinds = BTreeMap::new();
    for row in raw.as_array().context("invalid raw manifest")? {
        let path = source(row, "path")?;
        ensure!(
            files_on_disk.remove(&path) == Some(count(row, "bytes")?),
            "changed source {path}"
        );
        let kind = row["kind"].as_str().context("missing kind")?;
        *kinds.entry(kind).or_insert(0usize) += 1;
        if matches!(kind, "mdx" | "html") {
            indexed.insert(path, row);
        }
        if let Some(name) = row["raw"].as_str() {
            let f = Path::new("data/corpus/raw").join(name);
            let n = count(row, "records")?;
            ensure!(lines(&f)? == n, "changed export {name}");
            if kind == "mdx" {
                let missing = row["missing"].as_u64().unwrap_or_default();
                ensure!(n + missing == count(row, "declared")?);
                if missing > 0 {
                    ensure!(lines(&f.with_extension("missing.jsonl"))? == missing);
                }
                *totals.entry("mdx_records").or_default() += n;
                *totals.entry("missing_records").or_default() += missing;
            } else if kind == "mdd" {
                *totals.entry("mdd_resources").or_default() += n;
            }
        }
        *totals.entry("decode_warnings").or_default() +=
            row["decode_warnings"].as_u64().unwrap_or_default();
    }
    ensure!(files_on_disk.is_empty(), "unprocessed dictionary files");
    let mut counts = BTreeMap::<&str, u64>::new();
    let mut roles = BTreeMap::<&str, u64>::new();
    let mut books = Vec::new();
    for row in weak.as_array().context("invalid weak manifest")? {
        let raw = indexed
            .remove(&source(row, "source")?)
            .context("unregistered book")?;
        ensure!(
            raw["blake3"] == row["hash"]
                && raw["raw"] == row["raw"]
                && raw["records"] == row["records"]
        );
        let book = count(row, "book")?;
        let stem = format!("data/corpus/weak/{book:02}");
        let pages = count(row, "pages")?;
        let blocks = count(row, "blocks")?;
        let redirects = count(row, "redirects")?;
        let records = count(row, "records")?;
        ensure!(pages + redirects + count(row, "without_text")? == records);
        ensure!(lines(Path::new(&format!("{stem}.labels.jsonl")))? == records);
        ensure!(lines(Path::new(&format!("{stem}.links.jsonl")))? == redirects);
        ensure!(
            fs::metadata(format!("{stem}.bin"))?.len() == 8 + 8 * pages + 100 * blocks,
            "damaged shard {book}"
        );
        let mut total = 0;
        for (role, n) in row["roles"].as_object().context("missing roles")? {
            let n = n.as_u64().context("invalid role count")?;
            total += n;
            *roles.entry(role).or_default() += n;
        }
        ensure!(total == blocks);
        for key in [
            "records",
            "pages",
            "without_text",
            "redirects",
            "unresolved",
            "blocks",
            "over_window",
            "with_def",
            "links",
        ] {
            *counts.entry(key).or_default() += count(row, key)?;
        }
        books.push(book);
    }
    ensure!(
        indexed.is_empty() && !books.is_empty(),
        "incomplete labeling"
    );
    for (k, v) in totals {
        report[k] = json!(v);
    }
    report["by_kind"] = json!(kinds);
    report["checked_shards"] = json!(books);
    report["counts"] = json!(counts);
    report["labels"] = json!(roles);
    fs::create_dir_all("results/v2")?;
    write("results/v2/coverage.json", &report)?;
    println!("{report}");
    Ok(())
}
