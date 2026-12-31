//! Streaming weak supervision. The model receives the same encoding at serving time.
pub(crate) mod decode;
pub(crate) mod dom;
pub mod fit;
pub mod sources;
mod weak;
use crate::{
    features::{common, features, ROLES},
    Label, Row,
};
use anyhow::{ensure, Context, Result};
use dom::Page;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};
pub(crate) const WIDTH: usize = 100;
pub(crate) type Node = [u8; WIDTH];
pub(crate) const MAGIC: &[u8; 8] = b"MDX2BIN1";
pub(crate) const NUM: usize = 70;
pub(crate) const WINDOW: usize = 64;

pub(crate) fn encode(word: &str, p: &Page, labels: &[Label]) -> Vec<Node> {
    let mut nodes = Vec::with_capacity(p.blocks.len());
    for (i, values) in features(word, &p.blocks).iter().enumerate() {
        let b = &p.blocks[i];
        let mut node = [0u8; WIDTH];
        for (slot, &v) in node.iter_mut().zip(values) {
            *slot = v.min(254) as u8
        }
        let mut chars = [0u16; 8];
        for (count, ch) in b.text.chars().enumerate() {
            let id = ((ch as u32).wrapping_mul(2654435761) >> 20).max(1) as u16;
            if count < 4 {
                chars[count] = id
            }
            chars[4..].rotate_left(1);
            chars[7] = id;
            if weak::kana(ch) {
                node[62] = 1
            }
            if matches!(ch, '\u{ac00}'..='\u{d7af}') {
                node[63] = 1
            }
            if matches!(ch, 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü' | 'ñ' | '¿' | '¡') {
                node[64] = 1
            }
            if ch.is_alphabetic() {
                node[65] = 1
            }
        }
        node[66] = weak::pos(&b.text.to_lowercase()) as u8;
        node[67] = b.text.starts_with(['（', '(', '[', '【', '［']) as u8;
        node[68] = (b.text.contains('～') || b.text.starts_with('・')) as u8;
        node[69] = (i + 1 == p.blocks.len()) as u8;
        for (dst, v) in node[NUM..94]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(chars.iter().chain(&p.context[i].path))
        {
            dst.copy_from_slice(&v.to_le_bytes())
        }
        if i > 0 {
            node[94] = common(b, &p.blocks[i - 1]) as u8;
        }
        if let Some(l) = labels.get(i) {
            node[95] = weak::role_id(&l.role);
            node[96..].copy_from_slice(&l.parent.map_or(u32::MAX, |v| v as u32).to_le_bytes());
        }
        nodes.push(node);
    }
    nodes
}

pub fn draft(book: usize, r: &Row) -> Value {
    let p = dom::parse(&r.html);
    let labels = weak::annotate(book, &r.word, &p);
    json!({"word":r.word,"id":r.id,"html":r.html,"family":r.family,"labels":labels,"keys":p.context.iter().map(|v|[&v.key,&v.parent,&v.grand]).collect::<Vec<_>>()})
}

struct Record {
    word: String,
    redirect: Option<String>,
    labels: Vec<Label>,
    nodes: Vec<Node>,
}
fn process(book: usize, line: &str) -> Result<Record> {
    let r: Row = serde_json::from_str(line)?;
    if let Some(target) = r.html.trim().strip_prefix("@@@LINK=") {
        return Ok(Record {
            word: r.word,
            redirect: Some(target.trim().to_owned()),
            labels: vec![],
            nodes: vec![],
        });
    }
    let page = dom::parse(&r.html);
    let labels = weak::annotate(book, &r.word, &page);
    let nodes = encode(&r.word, &page, &labels);
    Ok(Record {
        word: r.word,
        redirect: None,
        labels,
        nodes,
    })
}

fn prepare_one(book: usize, raw: &Value, dir: &Path) -> Result<Value> {
    let path = Path::new("data/corpus/raw").join(raw["raw"].as_str().context("missing file")?);
    let mut input = BufReader::with_capacity(1 << 20, File::open(path)?);
    let writer = |ext: &str| {
        File::create(dir.join(format!("{book:02}.{ext}")))
            .map(|f| BufWriter::with_capacity(1 << 20, f))
    };
    let (mut labels, mut data, mut refs) = (
        writer("labels.jsonl")?,
        writer("bin")?,
        writer("links.jsonl")?,
    );
    data.write_all(MAGIC)?;
    let mut counts = [0usize; 12];
    let (mut ordinal, mut offset, mut pages, mut empty, mut long, mut defs, mut links) =
        (0usize, 0u64, 0, 0, 0, 0, 0);
    let mut keys = HashMap::new();
    let mut aliases = vec![];
    let mut index = HashMap::new();
    loop {
        let mut lines = vec![];
        let mut bytes = 0;
        while lines.len() < 4096 && bytes < 8_000_000 {
            let mut line = String::new();
            let len = input.read_line(&mut line)?;
            if len == 0 {
                break;
            }
            bytes += len;
            lines.push(line)
        }
        if lines.is_empty() {
            break;
        }
        let batch = lines
            .par_iter()
            .map(|l| process(book, l))
            .collect::<Result<Vec<_>>>()?;
        for (rec, line) in batch.into_iter().zip(lines) {
            let word = rec.word;
            let mut row = json!({"id":ordinal,"word":word,"offset":offset});
            if let Some(dest) = rec.redirect {
                row["redirect"] = json!(dest);
                index.entry(word.clone()).or_insert(ordinal);
                aliases.push((ordinal, word, dest));
            } else {
                keys.entry(word).or_insert(ordinal);
                let n = rec.nodes.len();
                if n == 0 {
                    empty += 1;
                } else {
                    pages += 1;
                    long += usize::from(n > WINDOW);
                    defs += usize::from(rec.nodes.iter().any(|b| b[95] == 3));
                    data.write_all(&(ordinal as u32).to_le_bytes())?;
                    data.write_all(&(n as u32).to_le_bytes())?;
                    data.write_all(rec.nodes.as_flattened())?;
                }
                for b in &rec.nodes {
                    counts[b[95] as usize] += 1;
                }
                links += rec.labels.iter().filter(|l| l.parent.is_some()).count();
                row["labels"] = serde_json::to_value(rec.labels)?;
            }
            writeln!(labels, "{row}")?;
            offset += line.len() as u64;
            ordinal += 1;
        }
    }
    let mut unresolved = 0;
    let by_id: HashMap<_, _> = aliases
        .iter()
        .map(|(i, _, target)| (*i, target.as_str()))
        .collect();
    for (id, word, target) in &aliases {
        let mut t = target.as_str();
        let mut seen = std::collections::HashSet::new();
        while !keys.contains_key(t) && seen.insert(t) {
            if let Some(&next) = index.get(t).and_then(|k| by_id.get(k)) {
                t = next
            } else {
                break;
            }
        }
        let to = keys.get(t);
        unresolved += usize::from(to.is_none());
        writeln!(
            refs,
            "{}",
            json!({"id":id,"word":word,"target":target,"canonical":to})
        )?;
    }
    data.flush()?;
    labels.flush()?;
    refs.flush()?;
    ensure!(
        raw["records"] == ordinal && ordinal == pages + empty + aliases.len(),
        "row mismatch"
    );
    let item = json!({"book":book,"source":raw["path"],"raw":raw["raw"],"hash":raw["blake3"],"records":ordinal,"pages":pages,"without_text":empty,"redirects":aliases.len(),"unresolved":unresolved,"blocks":counts.iter().sum::<usize>(),"over_window":long,"with_def":defs,"links":links,"roles":ROLES.iter().zip(counts).collect::<BTreeMap<_,_>>()});
    eprintln!(
        "{book:02} {ordinal} records / {pages} pages / {defs} with def / {} blocks",
        item["blocks"]
    );
    fs::write(
        dir.join(format!("{book:02}.json")),
        serde_json::to_vec_pretty(&item)?,
    )?;
    Ok(item)
}
pub fn prepare() -> Result<()> {
    let dir = Path::new("data/corpus/weak");
    fs::create_dir_all(dir)?;
    let mut sources = sources::registry()?;
    let manifest: Vec<Value> =
        serde_json::from_reader(File::open("data/corpus/raw/manifest.json")?)?;
    let mut books = vec![];
    for raw in manifest
        .iter()
        .filter(|r| r["kind"] == "mdx" || r["kind"] == "html")
    {
        let path = raw["path"]
            .as_str()
            .context("missing path")?
            .replace('\\', "/");
        let book = sources
            .remove(&path)
            .with_context(|| format!("register template {path} in config/sources.json"))?;
        books.push((book, raw));
    }
    ensure!(sources.is_empty(), "missing sources {sources:?}");
    let manifest_path = dir.join("manifest.json");
    if manifest_path.exists() {
        fs::rename(&manifest_path, dir.join("manifest.previous.json"))?;
    }
    let result = books
        .par_iter()
        .map(|&(book, raw)| prepare_one(book, raw, dir))
        .collect::<Result<Vec<_>>>()?;
    let tmp = dir.join("manifest.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(&result)?)?;
    fs::rename(tmp, manifest_path)?;
    Ok(())
}
