//! Render weakly labeled source-language fields under varied layouts. Keep the
//! source shards intact. The extra rows are validated again before fine-tuning.
use anyhow::{ensure, Context, Result};
use dictract::{corpus, Label, Row};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Record {
    #[serde(default)]
    labels: Vec<Label>,
}

fn render(id: String, lang: &str, fields: &[(&str, &str)], rng: &mut ChaCha8Rng) -> Row {
    let tags = match rng.gen_range(0..4) {
        0 => ["h2", "i", "p", "p", "span"],
        1 => ["b", "small", "div", "q", "div"],
        2 => ["dt", "span", "dd", "blockquote", "span"],
        _ => ["span"; 5],
    };
    let classes = ["headword", "pos", "definition", "example", "translation"];
    let prefix = rng.gen_range(0..15000);
    let nested = rng.gen_bool(0.5);
    let readable = rng.gen_bool(0.3);
    let mut html = if rng.gen_bool(0.5) {
        format!("<article lang='{lang}'>")
    } else {
        "<article>".into()
    };
    let mut labels = vec![];
    let mut pos = None;
    let mut def = None;
    let mut ex = None;
    let mut in_sense = false;
    for &(role, text) in fields {
        let i = labels.len();
        if in_sense && matches!(role, "pos" | "def") {
            html.push_str("</section>");
            in_sense = false;
        }
        let (index, parent) = match role {
            "head" => (0, None),
            "pos" => {
                pos = Some(i);
                def = None;
                (1, None)
            }
            "def" => {
                if nested {
                    html.push_str("<section>");
                    in_sense = true;
                }
                def = Some(i);
                ex = None;
                (2, pos)
            }
            "ex" => {
                ex = Some(i);
                (3, def)
            }
            "zh" => (4, def),
            "ex_zh" => (4, ex),
            _ => unreachable!(),
        };
        let class = if readable || index == 4 {
            classes[index].to_string()
        } else {
            format!("z{}", prefix + index)
        };
        let tag = tags[index];
        let safe = text
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        html.push_str(&format!("<{tag} class='{class}'>{safe}</{tag}>"));
        labels.push(Label {
            id: i,
            role: role.into(),
            text: text.into(),
            parent,
        });
    }
    if in_sense {
        html.push_str("</section>");
    }
    html.push_str("</article>");
    Row {
        id,
        family: lang.into(),
        word: fields[0].1.into(),
        html,
        labels,
    }
}

fn main() -> Result<()> {
    let target = Path::new("data/corpus/mono-extra.jsonl");
    let temp = target.with_extension("jsonl.tmp");
    let mut out = BufWriter::new(File::create(&temp)?);
    let mut counts = BTreeMap::new();
    let mut write = |row: Row| -> Result<()> {
        *counts.entry(row.family.clone()).or_insert(0usize) += 1;
        writeln!(out, "{}", serde_json::to_string(&row)?)?;
        Ok(())
    };
    let mut rng = ChaCha8Rng::seed_from_u64(819);
    for (i, line) in include_str!("../../config/mono-seeds.tsv")
        .lines()
        .enumerate()
    {
        let [lang, head, pos, a, b, c, d]: [&str; 7] = line
            .split('\t')
            .collect::<Vec<_>>()
            .try_into()
            .expect("seven fields per seed");
        for v in 0..48 {
            let mut fields = vec![("head", head)];
            if v % 4 != 0 {
                fields.push(("pos", pos));
            }
            fields.push(("def", a));
            if v % 5 != 0 {
                fields.push(("ex", b));
            }
            if v % 3 != 0 {
                fields.push(("def", c));
                if v % 7 != 0 {
                    fields.push(("ex", d));
                }
            }
            write(render(format!("seed/{i}/{v}"), lang, &fields, &mut rng))?;
        }
    }
    for (book, lang, limit) in [(1, "en", 1400), (51, "ja", 1400), (68, "zh", 450)] {
        let input = BufReader::new(File::open(format!(
            "data/corpus/weak/{book:02}.labels.jsonl"
        ))?);
        let mut n = 0;
        for (i, line) in input.lines().enumerate() {
            let line = line?;
            if !rng.gen_ratio(1, 6) {
                continue;
            }
            let record: Record = serde_json::from_str(&line)?;
            let labels = &record.labels;
            if labels.iter().filter(|l| l.role == "head").count() != 1
                || !labels.iter().any(|l| l.role == "def")
                || (book != 68 && !labels.iter().any(|l| l.role == "ex"))
            {
                continue;
            }
            let bilingual = book == 51 && n % 4 == 0;
            let mut fields = vec![];
            for l in labels {
                match l.role.as_str() {
                    "head" | "pos" | "def" | "ex" => {
                        fields.push((l.role.as_str(), l.text.as_str()))
                    }
                    "zh" | "ex_zh" if bilingual && l.parent.is_some() => {
                        fields.push((l.role.as_str(), l.text.as_str()))
                    }
                    _ => {}
                }
            }
            if fields[0].0 != "head"
                || fields.len() > 30
                || fields.iter().any(|(_, x)| x.contains("\\n"))
            {
                continue;
            }
            let mut row = render(format!("projected/{book}/{i}"), lang, &fields, &mut rng);
            if row
                .labels
                .iter()
                .any(|l| matches!(l.role.as_str(), "ex" | "zh" | "ex_zh") && l.parent.is_none())
            {
                continue;
            }
            if bilingual {
                row.family = "ja-bilingual-control".into();
            }
            write(row)?;
            n += 1;
            if n == limit {
                break;
            }
        }
        ensure!(n == limit, "only {n} eligible rows for {book}");
    }
    // Regenerate every Japanese usage page with the corrected section labels.
    // Raw file numbers can change when the directory contains extra resources.
    let manifest: Vec<serde_json::Value> =
        serde_json::from_reader(File::open("data/corpus/weak/manifest.json")?)?;
    let usage = manifest
        .iter()
        .find(|m| m["book"] == 67)
        .context("missing Japanese usage dictionary")?;
    let raw = usage["raw"].as_str().context("missing usage source")?;
    let input = BufReader::new(File::open(Path::new("data/corpus/raw").join(raw))?);
    for (i, line) in input.lines().enumerate() {
        let mut row: Row = serde_json::from_str(&line?)?;
        if row.html.trim_start().starts_with("@@@LINK=") {
            continue;
        }
        row.id = format!("usage/67/{i}");
        row.family = "ja-usage".into();
        row.labels = serde_json::from_value(corpus::draft(67, &row)["labels"].take())?;
        if !row.labels.is_empty() {
            write(row)?;
        }
    }
    out.flush()?;
    drop(out);
    ensure!(
        usage["pages"] == counts.get("ja-usage").copied().unwrap_or_default(),
        "incomplete Japanese usage sample"
    );
    fs::rename(temp, target)?;
    eprintln!("{counts:?}");
    Ok(())
}
