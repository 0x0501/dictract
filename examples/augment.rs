//! Derive alternate renderings per labeled training item. Only training examples enter here.
use anyhow::{ensure, Result};
use dictract::{read_rows, validate, Label, Row};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::io::{self, Write};

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn variant(row: &Row, idx: usize, rng: &mut ChaCha8Rng) -> Result<Row> {
    let nested = rng.gen_bool(0.5);
    let trim = rng.gen_bool(0.6);
    let group_examples = idx > 1 && rng.gen_bool(0.8);
    let mut order: Vec<usize> = (0..row.labels.len())
        .filter(|&i| {
            let r = row.labels[i].role.as_str();
            !(trim && matches!(r, "phrase" | "idiom") || r == "ignore" && rng.gen_bool(0.6))
        })
        .collect();
    // Reorder supplementary fields within a sense, keeping example translations attached.
    for x in &row.labels {
        if !matches!(x.role.as_str(), "coll" | "pattern") {
            continue;
        }
        let Some(p) = x.parent else { continue };
        let Some(first) = order
            .iter()
            .position(|&k| row.labels[k].parent == Some(p) && row.labels[k].role == "ex")
        else {
            continue;
        };
        let at = order.iter().position(|&k| k == x.id).unwrap();
        if at > first && rng.gen_bool(if idx > 1 { 0.25 } else { 0.65 }) {
            order.remove(at);
            order.insert(first, x.id);
        }
    }
    let mut html = String::from("<article>");
    let mut labels = Vec::<Label>::new();
    let mut in_sense = false;
    let depth = rng.gen_range(0..3);
    html.push_str(&"<div>".repeat(depth));
    for (id, &i) in order.iter().enumerate() {
        let x = &row.labels[i];
        if nested && matches!(x.role.as_str(), "def" | "pos" | "phrase" | "idiom") {
            if in_sense {
                html.push_str("</section>");
                in_sense = false;
            }
            if x.role == "def" {
                html.push_str("<section>");
                in_sense = true;
            }
        }
        let text = escape(&x.text);
        let name = if rng.gen_bool(if idx > 1 { 0.96 } else { 0.85 }) {
            format!("x{}", rng.gen_range(1..90))
        } else {
            x.role.clone()
        };
        let example = matches!(x.role.as_str(), "ex" | "ex_zh");
        if group_examples && example {
            html.push_str("<div>");
        }
        html.push_str(&format!("<span class=\"{name}\">{text}</span>"));
        if group_examples && example {
            html.push_str("</div>");
        }
        let parent = x.parent.and_then(|p| order.iter().position(|&k| k == p));
        labels.push(Label {
            id,
            parent,
            ..x.clone()
        });
    }
    if in_sense {
        html.push_str("</section>");
    }
    html.push_str(&"</div>".repeat(depth));
    html.push_str("</article>");
    let made = Row {
        id: format!("{}+{idx}", row.id),
        word: row.word.clone(),
        family: row.family.clone(),
        html,
        labels,
    };
    validate(&made)?;
    Ok(made)
}
fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/v1/train.jsonl".to_string());
    let rows = read_rows(&path)?;
    ensure!(!rows.is_empty(), "no training records");
    let mut rng = ChaCha8Rng::seed_from_u64(191);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in rows {
        validate(&row)?;
        writeln!(out, "{}", serde_json::to_string(&row)?)?;
        let copies = std::env::args()
            .nth(2)
            .unwrap_or_else(|| "2".into())
            .parse::<usize>()?;
        for i in 0..copies {
            writeln!(
                out,
                "{}",
                serde_json::to_string(&variant(&row, i, &mut rng)?)?
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
