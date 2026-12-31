//! Extract structured entries from dictionary HTML.
//!
//! Load a checkpoint once with [`Extractor::load`]. Use [`Extractor::extract`]
//! for a single entry or [`Extractor::predict_batch`] for a batch of rows.
//! Each sense and example can have its own translations.

pub mod corpus;
mod features;
mod forest;
mod mlx;
mod net;
pub mod train;
use anyhow::{ensure, Context, Result};
use candle_nn::ops;
use features::*;
use net::{Batch, Edges, Net};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
const WEAK_ROLE: f32 = 0.65;

pub fn backend_name() -> Result<&'static str> {
    Ok(mlx::requested()?.unwrap_or("cpu"))
}
pub fn probe_backend() -> Result<()> {
    mlx::probe()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Label {
    pub id: usize,
    pub text: String,
    pub role: String,
    pub parent: Option<usize>,
}
#[derive(Serialize, Deserialize)]
pub struct Row {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub word: String,
    pub html: String,
    #[serde(default)]
    pub labels: Vec<Label>,
}
fn check(row: &Row, b: &[Block]) -> std::result::Result<Vec<String>, String> {
    if row.labels.len() != b.len() {
        return Err("label count differs from block count".into());
    }
    let roles: Vec<_> = row.labels.iter().map(|l| l.role.clone()).collect();
    for (i, l) in row.labels.iter().enumerate() {
        if l.id != i || l.text != b[i].text || !ROLES.contains(&l.role.as_str()) {
            return Err(format!(
                "check id, text or role at {i}: expected {:?}",
                b[i].text
            ));
        }
        match (parent_kind(&l.role), l.parent) {
            (Some(_), Some(j)) if candidates(i, &roles).contains(&j) => {}
            (None, None) => {}
            (Some("pos"), None) if !roles.iter().any(|r| r == "pos") => {}
            _ => {
                return Err(format!(
                    "check parent at {i}; require correct type within nearest 8 candidates"
                ))
            }
        }
    }
    Ok(roles)
}
fn children(ls: &[Label], r: &str, p: Option<usize>) -> Vec<usize> {
    ls.iter()
        .filter(|l| l.role == r && l.parent == p)
        .map(|l| l.id)
        .collect()
}
fn texts(ls: &[Label], r: &str, p: Option<usize>) -> Vec<String> {
    children(ls, r, p)
        .iter()
        .map(|&i| ls[i].text.clone())
        .collect()
}
fn example(ls: &[Label], e: usize) -> Value {
    json!({"text":ls[e].text,"translations":texts(ls,"ex_zh",Some(e))})
}

// No placeholder definition: keep usage that is only scoped to a heading
// together, including on pages with multiple homographs.
fn usage_entries(ls: &[Label]) -> Vec<Value> {
    let mut entries = vec![];
    let mut head = None;
    let mut pos = None;
    let mut start = 0;
    for end in ls
        .iter()
        .filter(|l| matches!(l.role.as_str(), "head" | "pos"))
        .map(|l| l.id)
        .chain(std::iter::once(ls.len()))
    {
        let group = &ls[start..end];
        let examples: Vec<_> = group
            .iter()
            .filter(|l| l.role == "ex")
            .map(|l| example(ls, l.id))
            .collect();
        let field = |role| {
            group
                .iter()
                .filter(|l| l.role == role)
                .map(|l| &l.text)
                .collect::<Vec<_>>()
        };
        let collocations = field("coll");
        let patterns = field("pattern");
        if pos.is_some() || !examples.is_empty() || !collocations.is_empty() || !patterns.is_empty()
        {
            entries.push(json!({"headword":head,"pos":pos,"senses":[],
                "usage":{"examples":examples,"patterns":patterns,"collocations":collocations,
                "idioms":field("idiom"),"phrases":field("phrase")}}));
        }
        if let Some(label) = ls.get(end) {
            if label.role == "head" {
                head = Some(&label.text);
                pos = None;
            } else {
                pos = Some(&label.text);
            }
            start = end + 1;
        }
    }
    entries
}
fn assemble(row: &Row, ls: &[Label], audio: Vec<String>, mut review: Vec<Value>) -> Value {
    let mut sections = vec![];
    let mut pos: Vec<_> = children(ls, "pos", None).into_iter().map(Some).collect();
    if !children(ls, "def", None).is_empty() {
        pos.push(None)
    }
    if !ls.iter().any(|l| l.role == "def") {
        review.push(json!({"reason":"no_definition"}));
    }
    for p in pos {
        let mut senses = vec![];
        for d in children(ls, "def", p) {
            let mut ex = vec![];
            for e in children(ls, "ex", Some(d)) {
                ex.push(example(ls, e));
            }
            senses.push(json!({"definition":ls[d].text,"translations":texts(ls,"zh",Some(d)),
              "examples":ex,"patterns":texts(ls,"pattern",Some(d)),"collocations":texts(ls,"coll",Some(d))}));
        }
        sections.push(json!({"pos":p.map(|i|ls[i].text.as_str()),"senses":senses}));
    }
    json!({"id":row.id,"family":row.family,"word":row.word,"headwords":texts(ls,"head",None),
        "ipa":texts(ls,"ipa",None),"entries":sections,"phrases":texts(ls,"phrase",None),
        "idioms":texts(ls,"idiom",None),"audio_refs":audio,"review":review})
}
pub fn read_rows(path: &str) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    let mut ids = std::collections::HashSet::new();
    for (i, line) in std::fs::read_to_string(path)?.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: Row =
            serde_json::from_str(line).with_context(|| format!("{path} line {}", i + 1))?;
        ensure!(ids.insert(row.id.clone()), "duplicate id {}", row.id);
        rows.push(row);
    }
    ensure!(!rows.is_empty(), "empty file");
    Ok(rows)
}
fn parse(word: &str, html: &str) -> Result<(Vec<Block>, Vec<String>)> {
    ensure!(!word.trim().is_empty(), "missing word");
    let (blocks, audio) = scan(html).map_err(anyhow::Error::msg)?;
    ensure!(
        blocks.len() <= net::MAX,
        "{} blocks exceeds limit of {}. Split at a sense boundary first.",
        blocks.len(),
        net::MAX
    );
    Ok((blocks, audio))
}
pub fn inspect(mut row: Row) -> Result<Value> {
    let (b, _) = parse(&row.word, &row.html)?;
    row.labels = b
        .iter()
        .enumerate()
        .map(|(i, x)| Label {
            id: i,
            text: x.text.clone(),
            role: "?".into(),
            parent: None,
        })
        .collect();
    Ok(json!(row))
}
pub fn validate(row: &Row) -> Result<()> {
    let (b, _) = parse(&row.word, &row.html)?;
    check(row, &b).map_err(anyhow::Error::msg)?;
    Ok(())
}
fn argmax(ps: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..ps.len() {
        if ps[i] > ps[best] {
            best = i
        }
    }
    best
}
fn validated_page(row: &Row) -> Result<corpus::dom::Page> {
    let page = corpus::dom::parse(&row.html);
    ensure!(
        page.blocks.len() == row.labels.len() && !row.labels.is_empty(),
        "v2 label count mismatch"
    );
    for (i, (block, l)) in page.blocks.iter().zip(&row.labels).enumerate() {
        ensure!(
            l.text == block.text && l.id == i && ROLES.contains(&l.role.as_str()),
            "wrong block {i}"
        );
        if let Some(j) = l.parent {
            ensure!(
                row.labels
                    .get(j)
                    .is_some_and(|p| Some(p.role.as_str()) == parent_kind(&l.role)),
                "bad parent at {i}"
            );
        }
    }
    Ok(page)
}

enum Engine {
    Transformer(Net),
    Forest(forest::Model),
}
#[derive(Default, Clone, Copy)]
pub struct Ablation {
    pub mask_dom: bool,
    pub mask_char: bool,
    pub network_only: bool,
}
pub struct Extractor {
    engine: Engine,
    ablation: Ablation,
}
impl Extractor {
    pub fn with_ablation(mut self, mask: Ablation) -> Self {
        self.ablation = mask;
        self
    }
    pub fn validate_labels(&self, row: &Row) -> Result<()> {
        if !matches!(&self.engine, Engine::Transformer(net) if net.large()) {
            return validate(row);
        }
        validated_page(row).map(|_| ())
    }
    pub fn load(path: &str) -> Result<Self> {
        Ok(Self {
            engine: Engine::Transformer(Net::load(path)?),
            ablation: Ablation::default(),
        })
    }
    pub fn load_baseline(path: &str) -> Result<Self> {
        Ok(Self {
            engine: Engine::Forest(forest::Model::load(path).map_err(anyhow::Error::msg)?),
            ablation: Ablation::default(),
        })
    }
    /// Extract one entry. Each sense and example can have zero or more translations.
    pub fn extract(&self, word: &str, html: &str) -> Result<Value> {
        let row = Row {
            id: word.to_string(),
            family: String::new(),
            word: word.to_string(),
            html: html.to_string(),
            labels: vec![],
        };
        Ok(self.predict(&row, false)?.0)
    }
    pub fn predict(&self, row: &Row, trace: bool) -> Result<(Value, Vec<Label>)> {
        self.predict_batch(std::slice::from_ref(row), trace)?
            .pop()
            .context("empty prediction")
    }

    /// Evaluate independent entries together, retaining input order and local parent IDs.
    pub fn predict_batch(&self, rows: &[Row], trace: bool) -> Result<Vec<(Value, Vec<Label>)>> {
        let large = matches!(&self.engine,Engine::Transformer(net) if net.large());
        let mut result = Vec::with_capacity(rows.len());
        for batch in rows.chunks(if large { 32 } else { 1 }) {
            let mut pages = batch
                .iter()
                .map(|row| ScoredPage::new(row, large))
                .collect::<Result<Vec<_>>>()?;
            match &self.engine {
                Engine::Transformer(net) => self.score(net, &mut pages)?,
                Engine::Forest(model) => {
                    for item in &mut pages {
                        let blocks = &item.page.blocks;
                        for x in features(&item.row.word, blocks) {
                            let p = model.role.scores(&x);
                            let best = (0..p.len())
                                .reduce(|i, j| if p[j] > p[i] { j } else { i })
                                .unwrap();
                            item.roles.push(model.role.classes[best].clone());
                            item.scores.push(p[best] as f32);
                        }
                        for (i, list) in item.links.iter_mut().enumerate() {
                            for j in candidates(i, &item.roles) {
                                list.push((
                                    j,
                                    model.link.scores(&pair(i, j, blocks, &item.roles))[1] as f32,
                                ));
                            }
                        }
                    }
                }
            }
            for page in pages {
                result.push(page.finish(trace, large)?);
            }
        }
        Ok(result)
    }

    fn score(&self, net: &Net, pages: &mut [ScoredPage<'_>]) -> Result<()> {
        let (hidden, logits) = if net.large() {
            let windows: Vec<_> = pages
                .iter()
                .flat_map(|p| p.nodes.chunks(corpus::WINDOW))
                .collect();
            let mut hidden = vec![];
            let mut output = vec![];
            for group in windows.chunks(32) {
                let batch = Batch::corpus(group, self.ablation.mask_dom, self.ablation.mask_char)?;
                let (h, y) = net.forward(&batch)?;
                for (i, window) in group.iter().enumerate() {
                    hidden.push(h.narrow(0, i * batch.stride, window.len())?);
                    output.push(y.narrow(0, i * batch.stride, window.len())?);
                }
            }
            (
                candle_core::Tensor::cat(&hidden, 0)?,
                candle_core::Tensor::cat(&output, 0)?,
            )
        } else {
            let item = &pages[0];
            net.forward(&Batch::new(&[&features(
                &item.row.word,
                &item.page.blocks,
            )])?)?
        };
        let probabilities = ops::softmax(&logits, 1)?.to_vec2::<f32>()?;
        let mut edges = Edges::default();
        let mut end_indices = vec![];
        let mut offset = 0;
        for item in pages.iter_mut() {
            let end = offset + item.page.blocks.len();
            let p = &probabilities[offset..end];
            for ps in p {
                let k = argmax(ps);
                item.roles.push(ROLES[k].into());
                item.scores.push(ps[k]);
            }
            if net.large() && !self.ablation.network_only {
                item.decisions = corpus::decode::constrain(
                    &item.page,
                    &item.word,
                    &mut item.roles,
                    p,
                    &mut item.scores,
                    (!self.ablation.mask_dom).then_some((net, item.nodes.as_slice())),
                )?;
            }
            // Offsets index the combined hidden tensor. Candidate IDs stay page-local.
            edges.add(&item.page.blocks, &item.roles, offset);
            end_indices.push(edges.choices.len());
            offset = end;
        }
        // A single compatible parent always has probability one.
        let scores = if edges.choices.iter().any(|(_, ids)| ids.len() > 1) {
            Some(ops::softmax(&net.links(&hidden, &edges)?, 1)?.to_vec2::<f32>()?)
        } else {
            None
        };
        let mut start = 0;
        for (item, end) in pages.iter_mut().zip(end_indices) {
            for idx in start..end {
                let (i, ids) = &edges.choices[idx];
                item.links[*i] = ids
                    .iter()
                    .enumerate()
                    .map(|(j, &parent)| (parent, scores.as_ref().map_or(1., |s| s[idx][j])))
                    .collect();
            }
            if net.large() && !self.ablation.network_only {
                corpus::decode::scope_links(&item.page.blocks, &item.roles, &mut item.links);
            }
            start = end;
        }
        Ok(())
    }
}

struct ScoredPage<'a> {
    row: &'a Row,
    page: corpus::dom::Page,
    nodes: Vec<corpus::Node>,
    word: String,
    roles: Vec<String>,
    scores: Vec<f32>,
    links: Vec<Vec<(usize, f32)>>,
    decisions: Vec<corpus::decode::Decision>,
}

impl<'a> ScoredPage<'a> {
    fn new(row: &'a Row, large: bool) -> Result<Self> {
        let (page, nodes, word) = if large {
            ensure!(
                !row.html.trim_start().starts_with("@@@LINK="),
                "resolve MDX redirect first"
            );
            ensure!(row.html.len() <= 16 * 1024 * 1024, "HTML exceeds 16 MiB");
            let p = corpus::dom::parse(&row.html);
            ensure!(!p.blocks.is_empty(), "no text blocks");
            ensure!(p.blocks.len() <= 100_000, "too many text blocks");
            let word = if row.word.trim().is_empty() {
                p.blocks
                    .iter()
                    .find(|b| {
                        b.hint.split_whitespace().any(|s| {
                            matches!(
                                s,
                                "headword" | "hw" | "hwd" | "lemma" | "orth" | "h1" | "h2" | "h3"
                            )
                        })
                    })
                    .map_or("", |b| b.text.as_str())
            } else {
                &row.word
            };
            // The initial block is a useful model feature but may itself be a
            // definition or an example in a fragment with no visible title.
            let feature_word = if word.is_empty() {
                &p.blocks[0].text
            } else {
                word
            };
            let nodes = corpus::encode(feature_word, &p, &[]);
            let word = word.to_owned();
            (p, nodes, word)
        } else {
            let (blocks, audio) = parse(&row.word, &row.html)?;
            (
                corpus::dom::Page {
                    blocks,
                    audio,
                    context: vec![],
                },
                vec![],
                row.word.clone(),
            )
        };
        let n = page.blocks.len();
        Ok(Self {
            row,
            page,
            nodes,
            word,
            roles: Vec::with_capacity(n),
            scores: Vec::with_capacity(n),
            links: vec![vec![]; n],
            decisions: vec![corpus::decode::Decision::default(); n],
        })
    }
    fn finish(self, trace: bool, large: bool) -> Result<(Value, Vec<Label>)> {
        let Self {
            row,
            page,
            roles,
            scores,
            mut links,
            decisions,
            ..
        } = self;
        let b = page.blocks.as_slice();
        let mut ls = Vec::new();
        let mut review = vec![];
        let mut detail = vec![];
        for (i, list) in links.iter_mut().enumerate() {
            list.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top = list.first().copied();
            let r = &roles[i];
            let label = Label {
                id: i,
                text: b[i].text.clone(),
                role: r.clone(),
                parent: top.map(|x| x.0),
            };
            let mut issues = vec![];
            let decision = decisions[i];
            if decision.markup_override {
                issues.push("markup_override");
            }
            if decision.translation_changed {
                issues.push("translation_recheck");
            }
            if scores[i] < WEAK_ROLE {
                issues.push("weak_role")
            }
            if let Some(kind) = parent_kind(r) {
                if kind != "pos" && top.is_none() {
                    issues.push("missing_parent")
                }
                if let Some((_, p)) = top {
                    if p < 0.55 || (list.len() > 1 && p - list[1].1 < 0.1) {
                        issues.push("weak_link")
                    }
                }
            }
            if !issues.is_empty() {
                review.push(json!({"block":label,"issues":issues,"score":scores[i],"link_score":top.map(|x|x.1)}));
            }
            if trace {
                detail.push(json!({"label":label,"score":scores[i],"markup_override":decision.markup_override,
                    "translation_rechecked":decision.rechecked,"link_score":top.map(|x|x.1)}));
            }
            ls.push(label);
        }
        let mut out = assemble(row, &ls, page.audio, review);
        if large {
            if !roles.iter().any(|s| s == "def")
                && roles
                    .iter()
                    .any(|s| matches!(s.as_str(), "ex" | "coll" | "pattern"))
            {
                out["entries"] = json!(usage_entries(&ls));
            }
            if row.word.trim().is_empty() {
                out["word"] = out["headwords"][0].clone();
            }
            out["unattached"] = json!(ls
                .iter()
                .filter(|l| {
                    matches!(l.role.as_str(), "zh" | "ex" | "ex_zh" | "coll" | "pattern")
                        && (l.parent.is_none()
                            || (l.role == "ex_zh"
                                && l.parent.is_some_and(|j| ls[j].parent.is_none())))
                })
                .collect::<Vec<_>>());
        }
        if trace {
            out["trace"] = json!(detail)
        }
        Ok((out, ls))
    }
}
