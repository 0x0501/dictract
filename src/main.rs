mod workflow;
use anyhow::{bail, ensure, Context, Result};
use dictract::{inspect, read_rows, train, Extractor, Label, Row};
use serde_json::{json, Value};
use std::{collections::BTreeMap, io::BufRead, time::Instant};

const T: &str = "tests/fixtures/models/varied.safetensors";
const B: &str = "tests/fixtures/models/forest.json";

#[derive(Default)]
struct Stats {
    count: usize,
    pages_with_translation: usize,
    false_translation_pages: usize,
    untranslated_pages: usize,
    exact: usize,
    blocks: usize,
    correct: usize,
    review: usize,
    edges: usize,
    pred_edges: usize,
    tp: usize,
    // Per role: true occurrences, predicted occurrences, exact matches.
    roles: BTreeMap<String, [usize; 3]>,
}
impl Stats {
    fn add(&mut self, gold: &[Label], got: &[Label], review: bool) {
        self.count += 1;
        let translated =
            |ls: &[Label]| ls.iter().any(|l| matches!(l.role.as_str(), "zh" | "ex_zh"));
        let expected = translated(gold);
        let predicted = translated(got);
        self.pages_with_translation += usize::from(predicted);
        self.untranslated_pages += usize::from(!expected);
        self.false_translation_pages += usize::from(!expected && predicted);
        self.exact += usize::from(gold == got);
        self.review += usize::from(review);
        for (a, b) in gold.iter().zip(got) {
            self.blocks += 1;
            self.roles.entry(a.role.clone()).or_default()[0] += 1;
            self.roles.entry(b.role.clone()).or_default()[1] += 1;
            if a.role == b.role {
                self.correct += 1;
                self.roles.get_mut(&a.role).unwrap()[2] += 1;
            }
            self.edges += usize::from(a.parent.is_some());
            self.pred_edges += usize::from(b.parent.is_some());
            if let Some(p) = a.parent {
                self.tp += usize::from(
                    a.role == b.role && b.parent == Some(p) && gold[p].role == got[p].role,
                )
            }
        }
    }
    fn report(&self) -> Value {
        let f1 = |a: usize, b: usize, c: usize| 2. * c as f64 / (a + b).max(1) as f64;
        let role = self
            .roles
            .values()
            .map(|r| f1(r[0], r[1], r[2]))
            .sum::<f64>()
            / self.roles.len().max(1) as f64;
        let mut positive = [0; 3];
        let mut per_role = BTreeMap::new();
        for (r, &[gold, pred, tp]) in &self.roles {
            if r != "ignore" {
                positive[0] += gold;
                positive[1] += pred;
                positive[2] += tp;
            }
            per_role.insert(r,json!({"precision":tp as f64/pred.max(1) as f64,"recall":tp as f64/gold.max(1) as f64,"f1":f1(gold,pred,tp)}));
        }
        let [g, p, t] = positive;
        json!({"entries":self.count,"all_labels_and_links_correct":self.exact,"review":self.review,
           "pages_with_translation":self.pages_with_translation,
           "untranslated_gold_pages":self.untranslated_pages,
           "false_translation_pages":self.false_translation_pages,
           "positive_micro_f1":f1(g,p,t),"positive_precision":t as f64/p.max(1) as f64,
           "positive_recall":t as f64/g.max(1) as f64,"by_role":per_role,
           "typed_link_recall":self.tp as f64/self.edges.max(1) as f64,
           "typed_link_precision":self.tp as f64/self.pred_edges.max(1) as f64,
           "typed_link_counts":[self.edges,self.pred_edges,self.tp],
           "blocks":self.blocks,"role_accuracy":self.correct as f64/self.blocks as f64,
           "role_macro_f1":role,"typed_link_micro_f1":f1(self.edges,self.pred_edges,self.tp),
           "counts_gold_predicted_correct":self.roles})
    }
}
fn evaluate(path: &str, model: &Extractor) -> Result<Value> {
    let rows = read_rows(path)?;
    let mut groups = BTreeMap::<String, Stats>::new();
    let mut failures = vec![];
    let mut overall = Stats::default();
    for batch in rows.chunks(16) {
        for r in batch {
            model
                .validate_labels(r)
                .with_context(|| format!("invalid annotation {}", r.id))?;
        }
        for (r, (v, p)) in batch.iter().zip(model.predict_batch(batch, false)?) {
            let review = v["review"].as_array().is_some_and(|x| !x.is_empty());
            overall.add(&r.labels, &p, review);
            groups
                .entry(r.family.clone())
                .or_default()
                .add(&r.labels, &p, review);
            for (a, b) in r.labels.iter().zip(&p) {
                if a != b && failures.len() < 100 {
                    failures.push(json!({"id":r.id,"gold":a,"got":b}));
                }
            }
        }
    }
    let results: BTreeMap<_, _> = groups.iter().map(|(name, x)| (name, x.report())).collect();
    Ok(
        json!({"by_family":results,"overall":overall.report(),"errors":failures,"error_sample_limit":100}),
    )
}
fn bench(models: &[(&str, Extractor)], path: &str) -> Result<Value> {
    let data: Vec<_> = std::fs::read_to_string(path)?
        .lines()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .collect();
    ensure!(!data.is_empty(), "empty bench input");
    let mut samples = vec![vec![]; models.len()];
    let rounds = (600 / data.len()).max(2).next_multiple_of(2);
    for rep in 0..rounds + 2 {
        for (ri, line) in data.iter().enumerate() {
            for s in 0..models.len() {
                let k = (s + ri + rep) % models.len();
                let t = Instant::now();
                let r: Row = serde_json::from_str(std::hint::black_box(line))?;
                let y = models[k].1.predict(&r, false)?.0;
                std::hint::black_box(serde_json::to_vec(&y)?);
                if rep >= 2 {
                    samples[k].push(t.elapsed().as_nanos());
                }
            }
        }
    }
    let mut result = json!({});
    for ((name, _), xs) in models.iter().zip(&mut samples) {
        xs.sort_unstable();
        let q = |p: usize| xs[(xs.len() * p).div_ceil(100) - 1] as f64 / 1000.;
        result[*name] = json!({"runs":xs.len(),"p50_us":q(50),"p95_us":q(95)});
    }
    Ok(result)
}
fn benchmark_v2(path: &str, checkpoint: &str, steps: usize, batch_size: usize) -> Result<Value> {
    ensure!((1..=32).contains(&batch_size) && steps > 0);
    let training = dictract::corpus::fit::benchmark(checkpoint, steps)?;
    let model = Extractor::load(checkpoint)?;
    let data = std::fs::read_to_string(path)?;
    let inputs = data
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect::<Vec<_>>();
    ensure!(!inputs.is_empty());
    let measure = |n: usize| -> Result<Value> {
        let mut times = Vec::new();
        let mut lines = inputs.iter().cycle();
        for i in 0..steps + 3 {
            let start = Instant::now();
            let rows = lines
                .by_ref()
                .take(n)
                .map(|s| serde_json::from_str::<Row>(s))
                .collect::<serde_json::Result<Vec<_>>>()?;
            for (value, _) in model.predict_batch(&rows, false)? {
                std::hint::black_box(serde_json::to_vec(&value)?);
            }
            if i >= 3 {
                times.push(start.elapsed().as_secs_f64());
            }
        }
        times.sort_by(f64::total_cmp);
        Ok(
            json!({"batch_size":n,"pages_per_second":(steps*n) as f64/times.iter().sum::<f64>(),
          "p50_batch_ms":1000.*times[(steps-1)/2],"p95_batch_ms":1000.*times[(steps*95).div_ceil(100)-1]}),
        )
    };
    Ok(json!({"training":training, "single":measure(1)?, "batch":measure(batch_size)?}))
}

fn configure(model: Extractor, variant: &str) -> Result<Extractor> {
    match variant {
        // Existing scripts may still pass either legacy name.
        "" | "markup" | "monolingual" => Ok(model),
        "transfer" | "full" | "no-dom" | "no-char" | "neither" => {
            Ok(model.with_ablation(dictract::Ablation {
                mask_dom: matches!(variant, "no-dom" | "neither" | "transfer"),
                mask_char: matches!(variant, "no-char" | "neither"),
                network_only: variant != "transfer",
            }))
        }
        _ => bail!("unknown diagnostic variant"),
    }
}
fn default_weights() -> &'static str {
    for path in [
        "models/mono-corpus.safetensors",
        "models/mono-5000.safetensors",
    ] {
        if std::path::Path::new(path).is_file()
            && std::fs::read(format!("{path}.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                .is_some_and(|state| state["stage"] == "adapt" && state["complete"] == true)
        {
            return path;
        }
    }
    [
        "models/corpus.safetensors",
        "models/split.safetensors",
        "models/varied.safetensors",
    ]
    .into_iter()
    .find(|p| std::path::Path::new(p).is_file())
    .unwrap_or_else(|| {
        eprintln!("No local checkpoint. Using the bundled v2 test fixture (mono-5000).");
        "tests/fixtures/models/mono-5000.safetensors"
    })
}
fn main() -> Result<()> {
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).is_some_and(|s| s == "workflow") {
        return workflow::run(&argv[2..]);
    }
    // Tiny matrices generally benefit from one Rayon worker. Only the CLI sets a default.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "1");
    }
    let get = |n: usize, default: &'static str| argv.get(n).map(String::as_str).unwrap_or(default);
    let weights = |index: usize| match argv.get(index) {
        Some(path) => path.as_str(),
        None => default_weights(),
    };
    let mode = get(1, "demo");
    match mode {
        "train" => {
            let path = get(2, "data/v1/train.jsonl");
            let out = get(3, "models/retrained.safetensors");
            ensure!(
                path != out && out.ends_with(".safetensors"),
                "choose a .safetensors output"
            );
            train::fit(&read_rows(path)?, out, get(4, "40").parse()?)?;
            return Ok(());
        }
        "demo" => {
            let r: Row = serde_json::from_str(include_str!("../data/v1/help.jsonl"))?;
            let out = Extractor::load(get(2, T))?.predict(&r, false)?.0;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        "html" => {
            let input = get(2, "-");
            let html = if input == "-" {
                std::io::read_to_string(std::io::stdin().lock())?
            } else {
                std::fs::read_to_string(input)?
            };
            let model = configure(Extractor::load(weights(4))?, get(5, ""))?;
            let word = get(3, "");
            let out = model.extract(if word == "-" { "" } else { word }, &html)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        "predict" | "trace" | "inspect" => {
            let model = if mode == "inspect" {
                None
            } else {
                Some(configure(Extractor::load(weights(2))?, get(3, ""))?)
            };
            let size = std::env::var("DICTRACT_INFERENCE_BATCH")
                .or_else(|_| std::env::var("MDX_INFERENCE_BATCH"))
                .map_or(Ok(1), |s| s.parse::<usize>())?;
            ensure!((1..=32).contains(&size), "batch size must be 1..=32");
            let mut pending = Vec::new();
            let flush = |pending: &mut Vec<Row>| -> Result<()> {
                if let Some(model) = &model {
                    for (v, _) in model.predict_batch(pending, mode == "trace")? {
                        println!("{v}");
                    }
                    pending.clear();
                }
                Ok(())
            };
            for (i, l) in std::io::stdin().lock().lines().enumerate() {
                let l = l?;
                if l.trim().is_empty() {
                    continue;
                }
                let r: Row =
                    serde_json::from_str(&l).with_context(|| format!("input line {}", i + 1))?;
                if model.is_some() {
                    pending.push(r);
                    if pending.len() == size {
                        flush(&mut pending)?;
                    }
                } else {
                    println!("{}", inspect(r)?);
                }
            }
            flush(&mut pending)?;
        }
        "bench-v2" => {
            let report = benchmark_v2(
                get(2, "data/monolingual.jsonl"),
                weights(3),
                get(4, "30").parse()?,
                get(5, "32").parse()?,
            )?;
            println!("{report}");
        }
        "eval" | "compare" | "bench" => {
            let path = get(
                2,
                if mode == "bench" {
                    "data/v1/probe-input.jsonl"
                } else {
                    "data/v1/probe.jsonl"
                },
            );
            let mut model = Extractor::load(get(3, T))?;
            if mode == "eval" {
                model = configure(model, get(4, ""))?;
            }
            let results = if mode == "eval" {
                evaluate(path, &model)?
            } else {
                let base = Extractor::load_baseline(get(4, B))?;
                if mode == "bench" {
                    bench(&[("transformer", model), ("forest", base)], path)?
                } else {
                    json!({"transformer":evaluate(path,&model)?,"forest":evaluate(path,&base)?})
                }
            };
            println!("{}", serde_json::to_string_pretty(&results)?);
        }
        "help" | "--help" | "-h" => println!("{}", HELP),
        _ => bail!("unknown command, see --help"),
    }
    Ok(())
}

const HELP: &str = r#"Run in the directory containing Cargo.toml.
dictract demo [model]
dictract train [train.jsonl out.safetensors epochs]
dictract inspect < raw.jsonl
dictract html [entry.html|- [word|- [model]]]
dictract predict [model] < raw.jsonl
Translations are detected independently for each sense and example.
dictract trace [model [ablation]] < raw.jsonl
dictract eval [labeled.jsonl model [ablation]]
Optional diagnostics for trace and eval include transfer, full, no-dom, no-char, neither.
dictract compare [labeled.jsonl model forest]
dictract bench [input.jsonl model forest]
dictract bench-v2 [input.jsonl model steps batch_size]"#;
