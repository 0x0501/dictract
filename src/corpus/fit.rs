//! Bounded-memory training. Shuffle source segments, then bucket windows by length.
use super::{dom, encode, Node, MAGIC, WIDTH, WINDOW};
use crate::{
    features::{Block, ROLES},
    net::{self, Batch, Edges, Net, LARGE, SEED},
    read_rows,
};
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{loss, AdamW, Optimizer, VarBuilder, VarMap};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    time::Instant,
};

pub const HOLDOUT: [usize; 5] = [17, 39, 43, 67, 27];
const CPU: &Device = &Device::Cpu;
const ROOT: &str = "data/corpus/weak";
fn batch_tokens() -> Result<usize> {
    let n = std::env::var("DICTRACT_BATCH_TOKENS")
        .or_else(|_| std::env::var("MDX_BATCH_TOKENS"))
        .map_or(Ok(512), |s| s.parse::<usize>())?;
    ensure!(
        n >= WINDOW,
        "DICTRACT_BATCH_TOKENS must be at least {WINDOW}"
    );
    Ok(n)
}
#[derive(Clone, Copy)]
struct Segment {
    book: usize,
    offset: u64,
    bytes: usize,
}

fn index(book: usize, rows: u64, nodes: u64) -> Result<Vec<Segment>> {
    read_index(book, rows, nodes).with_context(|| format!("indexing {ROOT}/{book:02}.bin"))
}

fn read_index(book: usize, rows: u64, nodes: u64) -> Result<Vec<Segment>> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(format!("{ROOT}/{book:02}.bin"))?);
    let size = r.get_ref().metadata()?.len();
    ensure!(
        size == 8 + rows * 8 + nodes * WIDTH as u64,
        "incomplete shard {book}"
    );
    let mut buf = [0; 8];
    r.read_exact(&mut buf)?;
    ensure!(&buf == MAGIC, "wrong data format");
    let (mut start, mut end) = (8u64, 8u64);
    let mut parts = vec![];
    for _ in 0..rows {
        r.read_exact(&mut buf)?;
        let n = u32::from_le_bytes(buf[4..].try_into()?) as u64;
        ensure!(n > 0 && n <= nodes);
        end += 8 + n * WIDTH as u64;
        r.seek_relative((n * WIDTH as u64) as i64)?;
        if end - start >= 100_000 || end == size {
            parts.push(Segment {
                book,
                offset: start,
                bytes: (end - start) as usize,
            });
            start = end;
        }
    }
    ensure!(end == size);
    Ok(parts)
}
#[derive(Clone)]
struct Window {
    nodes: Vec<Node>,
    base: usize,
    book: usize,
}
fn read_segment(r: &mut File, part: Segment, out: &mut Vec<Window>) -> Result<()> {
    r.seek(SeekFrom::Start(part.offset))?;
    let mut data = vec![0; part.bytes];
    r.read_exact(&mut data)?;
    let mut bytes = data.as_slice();
    while !bytes.is_empty() {
        let header = bytes.get(..8).context("bad record header")?;
        let n = u32::from_le_bytes(header[4..].try_into()?) as usize;
        let end = 8 + n * WIDTH;
        let (nodes, _) = bytes
            .get(8..end)
            .context("bad record length")?
            .as_chunks::<WIDTH>();
        for (i, chunk) in nodes.chunks(WINDOW).enumerate() {
            out.push(Window {
                nodes: chunk.to_vec(),
                base: i * WINDOW,
                book: part.book,
            });
        }
        bytes = &bytes[end..];
    }
    Ok(())
}
fn demos() -> Result<Vec<Window>> {
    let mut out = vec![];
    for row in read_rows("data/v1/varied.jsonl")? {
        let page = dom::parse(&row.html);
        if page.blocks.len() <= WINDOW
            && page.blocks.len() == row.labels.len()
            && page
                .blocks
                .iter()
                .zip(&row.labels)
                .all(|(a, b)| a.text == b.text)
        {
            out.push(Window {
                nodes: encode(&row.word, &page, &row.labels),
                base: 0,
                book: 0,
            });
        }
    }
    Ok(out)
}

pub(crate) struct Supervision {
    pub active: Vec<u32>,
    pub roles: Vec<u32>,
    pub links: Edges,
    pub edge_ids: Vec<u32>,
    pub targets: Vec<u32>,
}

struct CandleTrainer {
    vars: VarMap,
    net: Net,
    opt: AdamW,
}

enum Trainer {
    Candle(Box<CandleTrainer>),
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    Mlx(Box<crate::mlx::native::Training>),
}

impl Trainer {
    fn new(init: Option<&str>) -> Result<(Self, usize)> {
        let mut vars = VarMap::new();
        let net = Net::build_shape(VarBuilder::from_varmap(&vars, DType::F32, CPU), LARGE)?;
        let count = net::initialize(&vars)?;
        if let Some(path) = init {
            vars.load(path)?;
        }
        let backend = crate::mlx::requested()?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(kind) = backend {
            let trainer = crate::mlx::native::Training::new(kind, &vars)?;
            return Ok((Self::Mlx(Box::new(trainer)), count));
        }
        ensure!(backend.is_none(), "mlx-rs unavailable on this build");
        let opt = AdamW::new_lr(vars.all_vars(), 0.001)?;
        eprintln!("backend=cpu");
        Ok((
            Self::Candle(Box::new(CandleTrainer { vars, net, opt })),
            count,
        ))
    }

    fn save(&mut self, path: &str, mut status: Value) -> Result<()> {
        let temp = format!("{path}.tmp.safetensors");
        let backend = match self {
            Self::Candle(t) => {
                t.vars.save(&temp)?;
                "cpu"
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Self::Mlx(trainer) => {
                trainer.save(&temp)?;
                trainer.kind
            }
        };
        status["backend"] = json!(backend);
        status["batch_tokens"] = json!(batch_tokens()?);
        status["pid"] = json!(std::process::id());
        fs::rename(temp, path)?;
        let state = format!("{path}.json");
        fs::write(format!("{state}.tmp"), serde_json::to_vec_pretty(&status)?)?;
        fs::rename(format!("{state}.tmp"), state)?;
        Ok(())
    }
}

fn step(trainer: &mut Trainer, rows: &[Window], rng: &mut ChaCha8Rng, lr: f64) -> Result<f32> {
    let inputs = rows.iter().map(|w| w.nodes.as_slice()).collect::<Vec<_>>();
    let batch = Batch::corpus(&inputs, rng.gen_bool(0.18), rng.gen_bool(0.08))?;
    let mut active = vec![];
    let mut roles = vec![];
    let mut links = Edges::default();
    let mut targets = vec![];
    let mut edge_ids = vec![];
    for (a, w) in rows.iter().enumerate() {
        let offset = a * batch.stride;
        let mut path = Vec::new();
        let mut blocks = vec![];
        let mut names = vec![];
        for (i, x) in w.nodes.iter().enumerate() {
            let label = x[95] as usize;
            let name = ROLES.get(label).context("invalid role")?;
            names.push((*name).to_string());
            // Common-prefix lengths suffice to recover the tree distances used by the ranker.
            path.truncate(x[94] as usize);
            path.resize(x[13] as usize, i);
            blocks.push(Block {
                text: String::new(),
                tag: String::new(),
                hint: String::new(),
                parent_hint: String::new(),
                path: path.clone(),
            });
            active.push((offset + i) as u32);
            roles.push(label as u32);
            // Extra supervision for less frequent positive roles.
            if matches!(label, 4..=10) {
                active.push((offset + i) as u32);
                roles.push(label as u32)
            }
        }
        let first = links.choices.len();
        links.add(&blocks, &names, offset);
        for (idx, (i, ids)) in links.choices.iter().enumerate().skip(first) {
            if ids.len() < 2 {
                continue;
            }
            let parent = u32::from_le_bytes(w.nodes[*i][96..].try_into()?) as usize;
            if let Some(j) = ids.iter().position(|&j| w.base + j == parent) {
                edge_ids.push(idx as u32);
                targets.push(j as u32);
            }
        }
    }
    let labels = Supervision {
        active,
        roles,
        links,
        edge_ids,
        targets,
    };
    match trainer {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Trainer::Mlx(mlx) => mlx.train(&batch, labels, lr),
        Trainer::Candle(t) => t.train(&batch, labels, lr),
    }
}

impl CandleTrainer {
    fn train(&mut self, batch: &Batch, labels: Supervision, lr: f64) -> Result<f32> {
        let Supervision {
            active,
            roles,
            links,
            edge_ids,
            targets,
        } = labels;
        let Self { net, opt, .. } = self;
        opt.set_learning_rate(lr);
        let (h, y) = net.forward(batch)?;
        let n = active.len();
        let mut l = loss::cross_entropy(
            &y.index_select(&Tensor::from_vec(active, n, CPU)?, 0)?,
            &Tensor::from_vec(roles, n, CPU)?,
        )?;
        let m = targets.len();
        if m > 0 {
            let scores = net
                .links(&h, &links)?
                .index_select(&Tensor::from_vec(edge_ids, m, CPU)?, 0)?;
            l = (&l
                + (loss::cross_entropy(&scores, &Tensor::from_vec(targets, m, CPU)?)? * 0.35)?)?;
        }
        let value = l.to_scalar::<f32>()?;
        ensure!(value.is_finite(), "nonfinite training loss");
        opt.backward_step(&l)?;
        Ok(value)
    }
}

fn batches(
    rows: &mut [Window],
    rng: &mut ChaCha8Rng,
    tokens: usize,
) -> Vec<std::ops::Range<usize>> {
    rows.shuffle(rng);
    rows.sort_by_key(|w| w.nodes.len());
    let mut batch = vec![];
    let mut i = 0;
    for (j, row) in rows.iter().enumerate() {
        if (j + 1 - i) * row.nodes.len() > tokens || j - i == 96 * tokens.div_ceil(512) {
            batch.push(i..j);
            i = j;
        }
    }
    if i < rows.len() {
        batch.push(i..rows.len())
    }
    batch.shuffle(rng);
    batch
}

/// Adapt a v2 checkpoint with the additional labels and replay a balanced
/// sample of original pages. Book 67 is fully replaced by its revised labels.
pub fn adapt(out: &str, init: &str, epochs: usize) -> Result<()> {
    ensure!(
        epochs > 0 && out.ends_with(".safetensors") && out != init,
        "choose a separate output and at least one epoch"
    );
    let tokens = batch_tokens()?;
    let (mut trainer, _) = Trainer::new(Some(init))?;
    let path = "data/corpus/mono-extra.jsonl";
    let rows = read_rows(path)?;
    let mut extra = vec![];
    let mut pages = BTreeMap::<String, usize>::new();
    let mut translated = 0;
    for row in rows {
        let page = crate::validated_page(&row).with_context(|| format!("invalid {}", row.id))?;
        let has_translation = row
            .labels
            .iter()
            .any(|l| matches!(l.role.as_str(), "zh" | "ex_zh"));
        ensure!(
            has_translation == (row.family == "ja-bilingual-control"),
            "unexpected translation labels in {}",
            row.id
        );
        translated += usize::from(has_translation);
        *pages.entry(row.family).or_default() += 1;
        for (i, chunk) in encode(&row.word, &page, &row.labels)
            .chunks(WINDOW)
            .enumerate()
        {
            extra.push(Window {
                nodes: chunk.to_vec(),
                base: i * WINDOW,
                book: 0,
            });
        }
    }
    let blocks: usize = extra.iter().map(|w| w.nodes.len()).sum();
    let manifest: Vec<Value> =
        serde_json::from_reader(File::open(format!("{ROOT}/manifest.json"))?)?;
    let mut replay = vec![];
    for m in manifest {
        let book = m["book"].as_u64().context("bad book id")? as usize;
        if book == 67 {
            ensure!(
                m["pages"] == pages.get("ja-usage").copied().unwrap_or_default(),
                "missing Japanese usage pages"
            );
            continue;
        }
        let segments = index(
            book,
            m["pages"].as_u64().context("bad pages")?,
            m["blocks"].as_u64().context("bad blocks")?,
        )?;
        replay.push((File::open(format!("{ROOT}/{book:02}.bin"))?, segments));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut update = 0;
    let mut seen = BTreeMap::<usize, usize>::new();
    eprintln!("validated {pages:?} extra_blocks={blocks} bilingual={translated}");
    for epoch in 1..=epochs {
        let mut windows = extra.clone();
        for (file, segments) in &mut replay {
            for &segment in segments.choose_multiple(&mut rng, 3) {
                read_segment(file, segment, &mut windows)?;
            }
        }
        let ranges = batches(&mut windows, &mut rng, tokens);
        let mut loss = 0.;
        for (i, range) in ranges.iter().enumerate() {
            let chunk = &windows[range.clone()];
            let progress = ((epoch - 1) as f64 + i as f64 / ranges.len() as f64) / epochs as f64;
            let lr = 0.00015 * (1. - 0.75 * progress);
            loss += step(&mut trainer, chunk, &mut rng, lr)?;
            for w in chunk {
                *seen.entry(w.book).or_default() += w.nodes.len();
            }
            update += 1;
            if i % 100 == 0 {
                eprintln!(
                    "epoch={epoch} step={update} mean_loss={:.5}",
                    loss / (i + 1) as f32
                );
            }
        }
        ensure!(seen[&0] == epoch * blocks, "incomplete supplemental pass");
        let mean_loss = loss / ranges.len() as f32;
        trainer.save(
            out,
            json!({"stage":"adapt","initial":init,"epoch":epoch,"step":update,"seed":SEED,
            "extra_pages":pages,"bilingual_controls":translated,"blocks_by_book":seen,
            "extra_blocks_per_epoch":blocks,"mean_loss":mean_loss,"complete":epoch==epochs}),
        )?;
        eprintln!("epoch={epoch} step={update} mean_loss={mean_loss:.5} saved {out}");
    }
    Ok(())
}

pub fn run(out: &str, all: bool, steps: usize, init: Option<&str>, skip: usize) -> Result<()> {
    ensure!(
        skip == 0 || init.is_some(),
        "skipping updates requires an initial checkpoint"
    );
    ensure!(
        steps == 0 || steps > skip,
        "step limit must exceed the resume step"
    );
    ensure!(
        out.ends_with(".safetensors") && Some(out) != init,
        "choose separate checkpoint path"
    );
    let tokens = batch_tokens()?;
    let start = Instant::now();
    let manifest: Vec<Value> =
        serde_json::from_reader(File::open(format!("{ROOT}/manifest.json"))?)?;
    ensure!(!manifest.is_empty(), "empty corpus manifest");
    // Resolve the device and load the weights before scanning all shards.
    let (mut trainer, count) = Trainer::new(init)?;
    let mut files = BTreeMap::new();
    let mut segments = vec![];
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut total = 0;
    for m in manifest {
        let id = m["book"].as_u64().context("bad book id")? as usize;
        if !all && HOLDOUT.contains(&id) {
            continue;
        }
        let n = m["blocks"].as_u64().context("bad block count")?;
        total += n;
        let mut seg = index(id, m["pages"].as_u64().context("bad row count")?, n)?;
        seg.shuffle(&mut rng);
        segments.push(seg);
        files.insert(id, File::open(format!("{ROOT}/{id:02}.bin"))?);
    }
    // The first pass balances dictionaries. The all-source pass visits every record once.
    let mut order = vec![];
    if all {
        order.extend(segments.into_iter().flatten());
        order.shuffle(&mut rng);
    } else {
        loop {
            let idx = order.len();
            let mut sample = segments
                .iter_mut()
                .filter_map(|v| v.pop())
                .collect::<Vec<_>>();
            sample.shuffle(&mut rng);
            order.extend(sample);
            if order.len() == idx {
                break;
            }
        }
    }
    let mut demo = demos()?;
    eprintln!("parameters={count} layers={} hidden={} heads={} ffn={} all={all} blocks={total} demo={} books={:?}",LARGE.depth,LARGE.width,LARGE.heads,LARGE.ff,demo.len(),files.keys());
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 1);
    let mut update = 0usize;
    let mut seen = BTreeMap::<usize, u64>::new();
    let mut loss_sum = 0.;
    let mut interval = 0;
    let mut last = 0.;
    for group in order.chunks(40) {
        let mut windows = vec![];
        for &seg in group {
            read_segment(
                files.get_mut(&seg.book).context("unknown book")?,
                seg,
                &mut windows,
            )?;
        }
        if !demo.is_empty() {
            demo.shuffle(&mut rng);
            for w in demo.iter().take(if all { 24 } else { 96 }) {
                windows.push(Window {
                    nodes: w.nodes.clone(),
                    base: 0,
                    book: 0,
                });
            }
        }
        for range in batches(&mut windows, &mut rng, tokens) {
            update += 1;
            let chunk = &windows[range];
            for w in chunk {
                *seen.entry(w.book).or_default() += w.nodes.len() as u64
            }
            if update <= skip {
                continue;
            }
            let progress = seen.values().sum::<u64>() as f64 / total.max(1) as f64;
            let lr = if all {
                0.0006 * (1. - 0.88 * progress.min(1.))
            } else {
                0.0015 * (update as f64 / 80.).min(1.)
            };
            let mut mask = ChaCha8Rng::seed_from_u64(SEED + update as u64);
            last = step(&mut trainer, chunk, &mut mask, lr)?;
            loss_sum += last;
            interval += 1;
            if update == skip + 1 || update.is_multiple_of(50) || update == steps {
                eprintln!(
                    "step={update} mean_loss={:.5} tokens={} seconds={:.1} lr={lr:.6}",
                    loss_sum / interval as f32,
                    seen.values().sum::<u64>(),
                    start.elapsed().as_secs_f32()
                );
                loss_sum = 0.;
                interval = 0;
            }
            if update == skip + 1 || update.is_multiple_of(250) || update == steps {
                trainer.save(out, json!({"step":update,"blocks_by_book":seen,"all":all,"available_blocks":total,"parameters":count,"loss":last,"complete":false,"seed":SEED}),
                )?;
            }
            if update == steps {
                return Ok(());
            }
        }
    }
    ensure!(
        update > skip
            && seen
                .iter()
                .filter(|(id, _)| **id != 0)
                .map(|(_, n)| *n)
                .sum::<u64>()
                == total,
        "training coverage mismatch"
    );
    trainer.save(out, json!({"step":update,"blocks_by_book":seen,"all":all,"available_blocks":total,"parameters":count,"loss":last,"complete":true,"seed":SEED}),
    )?;
    eprintln!("completed {update} steps");
    Ok(())
}

/// Measure real forward/backward/AdamW steps without touching production files.
pub fn benchmark(model: &str, steps: usize) -> Result<Value> {
    ensure!(steps > 0);
    let tokens = batch_tokens()?;
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut data = demos()?;
    ensure!(!data.is_empty(), "no compatible training examples");
    let ranges = batches(&mut data, &mut rng, tokens);
    let (mut trainer, _) = Trainer::new(Some(model))?;
    let backend = match &trainer {
        Trainer::Candle(_) => "cpu",
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Trainer::Mlx(w) => w.kind,
    };
    let mut count = 0usize;
    let mut elapsed = std::time::Duration::ZERO;
    for (i, range) in ranges.iter().cycle().take(steps + 3).enumerate() {
        let rows = &data[range.clone()];
        let start = Instant::now();
        std::hint::black_box(step(&mut trainer, rows, &mut rng, 0.0001)?);
        if i >= 3 {
            elapsed += start.elapsed();
            count += rows.iter().map(|w| w.nodes.len()).sum::<usize>();
        }
    }
    Ok(
        json!({"backend":backend,"steps":steps,"batch_tokens":tokens,"blocks":count,
        "blocks_per_second":count as f64/elapsed.as_secs_f64(),
        "ms_per_step":1000.*elapsed.as_secs_f64()/steps as f64}),
    )
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn max_error(a: &Tensor, b: &Tensor) -> Result<f32> {
        Ok((a - b)?.abs()?.max_all()?.to_scalar()?)
    }

    #[test]
    #[ignore = "run via make parity on Apple Silicon"]
    fn mlx_parity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("parity.safetensors");
        let file = path.to_str().context("invalid temporary path")?;
        let vars = VarMap::new();
        let net = Net::build_shape(VarBuilder::from_varmap(&vars, DType::F32, CPU), LARGE)?;
        net::initialize(&vars)?;
        vars.save(file)?;
        let worker = Net::load(file)?;
        ensure!(matches!(worker, Net::Mlx(_)), "select an MLX backend");
        let mut windows = Vec::new();
        let mut edges = Edges::default();
        for row in read_rows("data/monolingual.jsonl")?.into_iter().take(2) {
            let page = crate::validated_page(&row)?;
            let roles = row
                .labels
                .iter()
                .map(|l| l.role.clone())
                .collect::<Vec<_>>();
            if !windows.is_empty() {
                edges.add(&page.blocks, &roles, page.blocks.len());
            }
            windows.push(Window {
                nodes: encode(&row.word, &page, &row.labels),
                base: 0,
                book: 0,
            });
        }
        let inputs = windows
            .iter()
            .map(|w| w.nodes.as_slice())
            .collect::<Vec<_>>();
        ensure!(inputs[0].len() < inputs[1].len());
        ensure!(edges
            .choices
            .iter()
            .any(|(_, candidates)| candidates.len() > 1));
        let batch = Batch::corpus(&inputs, false, false)?;
        let (h, y) = net.forward(&batch)?;
        let (h_mlx, y_mlx) = worker.forward(&batch)?;
        let logit_error = max_error(&y, &y_mlx)?;
        let link_error = max_error(&net.links(&h, &edges)?, &worker.links(&h_mlx, &edges)?)?;
        eprintln!("max role error={logit_error:.8} link error={link_error:.8}");
        ensure!(logit_error < 2e-4 && link_error < 2e-3);
        let initial = candle_core::safetensors::load(file, CPU)?;
        let opt = AdamW::new_lr(vars.all_vars(), 0.001)?;
        let mut cpu = Trainer::Candle(Box::new(CandleTrainer { vars, net, opt }));
        let (mut mlx, _) = Trainer::new(Some(file))?;
        ensure!(matches!(mlx, Trainer::Mlx(_)));
        // Start with no link targets, then update both heads and skip links again.
        for (i, n) in [1, 2, 1, 2].into_iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(SEED + i as u64);
            let lr = 0.0001;
            let a = step(&mut cpu, &windows[..n], &mut rng.clone(), lr)?;
            let b = step(&mut mlx, &windows[..n], &mut rng, lr)?;
            eprintln!("step={} cpu_loss={a:.8} mlx_loss={b:.8}", i + 1);
            ensure!((a - b).abs() < 5e-4);
        }
        mlx.save(file, json!({}))?;
        let saved = candle_core::safetensors::load(file, CPU)?;
        ensure!(saved.len() == initial.len());
        let Trainer::Candle(cpu) = cpu else {
            unreachable!()
        };
        // Reload the native checkpoint via the public inference path.
        let worker = Net::load(file)?;
        let (h, y) = cpu.net.forward(&batch)?;
        let (other_h, other_y) = worker.forward(&batch)?;
        let role_diff = max_error(&y, &other_y)?;
        let edge_diff = max_error(
            &cpu.net.links(&h, &edges)?,
            &worker.links(&other_h, &edges)?,
        )?;
        eprintln!("after training max role error={role_diff:.8} link error={edge_diff:.8}");
        ensure!(role_diff < 1e-3 && edge_diff < 2e-3);
        let mut max_mean = 0f32;
        for (name, var) in cpu.vars.data().lock().unwrap().iter() {
            let mut delta = (&saved[name] - var.as_tensor())?.abs()?;
            if name.ends_with(".qkv.bias") {
                // A uniform shift of every key cancels in softmax. Adam can
                // amplify roundoff in this analytically zero gradient.
                let d = LARGE.width;
                ensure!(delta.narrow(0, d, d)?.max_all()?.to_scalar::<f32>()? < 1e-3);
                delta = Tensor::cat(&[delta.narrow(0, 0, d)?, delta.narrow(0, 2 * d, d)?], 0)?;
            }
            let diff = delta.mean_all()?.to_scalar::<f32>()?;
            ensure!(diff < 1e-5, "parameter mismatch {name} {diff}");
            max_mean = max_mean.max(diff);
        }
        for layer in ["query", "edge2", "role", "char", "dom", "block0.qkv"] {
            let name = format!("mdx_node_v2.{layer}.weight");
            ensure!(
                max_error(&initial[&name], &saved[&name])? > 1e-6,
                "unchanged {name}"
            );
        }
        eprintln!("largest per-tensor mean weight difference={max_mean:.9}");
        Ok(())
    }
}
