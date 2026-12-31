use crate::{check, features::*, net::*, parse, Row};
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{loss, AdamW, Optimizer, VarBuilder, VarMap};
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

struct Item {
    b: Vec<Block>,
    x: Vec<Vec<i32>>,
    roles: Vec<String>,
    targets: Vec<u32>,
    parents: Vec<Option<usize>>,
}
pub fn fit(data: &[Row], out: &str, epochs: usize) -> Result<()> {
    ensure!(epochs > 0 && !data.is_empty(), "empty training run");
    let mut entries = vec![];
    for r in data {
        let (b, _) = parse(&r.word, &r.html).with_context(|| r.id.clone())?;
        let roles = check(r, &b)
            .map_err(anyhow::Error::msg)
            .with_context(|| r.id.clone())?;
        let targets = roles
            .iter()
            .map(|r| ROLES.iter().position(|s| *s == r).unwrap() as u32)
            .collect();
        entries.push(Item {
            x: features(&r.word, &b),
            b,
            roles,
            targets,
            parents: r.labels.iter().map(|l| l.parent).collect(),
        });
    }
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 1);
    let mut order = (0..entries.len()).collect::<Vec<usize>>();
    let vars = VarMap::new();
    let cpu = &Device::Cpu;
    let net = Net::build(VarBuilder::from_varmap(&vars, DType::F32, cpu))?;
    let count = initialize(&vars)?;
    eprintln!(
        "{} entries / {} parameters / CPU / seed {}",
        data.len(),
        count,
        SEED
    );
    let mut opt = AdamW::new_lr(vars.all_vars(), 0.003)?;
    let start = std::time::Instant::now();
    for epoch in 0..epochs {
        let mut total = 0.;
        let mut steps = 0;
        order.shuffle(&mut rng);
        if epoch == epochs * 3 / 4 {
            opt.set_learning_rate(0.0008);
        }
        for idx in order.chunks(8) {
            let chunk: Vec<_> = idx.iter().map(|&i| &entries[i]).collect();
            let rows = chunk.iter().map(|it| it.x.as_slice()).collect::<Vec<_>>();
            let batch = Batch::new(&rows)?;
            let mut active = vec![];
            let mut roles = vec![];
            let mut edges = Edges::default();
            let mut targets = vec![];
            for (a, item) in chunk.iter().enumerate() {
                let offset = a * batch.stride;
                active.extend((offset..offset + item.b.len()).map(|i| i as u32));
                roles.extend_from_slice(&item.targets);
                let n = edges.choices.len();
                edges.add(&item.b, &item.roles, offset);
                for (i, ids) in &edges.choices[n..] {
                    let j = ids
                        .iter()
                        .position(|&j| Some(j) == item.parents[*i])
                        .context("invalid parent")?;
                    targets.push(j as u32);
                }
            }
            let (h, logits) = net.forward(&batch)?;
            let len = active.len();
            let ids = Tensor::from_vec(active, len, cpu)?;
            let pred = logits.index_select(&ids, 0)?;
            let mut l = loss::cross_entropy(&pred, &Tensor::from_vec(roles, len, cpu)?)?;
            if !targets.is_empty() {
                let logits = net.links(&h, &edges)?;
                let y = Tensor::from_slice(&targets, targets.len(), cpu)?;
                l = (&l + (loss::cross_entropy(&logits, &y)? * 0.55)?)?;
            }
            let val = l.to_scalar::<f32>()?;
            ensure!(val.is_finite(), "non-finite loss");
            total += val;
            steps += 1;
            opt.backward_step(&l)?;
        }
        if epoch == 0 || (epoch + 1) % 5 == 0 || epoch + 1 == epochs {
            eprintln!(
                "epoch {:>3} mean loss {:.5} elapsed {:.2}s",
                epoch + 1,
                total / steps as f32,
                start.elapsed().as_secs_f32()
            );
        }
    }
    vars.save(out)?;
    Ok(())
}
