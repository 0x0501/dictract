use super::{
    checked_stream,
    graph::{indices, Attention, Features, LinkFeatures, Weights, PREFIX},
};
use crate::{corpus::fit::Supervision, net::Batch};
use anyhow::{ensure, Context, Result};
use candle_nn::{ParamsAdamW, VarMap};
use mlx_rs::{
    error::Result as Mx,
    losses::{CrossEntropy, LossReduction},
    transforms::{eval, value_and_grad_with_argnums},
    with_stream, Array, Stream,
};
use std::collections::{BTreeMap, HashMap};

// Pack each group contiguously so AdamW uses a fixed number of array
// operations per step. A batch without ranking targets leaves that group
// untouched, including weight decay and both moments.
struct Group {
    layout: Vec<(String, Vec<i32>)>,
    splits: Vec<i32>,
    weights: Array,
    first: Array,
    second: Array,
}

impl Group {
    fn new(vars: BTreeMap<String, candle_core::Tensor>) -> Result<Self> {
        ensure!(!vars.is_empty(), "empty MLX parameter group");
        let mut layout = Vec::new();
        let mut splits = Vec::new();
        let mut flat = Vec::new();
        for (name, value) in vars {
            if !flat.is_empty() {
                splits.push(i32::try_from(flat.len())?);
            }
            let shape = value
                .dims()
                .iter()
                .copied()
                .map(i32::try_from)
                .collect::<Result<_, _>>()?;
            flat.extend(value.flatten_all()?.to_vec1::<f32>()?);
            layout.push((name, shape));
        }
        let shape = [i32::try_from(flat.len())?];
        Ok(Self {
            layout,
            splits,
            weights: Array::from_slice(&flat, &shape),
            first: Array::zeros::<f32>(&shape)?,
            second: Array::zeros::<f32>(&shape)?,
        })
    }

    fn unpack(&self, flat: &Array, out: &mut HashMap<String, Array>) -> Mx<()> {
        let pieces = flat.split_at_indices(&self.splits, 0)?;
        for ((name, shape), part) in self.layout.iter().zip(pieces) {
            out.insert(name.clone(), part.reshape(shape)?);
        }
        Ok(())
    }

    // Match Candle's bias-corrected AdamW, including epsilon placement.
    fn update(&mut self, gradient: &Array, step: i32, lr: f64) -> Mx<()> {
        let p = ParamsAdamW::default();
        let scalar = |n: f64| Array::from_f32(n as f32);
        let moment = |previous: &Array, g: &Array, beta: f64| {
            previous
                .multiply(scalar(beta))?
                .add(g.multiply(scalar(1. - beta))?)
        };
        self.first = moment(&self.first, gradient, p.beta1)?;
        self.second = moment(&self.second, &gradient.square()?, p.beta2)?;
        let corrected = |m: &Array, beta: f64| m.multiply(scalar(1. / (1. - beta.powi(step))));
        let m = corrected(&self.first, p.beta1)?;
        let v = corrected(&self.second, p.beta2)?;
        let delta = m
            .divide(v.sqrt()?.add(scalar(p.eps))?)?
            .multiply(scalar(lr))?;
        self.weights = self
            .weights
            .multiply(scalar(1. - lr * p.weight_decay))?
            .subtract(delta)?;
        Ok(())
    }

    fn state(&self) -> [&Array; 3] {
        [&self.weights, &self.first, &self.second]
    }
}

pub(crate) struct Training {
    pub(crate) kind: &'static str,
    stream: Stream,
    attention: Attention,
    encoder: Group,
    ranker: Group,
    step: i32,
}

impl Training {
    pub(crate) fn new(kind: &'static str, vars: &VarMap) -> Result<Self> {
        let stream = checked_stream(kind)?;
        let mut encoder = BTreeMap::new();
        let mut ranker = BTreeMap::new();
        for (name, v) in vars
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("poisoned variable map"))?
            .iter()
        {
            let key = name
                .strip_prefix(PREFIX)
                .context("expected a v2 parameter")?;
            let group = match key.split('.').next() {
                Some("query" | "key" | "edge1" | "edge2") => &mut ranker,
                _ => &mut encoder,
            };
            group.insert(key.to_owned(), v.as_tensor().clone());
        }
        with_stream(&stream, || {
            Ok(Self {
                kind,
                stream: stream.clone(),
                attention: Attention::new(),
                encoder: Group::new(encoder)?,
                ranker: Group::new(ranker)?,
                step: 0,
            })
        })
    }

    pub(crate) fn train(&mut self, batch: &Batch, labels: Supervision, lr: f64) -> Result<f32> {
        with_stream(&self.stream, || {
            let input = Features::new(batch, &self.attention)?;
            let active = indices(&labels.active);
            let roles = indices(&labels.roles);
            let ranking = (!labels.targets.is_empty()).then(|| {
                (
                    LinkFeatures::new(&labels.links),
                    indices(&labels.edge_ids),
                    indices(&labels.targets),
                )
            });
            let ce = CrossEntropy {
                weights: None,
                axis: -1,
                label_smoothing: 0.,
                reduction: LossReduction::Mean,
            };
            let loss = |params: &[Array]| -> Mx<Vec<Array>> {
                let mut weights = Weights(HashMap::new());
                self.encoder.unpack(&params[0], &mut weights.0)?;
                let (h, logits) = weights.forward(&input)?;
                let mut value = ce.apply(logits.take_axis(&active, 0)?, &roles)?;
                if let Some((edges, ids, targets)) = &ranking {
                    self.ranker.unpack(&params[1], &mut weights.0)?;
                    let scores = weights.links(&h, edges)?.take_axis(ids, 0)?;
                    value =
                        value.add(ce.apply(scores, targets)?.multiply(Array::from_f32(0.35))?)?;
                }
                Ok(vec![value])
            };
            let params = [self.encoder.weights.clone(), self.ranker.weights.clone()];
            let n = if ranking.is_some() { 2 } else { 1 };
            let (values, grads) = value_and_grad_with_argnums(loss, &[0, 1][..n])(&params[..n])?;
            ensure!(
                values.len() == 1 && grads.len() == n,
                "invalid MLX gradient count"
            );
            self.step += 1;
            self.encoder.update(&grads[0], self.step, lr)?;
            if let Some(g) = grads.get(1) {
                self.ranker.update(g, self.step, lr)?;
            }
            eval(
                values
                    .iter()
                    .chain(self.encoder.state())
                    .chain(self.ranker.state()),
            )?;
            let loss = values[0].try_item_exact::<f32>()?;
            ensure!(loss.is_finite(), "nonfinite MLX training loss");
            Ok(loss)
        })
    }

    pub(crate) fn save(&self, path: &str) -> Result<()> {
        with_stream(&self.stream, || {
            let mut weights = HashMap::new();
            self.encoder.unpack(&self.encoder.weights, &mut weights)?;
            self.ranker.unpack(&self.ranker.weights, &mut weights)?;
            let named = weights
                .into_iter()
                .map(|(key, v)| (format!("{PREFIX}{key}"), v));
            Array::save_safetensors(named, None, path)?;
            Ok(())
        })
    }
}
