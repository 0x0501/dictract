//! Candle transformer with optional MLX execution for the v2 architecture.
use crate::corpus::{Node, NUM, WINDOW};
use crate::features::{pair, Block, ROLES};
use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{
    embedding, linear, linear_no_bias, ops, Embedding, Linear, Module, VarBuilder, VarMap,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub const MAX: usize = 256;
const F: usize = 62;
const HEADS: usize = 4;
const EDGE: usize = 8;
pub(crate) const K: usize = 8;
#[derive(Clone, Copy, PartialEq)]
pub struct Shape {
    pub depth: usize,
    pub width: usize,
    pub heads: usize,
    pub ff: usize,
}
const DEMO: Shape = Shape {
    depth: 2,
    width: 32,
    heads: 4,
    ff: 64,
};
pub const LARGE: Shape = Shape {
    depth: 4,
    width: 64,
    heads: 8,
    ff: 192,
};
const CHAR: usize = 8;
const DOM: usize = 12;
const CPU: &Device = &Device::Cpu;
pub const SEED: u64 = 71;

// Normalize numeric features, keeping the same 62 inputs as the forest.
fn encode(x: &[i32]) -> [f32; F] {
    let mut out = [0f32; F];
    for (i, &v) in x.iter().enumerate() {
        out[i] = if v < 0 {
            -1.0
        } else {
            match i {
                2..=5 | 46 | 55 => v as f32 / 100.,
                11 | 49 | 58 => (v as f32).ln_1p() / 4.,
                12 => (v as f32).ln_1p() / 2.5,
                13 => v.min(16) as f32 / 8.,
                14 => v as f32 / 8.,
                15 => v as f32 / 10.,
                _ => v as f32,
            }
        };
    }
    out
}

#[derive(Clone)]
pub struct Batch {
    pub x: Tensor,
    demo_bias: Option<Tensor>,
    pub(crate) lengths: Vec<u32>,
    pub(crate) tokens: Option<(Tensor, Tensor)>,
    pub stride: usize,
}
impl Batch {
    pub fn new(rows: &[&[Vec<i32>]]) -> Result<Self> {
        let n = rows.iter().map(|x| x.len()).max().unwrap_or(0);
        ensure!(
            n > 0 && n <= MAX,
            "expected 1..={MAX} blocks per entry, got {n}"
        );
        let b = rows.len();
        let mut x = vec![0.; b * n * F];
        let mut bias = vec![0f32; b * HEADS * n * n];
        for (a, row) in rows.iter().enumerate() {
            for (i, f) in row.iter().enumerate() {
                let start = (a * n + i) * F;
                x[start..start + F].copy_from_slice(&encode(f));
            }
            // Signed relative position bias. Heads can attend locally, globally or to either side.
            for h in 0..HEADS {
                for i in 0..n {
                    for j in 0..n {
                        let delta = j as f32 - i as f32;
                        bias[((a * HEADS + h) * n + i) * n + j] = if j >= row.len() {
                            -1e4
                        } else {
                            match h {
                                0 => -0.65 * (delta + 1.).abs(),
                                1 => -0.65 * (delta - 1.).abs(),
                                2 => -0.18 * delta.abs(),
                                _ => 0.,
                            }
                        };
                    }
                }
            }
        }
        Ok(Self {
            x: Tensor::from_vec(x, (b, n, F), CPU)?,
            demo_bias: Some(Tensor::from_vec(bias, (b * HEADS, n, n), CPU)?),
            lengths: vec![],
            stride: n,
            tokens: None,
        })
    }
}

impl Batch {
    // Only the padding boundary changes by row. MLX receives one full
    // relative-position table at startup, then just the row lengths.
    pub(crate) fn corpus_bias(lengths: &[u32], n: usize) -> Vec<f32> {
        let b = lengths.len();
        let heads = LARGE.heads;
        let mut bias = vec![0f32; b * heads * n * n];
        for (a, &len) in lengths.iter().enumerate() {
            for h in 0..heads {
                for i in 0..n {
                    for j in 0..n {
                        let d = j as f32 - i as f32;
                        bias[((a * heads + h) * n + i) * n + j] = if j >= len as usize {
                            -1e4
                        } else {
                            match h {
                                0 => -1.3 * (d + 1.).abs(),
                                1 => -1.3 * (d - 1.).abs(),
                                2 => -0.35 * d.abs(),
                                3 => -0.15 * (d + 3.).abs(),
                                4 => -0.12 * j as f32,
                                5 => -0.3 * d.max(0.),
                                _ => 0.,
                            }
                        };
                    }
                }
            }
        }
        bias
    }

    pub fn corpus(rows: &[&[Node]], drop_dom: bool, drop_char: bool) -> Result<Self> {
        let n = rows.iter().map(|x| x.len()).max().unwrap_or(0);
        ensure!(n > 0 && n <= WINDOW, "invalid corpus window");
        let b = rows.len();
        let mut x = vec![0f32; b * n * NUM];
        let mut chars = vec![0u32; b * n * 8];
        let mut dom = vec![0u32; b * n * 4];
        for (a, row) in rows.iter().enumerate() {
            for (i, node) in row.iter().enumerate() {
                let pos = a * n + i;
                let dst = &mut x[pos * NUM..(pos + 1) * NUM];
                let raw: [i32; F] =
                    std::array::from_fn(|k| if node[k] == 255 { -1 } else { node[k] as i32 });
                dst[..F].copy_from_slice(&encode(&raw));
                for j in F..NUM {
                    dst[j] = node[j] as f32
                }
                let token = |i: usize| {
                    u16::from_le_bytes([node[NUM + i * 2], node[NUM + i * 2 + 1]]) as u32
                };
                if !drop_char {
                    for k in 0..8 {
                        chars[pos * 8 + k] = token(k)
                    }
                }
                if !drop_dom {
                    for k in 0..4 {
                        dom[pos * 4 + k] = token(8 + k)
                    }
                }
            }
        }
        Ok(Self {
            x: Tensor::from_vec(x, (b * n, NUM), CPU)?,
            stride: n,
            tokens: Some((
                Tensor::from_vec(chars, (b * n, 8), CPU)?,
                Tensor::from_vec(dom, (b * n, 4), CPU)?,
            )),
            demo_bias: None,
            lengths: rows.iter().map(|r| r.len() as u32).collect(),
        })
    }
}

// Use the differentiable LayerNorm implementation for both training and inference.
struct Norm {
    w: Tensor,
    b: Tensor,
}
impl Norm {
    fn new(v: VarBuilder, h: usize) -> Result<Self> {
        Ok(Self {
            w: v.get(h, "weight")?,
            b: v.get(h, "bias")?,
        })
    }
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        Ok(ops::layer_norm_slow(x, &self.w, &self.b, 1e-5)?)
    }
}
struct Encoder {
    shape: Shape,
    norm1: Norm,
    qkv: Linear,
    proj: Linear,
    norm2: Norm,
    up: Linear,
    down: Linear,
}
impl Encoder {
    fn new(v: VarBuilder, shape: Shape) -> Result<Self> {
        let h = shape.width;
        Ok(Self {
            shape,
            norm1: Norm::new(v.pp("norm1"), h)?,
            qkv: linear(h, 3 * h, v.pp("qkv"))?,
            proj: linear(h, h, v.pp("proj"))?,
            norm2: Norm::new(v.pp("norm2"), h)?,
            up: linear(h, shape.ff, v.pp("up"))?,
            down: linear(shape.ff, h, v.pp("down"))?,
        })
    }
    fn forward(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let (bh, n, _) = bias.dims3()?;
        let h = self.shape.width;
        let heads = self.shape.heads;
        let dh = h / heads;
        let b = bh / heads;
        let qkv = self.qkv.forward(&self.norm1.apply(x)?)?;
        let head = |i: usize| {
            qkv.narrow(1, h * i, h)?
                .contiguous()?
                .reshape((b, n, heads, dh))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((bh, n, dh))
        };
        let (q, k, v) = (head(0)?, head(1)?, head(2)?);
        let scores = (q.matmul(&k.t()?.contiguous()?)? / (dh as f64).sqrt())?;
        let a = ops::softmax(&(&scores + bias)?, D::Minus1)?;
        let ctx = a
            .matmul(&v)?
            .reshape((b, heads, n, dh))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b * n, h))?;
        let y = (x + self.proj.forward(&ctx)?)?;
        let ff = self.up.forward(&self.norm2.apply(&y)?)?.gelu()?;
        Ok((&y + self.down.forward(&ff)?)?)
    }
}

/// Only score up to eight type-compatible parents per child. Do not use gold IDs as features.
#[derive(Clone, Default)]
pub struct Edges {
    pub choices: Vec<(usize, Vec<usize>)>,
    pub(crate) left: Vec<u32>,
    pub(crate) right: Vec<u32>,
    pub(crate) raw: Vec<f32>,
    pub(crate) mask: Vec<f32>,
}
impl Edges {
    pub fn add(&mut self, b: &[Block], roles: &[String], offset: usize) {
        let mut by_role = std::collections::HashMap::<&str, Vec<usize>>::new();
        for (i, r) in roles.iter().enumerate() {
            by_role.entry(r).or_default().push(i);
        }
        for i in 0..roles.len() {
            let Some(ids) = crate::features::parent_kind(&roles[i]).and_then(|r| by_role.get(r))
            else {
                continue;
            };
            let pivot = ids.partition_point(|&j| j < i);
            let mut cand = ids[pivot.saturating_sub(K)..(pivot + K).min(ids.len())].to_vec();
            cand.sort_by_key(|&j| (i.abs_diff(j), j > i));
            cand.truncate(K);
            if cand.is_empty() {
                continue;
            }
            for p in 0..K {
                let j = cand.get(p).copied().unwrap_or(cand[0]);
                self.left.push((i + offset) as u32);
                self.right.push((j + offset) as u32);
                self.mask.push(if p < cand.len() { 0. } else { -1e4 });
                for (t, v) in pair(i, j, b, roles).into_iter().enumerate() {
                    self.raw.push(match t {
                        1 => (v as f32).ln_1p(),
                        3..=5 => (v as f32).min(12.) / 4.,
                        _ => v as f32,
                    });
                }
            }
            self.choices.push((i, cand));
        }
    }
}

pub(crate) enum Net {
    Candle(Box<CandleNet>),
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    Mlx(crate::mlx::native::Inference),
}

pub(crate) struct CandleNet {
    embeddings: Option<(Embedding, Embedding)>,
    input: Linear,
    layers: Vec<Encoder>,
    norm: Norm,
    role: Linear,
    query: Linear,
    key: Linear,
    edge1: Linear,
    edge2: Linear,
}
impl Net {
    pub fn build(v: VarBuilder) -> Result<Self> {
        Self::build_shape(v, DEMO)
    }
    pub fn build_shape(v: VarBuilder, shape: Shape) -> Result<Self> {
        let large = shape == LARGE;
        let v = v.pp(if large { "mdx_node_v2" } else { "mdx_node_v1" });
        let h = shape.width;
        let embeddings = if large {
            Some((
                embedding(4096, CHAR, v.pp("char"))?,
                embedding(2048, DOM, v.pp("dom"))?,
            ))
        } else {
            None
        };
        Ok(Self::Candle(Box::new(CandleNet {
            embeddings,
            input: linear(
                if large { NUM + 8 * CHAR + 4 * DOM } else { F },
                h,
                v.pp("input"),
            )?,
            layers: (0..shape.depth)
                .map(|i| Encoder::new(v.pp(format!("block{i}")), shape))
                .collect::<Result<_>>()?,
            norm: Norm::new(v.pp("norm"), h)?,
            role: linear(h, ROLES.len(), v.pp("role"))?,
            query: linear_no_bias(h, EDGE, v.pp("query"))?,
            key: linear_no_bias(h, EDGE, v.pp("key"))?,
            edge1: linear(13, 16, v.pp("edge1"))?,
            edge2: linear_no_bias(16, 1, v.pp("edge2"))?,
        })))
    }

    pub fn large(&self) -> bool {
        match self {
            Self::Candle(net) => net.embeddings.is_some(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Self::Mlx(_) => true,
        }
    }

    pub fn load(file: &str) -> Result<Self> {
        let tensors = candle_core::safetensors::load(file, CPU)?;
        let shape = if tensors.contains_key("mdx_node_v2.char.weight") {
            LARGE
        } else {
            DEMO
        };
        if shape == LARGE {
            let backend = crate::mlx::requested()?;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(kind) = backend {
                // Validate every name and shape with the same schema as the CPU loader.
                Self::build_shape(
                    VarBuilder::from_tensors(tensors.clone(), DType::F32, CPU),
                    shape,
                )?;
                return Ok(Self::Mlx(crate::mlx::native::Inference::new(
                    kind, tensors,
                )?));
            }
            ensure!(backend.is_none(), "mlx-rs unavailable on this build");
        }
        Self::build_shape(VarBuilder::from_tensors(tensors, DType::F32, CPU), shape)
    }

    pub fn forward(&self, batch: &Batch) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Candle(net) => net.forward(batch),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Self::Mlx(net) => net.forward(batch),
        }
    }

    pub fn links(&self, h: &Tensor, edges: &Edges) -> Result<Tensor> {
        ensure!(!edges.choices.is_empty(), "empty edge batch");
        match self {
            Self::Candle(net) => net.links(h, edges),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Self::Mlx(net) => net.links(h, edges),
        }
    }
}

impl CandleNet {
    fn forward(&self, batch: &Batch) -> Result<(Tensor, Tensor)> {
        let input = match (&self.embeddings, &batch.tokens) {
            (Some((ce, de)), Some((c, d))) => {
                let chars = (ce.forward(c)?.flatten_from(1)? * 4.)?;
                let dom = (de.forward(d)?.flatten_from(1)? * 5.)?;
                Tensor::cat(&[&batch.x, &chars, &dom], 1)?
            }
            (None, None) => batch.x.reshape(((), F))?,
            _ => anyhow::bail!("checkpoint and input schema mismatch"),
        };
        let bias = match &batch.demo_bias {
            Some(bias) => bias.clone(),
            None => {
                let n = batch.stride;
                Tensor::from_vec(
                    Batch::corpus_bias(&batch.lengths, n),
                    (batch.lengths.len() * LARGE.heads, n, n),
                    CPU,
                )?
            }
        };
        let mut h = self.input.forward(&input)?;
        for layer in &self.layers {
            h = layer.forward(&h, &bias)?
        }
        let h = self.norm.apply(&h)?;
        let logits = self.role.forward(&h)?;
        Ok((h, logits))
    }
    pub fn links(&self, h: &Tensor, e: &Edges) -> Result<Tensor> {
        let m = e.choices.len();
        let row = |proj: &Linear, ids: &[u32]| -> candle_core::Result<Tensor> {
            proj.forward(h)?
                .index_select(&Tensor::from_slice(ids, m * K, CPU)?, 0)
        };
        let q = row(&self.query, &e.left)?;
        let k = row(&self.key, &e.right)?;
        let compat = ((&q * &k)?.sum(1)? / 8.0)?;
        let raw = Tensor::from_slice(&e.raw, (m * K, 13), CPU)?;
        let s = self
            .edge2
            .forward(&self.edge1.forward(&raw)?.gelu()?)?
            .flatten_all()?;
        let mask = Tensor::from_slice(&e.mask, (m, K), CPU)?;
        Ok(((s + compat)?.reshape((m, K))? + mask)?)
    }
}

// Candle's CPU random initializers are replaced with a seeded and name-sorted Xavier pass.
pub fn initialize(vars: &VarMap) -> Result<usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let data = vars.data().lock().unwrap();
    let mut entries: Vec<_> = data.iter().collect();
    entries.sort_by_key(|e| e.0);
    let mut count = 0;
    for (name, p) in entries {
        let n = p.elem_count();
        let v = match p.dims() {
            [a, b] => {
                let r = (6.0f32 / (a + b) as f32).sqrt();
                (0..n).map(|_| rng.gen_range(-r..r)).collect::<Vec<_>>()
            }
            _ if name.ends_with("weight") => vec![1f32; n],
            _ => vec![0f32; n],
        };
        count += n;
        p.set(&Tensor::from_vec(v, p.shape().clone(), CPU)?)?;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_model_masks_padding_and_cannot_read_targets() -> Result<()> {
        let v = VarMap::new();
        let net = Net::build_shape(VarBuilder::from_varmap(&v, DType::F32, CPU), LARGE)?;
        assert_eq!(initialize(&v)?, 238140);
        let p = crate::corpus::dom::parse(include_str!("../data/entry.html"));
        let mut nodes = crate::corpus::encode("harbor", &p, &[]);
        let n = nodes.len();
        let (_, plain) = net.forward(&Batch::corpus(&[&nodes], false, false)?)?;
        for x in &mut nodes {
            x[95..].fill(255)
        }
        let (_, padded) =
            net.forward(&Batch::corpus(&[&nodes, &nodes.repeat(2)], false, false)?)?;
        let diff = (&plain - padded.narrow(0, 0, n)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-4, "changed with padding or label bytes {diff}");
        Ok(())
    }
    #[test]
    fn padded_and_unpadded_match() -> Result<()> {
        let model = Net::load("tests/fixtures/models/varied.safetensors")?;
        let rows = crate::read_rows("data/v1/train.jsonl")?;
        let input = |r: &crate::Row| -> Result<Vec<Vec<i32>>> {
            let (b, _) = crate::parse(&r.word, &r.html)?;
            Ok(crate::features::features(&r.word, &b))
        };
        let small = input(&rows[1])?;
        let big = input(&rows[0])?;
        assert!(small.len() < big.len());
        let single = Batch::new(&[&small])?;
        let both = Batch::new(&[&small, &big])?;
        let (_, a) = model.forward(&single)?;
        let (_, b) = model.forward(&both)?;
        let diff = (&a - b.narrow(0, 0, small.len())?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-4, "padding changes logits: {diff}");
        Ok(())
    }
}
