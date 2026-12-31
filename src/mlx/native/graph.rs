//! Shared v2 forward graph for inference and differentiation.
use crate::{
    corpus::WINDOW,
    net::{Batch, Edges, K, LARGE},
};
use anyhow::{Context, Result};
use candle_core::{DType, Tensor};
use mlx_rs::{
    error::{Exception, Result as Mx},
    fast, nn,
    ops::{self, indexing::TryIndexOp},
    Array,
};
use std::collections::HashMap;

pub(super) const PREFIX: &str = "mdx_node_v2.";
const HEADS: i32 = LARGE.heads as i32;
const WIDTH: i32 = LARGE.width as i32;
const DIM: i32 = WIDTH / HEADS;

pub(super) fn array(value: &Tensor) -> Result<Array> {
    let shape = value
        .dims()
        .iter()
        .copied()
        .map(i32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let data = value
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(Array::from_slice(&data, &shape))
}

pub(super) fn indices(data: &[u32]) -> Array {
    Array::from_slice(data, &[data.len() as i32])
}

pub(super) struct Attention {
    table: Array,
    positions: Array,
}

impl Attention {
    pub(super) fn new() -> Self {
        let n = WINDOW as i32;
        let table = Batch::corpus_bias(&[WINDOW as u32], WINDOW);
        Self {
            table: Array::from_slice(&table, &[HEADS, n, n]),
            positions: indices(&(0..WINDOW as u32).collect::<Vec<_>>()),
        }
    }

    fn mask(&self, lengths: &[u32], n: i32) -> Mx<Array> {
        let lengths = Array::from_slice(lengths, &[lengths.len() as i32, 1, 1, 1]);
        let valid = self.positions.try_index(..n)?.lt(lengths)?;
        let bias = self.table.try_index((.., ..n, ..n))?;
        ops::select(valid, bias, Array::from_f32(-1e4))
    }
}

pub(super) struct Features {
    x: Array,
    chars: Array,
    dom: Array,
    mask: Array,
    stride: i32,
}

impl Features {
    pub(super) fn new(batch: &Batch, attention: &Attention) -> Result<Self> {
        let (chars, dom) = batch.tokens.as_ref().context("expected v2 inputs")?;
        let stride = i32::try_from(batch.stride)?;
        Ok(Self {
            x: array(&batch.x)?,
            chars: indices(&chars.flatten_all()?.to_vec1::<u32>()?),
            dom: indices(&dom.flatten_all()?.to_vec1::<u32>()?),
            mask: attention.mask(&batch.lengths, stride)?,
            stride,
        })
    }
}

pub(super) struct LinkFeatures {
    left: Array,
    right: Array,
    raw: Array,
    mask: Array,
}

impl LinkFeatures {
    pub(super) fn new(e: &Edges) -> Self {
        Self {
            left: indices(&e.left),
            right: indices(&e.right),
            raw: Array::from_slice(&e.raw, &[e.left.len() as i32, 13]),
            mask: Array::from_slice(&e.mask, &[e.choices.len() as i32, K as i32]),
        }
    }
}

pub(super) struct Weights(pub HashMap<String, Array>);

impl Weights {
    fn get(&self, name: &str) -> Mx<&Array> {
        self.0
            .get(name)
            .ok_or_else(|| Exception::custom(format!("missing {PREFIX}{name}")))
    }

    fn linear(&self, name: &str, x: &Array) -> Mx<Array> {
        let w = self.get(&format!("{name}.weight"))?;
        let y = x.matmul(w.transpose()?)?;
        match self.0.get(&format!("{name}.bias")) {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }

    fn norm(&self, name: &str, x: &Array) -> Mx<Array> {
        let w = self.get(&format!("{name}.weight"))?;
        let b = self.get(&format!("{name}.bias"))?;
        fast::layer_norm(x, w, b, 1e-5)
    }

    pub(super) fn forward(&self, input: &Features) -> Mx<(Array, Array)> {
        let rows = input.x.shape()[0];
        let n = input.stride;
        let embedding = |name: &str, ids: &Array, scale: f32| -> Mx<Array> {
            self.get(name)?
                .take_axis(ids, 0)?
                .reshape(&[rows, -1])?
                .multiply(Array::from_f32(scale))
        };
        let chars = embedding("char.weight", &input.chars, 4.)?;
        let dom = embedding("dom.weight", &input.dom, 5.)?;
        let features = ops::concatenate(&[&input.x, &chars, &dom], 1)?;
        let mut h = self.linear("input", &features)?;
        let heads = |a: &Array| {
            a.reshape(&[rows / n, n, HEADS, DIM])?
                .transpose_axes(&[0, 2, 1, 3])
        };
        for i in 0..LARGE.depth {
            let norm = self.norm(&format!("block{i}.norm1"), &h)?;
            let qkv = self
                .linear(&format!("block{i}.qkv"), &norm)?
                .split_equal(3, 1)?;
            let context = fast::scaled_dot_product_attention(
                heads(&qkv[0])?,
                heads(&qkv[1])?,
                heads(&qkv[2])?,
                1. / (DIM as f32).sqrt(),
                &input.mask,
                None,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[rows, WIDTH])?;
            h = h.add(self.linear(&format!("block{i}.proj"), &context)?)?;
            let norm = self.norm(&format!("block{i}.norm2"), &h)?;
            let ff = nn::gelu_approximate(self.linear(&format!("block{i}.up"), &norm)?)?;
            h = h.add(self.linear(&format!("block{i}.down"), &ff)?)?;
        }
        let h = self.norm("norm", &h)?;
        let logits = self.linear("role", &h)?;
        Ok((h, logits))
    }

    pub(super) fn links(&self, h: &Array, e: &LinkFeatures) -> Mx<Array> {
        let q = self.linear("query", h)?.take_axis(&e.left, 0)?;
        let k = self.linear("key", h)?.take_axis(&e.right, 0)?;
        let compat = q
            .multiply(k)?
            .sum_axis(1, false)?
            .multiply(Array::from_f32(0.125))?;
        let edge = nn::gelu_approximate(self.linear("edge1", &e.raw)?)?;
        let scores = self.linear("edge2", &edge)?.reshape(&[-1])?.add(compat)?;
        scores.reshape(e.mask.shape())?.add(&e.mask)
    }
}
