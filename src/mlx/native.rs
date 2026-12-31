//! Native MLX arrays never leave the thread owning their stream.
mod graph;
mod training;

use crate::net::{Batch, Edges};
use anyhow::{ensure, Context, Result};
use candle_core::Tensor;
use graph::{array, Attention, Features, LinkFeatures, Weights, PREFIX};
use mlx_rs::{transforms::eval, with_stream, Array, Device, Stream};
use std::{
    collections::HashMap,
    sync::mpsc::{sync_channel, SyncSender},
    thread::{self, JoinHandle},
};
pub(crate) use training::Training;

pub(super) fn checked_stream(kind: &str) -> Result<Stream> {
    let device = if kind == "mlx" {
        Device::gpu()
    } else {
        Device::cpu()
    };
    let stream = Stream::try_default_on_device(&device)
        .context("MLX device unavailable. Check Metal or select BACKEND=cpu")?;
    ensure!(
        stream.device()? == device,
        "MLX selected an unexpected device"
    );
    with_stream(&stream, || -> Result<()> {
        let a = Array::ones::<f32>(&[32, 32])?;
        let y = a.matmul(&a)?.mean(None)?;
        y.eval()?;
        ensure!(y.try_item_exact::<f32>()? == 32., "MLX matrix probe failed");
        Ok(())
    })
    .context("MLX computation failed. Check the Metal toolchain or use BACKEND=cpu")?;
    let label = if kind == "mlx" { "Metal GPU" } else { "CPU" };
    eprintln!("backend={kind} mlx-rs {label} {device}");
    Ok(stream)
}

struct Model {
    weights: Weights,
    attention: Attention,
}

impl Model {
    fn new(tensors: HashMap<String, Tensor>) -> Result<Self> {
        let mut weights = HashMap::new();
        for (name, value) in tensors {
            if let Some(key) = name.strip_prefix(PREFIX) {
                weights.insert(key.to_owned(), array(&value)?);
            }
        }
        Ok(Self {
            weights: Weights(weights),
            attention: Attention::new(),
        })
    }
}

fn host(a: &Array) -> Result<Tensor> {
    let [rows, cols] = a.shape() else {
        anyhow::bail!("expected a matrix from MLX");
    };
    Ok(Tensor::from_vec(
        a.to_vec_exact::<f32>()?,
        (*rows as usize, *cols as usize),
        &candle_core::Device::Cpu,
    )?)
}

// A bounded queue preserves Extractor's Send + Sync API. Only owned CPU
// tensors and vectors cross the thread boundary, never an MLX array.
type Job = Box<dyn FnOnce(&Model) + Send>;

pub(crate) struct Inference {
    jobs: SyncSender<Option<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Inference {
    pub(crate) fn new(kind: &'static str, tensors: HashMap<String, Tensor>) -> Result<Self> {
        let (jobs, queue) = sync_channel::<Option<Job>>(1);
        let (ready, started) = sync_channel(1);
        let thread = thread::Builder::new()
            .name("dictract-mlx".into())
            .spawn(move || {
                let run = || -> Result<()> {
                    let stream = checked_stream(kind)?;
                    with_stream(&stream, || {
                        let model = Model::new(tensors)?;
                        if ready.send(Ok(())).is_ok() {
                            while let Ok(Some(job)) = queue.recv() {
                                job(&model);
                            }
                        }
                        Ok(())
                    })
                };
                if let Err(err) = run() {
                    let _ = ready.send(Err(err));
                }
            })?;
        started.recv().context("MLX initialization interrupted")??;
        Ok(Self {
            jobs,
            thread: Some(thread),
        })
    }

    fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Model) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (send, recv) = sync_channel(1);
        self.jobs
            .send(Some(Box::new(move |model| {
                let _ = send.send(f(model));
            })))
            .map_err(|_| anyhow::anyhow!("MLX inference thread stopped"))?;
        recv.recv().context("MLX inference interrupted")?
    }

    pub(crate) fn forward(&self, batch: &Batch) -> Result<(Tensor, Tensor)> {
        let batch = batch.clone();
        self.run(move |model| {
            let input = Features::new(&batch, &model.attention)?;
            let (h, logits) = model.weights.forward(&input)?;
            eval([&h, &logits])?;
            Ok((host(&h)?, host(&logits)?))
        })
    }

    pub(crate) fn links(&self, h: &Tensor, edges: &Edges) -> Result<Tensor> {
        let (h, edges) = (h.clone(), edges.clone());
        self.run(move |model| {
            let scores = model
                .weights
                .links(&array(&h)?, &LinkFeatures::new(&edges))?;
            host(&scores)
        })
    }
}

impl Drop for Inference {
    fn drop(&mut self) {
        let _ = self.jobs.send(None);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
