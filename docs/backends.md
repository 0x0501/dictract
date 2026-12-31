# Build and device setup

[Project overview](../README.md) · [Training](corpus.md) · [Inference](inference.md)

Install Rust, Cargo, GNU Make and a native compiler. Install rustfmt and Clippy to run `make check`. The first build downloads the dependencies pinned in `Cargo.lock`. The training and inference workflows run in Rust without a Python runtime.

```sh
make build
make doctor
```

`make build` compiles the release binaries. `make doctor` and its alias `make setup` build the CLI and check the selected device. You can also start with `make train` when the corpus is ready.

## Choose a device

| Platform | Default for v2 | Setup |
| --- | --- | --- |
| Apple Silicon, arm64 | MLX on Metal | Install the arm64 Rust toolchain, Git, CMake 3.25+, full Xcode and Metal compiler tools. |
| Intel Mac or an x86_64 process under Rosetta | Explicit CPU selection required | Pass `BACKEND=cpu`. |
| Linux and Windows | Candle CPU | Install the native build tools for the host. These builds exclude MLX. |

On Apple Silicon, `mlx-sys` uses CMake to build the MLX library and Metal shaders. This build step also applies when you plan to select CPU execution at runtime. Verify the Metal compiler with `xcrun -sdk macosx metal -v`.

`make doctor` checks the device attached to the stream, runs a matrix multiplication and reads back the result. A successful Metal check reports `backend=mlx mlx-rs Metal GPU Device(gpu, 0)`. A failed check stops the command. Select Candle explicitly if you need to run on CPU.

```sh
make doctor BACKEND=cpu
make train BACKEND=cpu RUN_DIR=runs/cpu
```

`BACKEND=auto` selects the platform default. Both `metal` and `mlx` request the Apple GPU. `mlx-cpu` is an Apple Silicon diagnostic option. For direct Rust use, set `DICTRACT_BACKEND` before loading the model. The earlier `MDX_BACKEND` variable remains a fallback. An explicit Make option takes precedence.

## Check parity and measure throughput

```sh
make test
make benchmark
make benchmark BATCH_TOKENS=1024 BATCH_SIZE=32 STEPS=50
```

When MLX is selected, `make test` also runs `make parity`. The parity check compares role and relation scores between Candle and MLX, performs four optimizer updates and checks the reloaded weights.

The benchmark warms up each backend, then reports training blocks per second, single-entry and batch throughput, and p50 and p95 latency. For a batch, latency covers the entire batch. The Metal run also measures Candle CPU on the same machine. A `speedup_vs_cpu` value above 1 means the selected backend was faster for that task.

Training benchmarks use compatible synthetic rows from `data/v1/varied.jsonl`. Inference defaults to `data/monolingual.jsonl` and accepts a different file through `INPUT`. Benchmarks leave the checkpoint unchanged.

## Runtime details

The v2 MLX implementation uses native arrays for character and DOM embeddings, attention, role and relation scores, differentiation and bias-corrected AdamW. A dedicated thread owns each MLX inference instance's arrays. Multiple callers can share an `Extractor`.

Both backends read and write the same `.safetensors` files. When moving the executable to another Mac, make sure the MLX runtime can find `mlx.metallib`. Building on the destination with `make setup` is the simplest way to include it.
