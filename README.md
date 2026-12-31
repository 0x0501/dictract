# dictract

**dictract** extracts structured JSON from dictionary entries stored as HTML in MDX files. It identifies headwords, pronunciations, parts of speech, senses, examples and translations. A single request can mix monolingual and bilingual entries. Each sense and example has its own `translations` array, which stays empty when there is no translation.

The Rust library and CLI share a Transformer that labels text blocks and ranks possible parent blocks. The decoder uses the HTML structure to assemble the final JSON. Training and inference run on Apple Metal through native `mlx-rs` on Apple Silicon and on Candle CPU on Linux.

## Try it

Install Rust, Cargo, GNU Make and a native compiler. Apple Silicon builds also need an arm64 toolchain, Git, CMake 3.25+, full Xcode and the Metal compiler. See [Build and device setup](docs/backends.md) for details.

Run these commands from the repository root.

```sh
make help
make doctor
make demo
make predict INPUT=data/multilingual.jsonl
```

A fresh checkout includes sample entries and a small regression checkpoint. You can run the demo and tests without the original dictionaries. For a deployed service, specify the checkpoint explicitly with `MODEL`.

Pass a single UTF-8 HTML fragment on standard input or set `INPUT` to a file.

```sh
printf '%s\n' '<h1>harbor</h1><b class=pos>noun</b><p class=def>a sheltered place for boats</p>' | make html WORD=harbor
```

The first sense in the response looks like this.

```json
{
  "definition": "a sheltered place for boats",
  "translations": [],
  "examples": [],
  "patterns": [],
  "collocations": []
}
```

For JSONL input, output fields, checkpoint selection and a Rust integration example, see [Inference](docs/inference.md).

## Train a model

Training uses local dictionary files. The checked-in [source registry](config/sources.json) describes the reference corpus. If you are adding a dictionary or using a different collection, first follow [Add a dictionary](docs/corpus.md#add-a-dictionary).

```sh
make sources
make prepare WORKERS=4
make train RUN_DIR=runs/experiment-01
make status RUN_DIR=runs/experiment-01
make html RUN_DIR=runs/experiment-01 INPUT=data/entry.html
```

`make train` prepares missing data, trains with five dictionaries held out, runs a full pass, validates the checkpoint, fine-tunes it and audits translation predictions. The default output directory is `runs/default/`. Choose a new `RUN_DIR` for each experiment to avoid overwriting checkpoints.

If the dictionary contents, labels or seeds change, rebuild the corpus with `make prepare REBUILD=1` before starting a new run. Resume only with the same data and traversal order.

| Task | Make targets |
| --- | --- |
| Inspect sources and draft labels | `make sources`, `make draft BOOK=5 INPUT=data/multilingual.jsonl` |
| Prepare and check shards | `make prepare`, `make verify` |
| Train individual stages | `make split STEPS=1600`, `make all`, `make adapt EPOCHS=2` |
| Monitor and recover | `make status`, [`make resume`](docs/corpus.md#resume-an-interrupted-run) |
| Evaluate | `make evaluate` for held-out sources, `make validate` for checkpoint checks, `make audit` for translations |
| Inspect predictions | `make html`, `make predict`, `make trace` |
| Compare devices | `make benchmark`, `make parity` on Apple Silicon |
| Build and test | `make build`, `make test`, `make check` for formatting, Clippy and tests |
| Format code | `make fmt` |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/corpus/` | Source validation, DOM parsing, weak labels, training and decoding |
| `src/net.rs` and `src/mlx/` | Candle and native MLX implementations of the network |
| `src/workflow/` and `src/bin/` | Rust workflows and data preparation tools called by Make |
| `config/` | Stable source IDs, audit samples, manual corrections and fine-tuning seeds |
| `data/` and `data/v1/` | Small examples and synthetic training fixtures |
| `examples/` and `tests/` | Example generators, integration tests and regression checkpoints |
| `dicts/` and `data/corpus/` | Local originals, exports, annotations and binary caches |
| `runs/`, `models/`, `results/` and `target/` | Local experiments, weights, reports and build outputs |

The library, CLI and training tools share one Cargo package and lockfile. Add training data through the source registry and corpus shards. A workspace would become useful if the library or data tools needed independent dependencies or release cycles.

Git tracks selected sample files and five model fixtures in `tests/fixtures/models/`. The v1 fixtures are `tiny`, `varied` and a forest baseline. The two v2 fixtures, `step-5000` and `mono-5000`, come from earlier dictionary training runs. Keep local samples in `data/local/` and experiment outputs in `runs/`. See [.gitignore](.gitignore) for the file selection. Preserve the original bytes of exported JSONL files because annotations reference byte offsets.

## Guides

- [Build, Metal setup and benchmarks](docs/backends.md)
- [Corpus preparation, model architecture and training](docs/corpus.md)
- [JSON schema and Rust API](docs/inference.md)
- [Evaluation results and limitations](docs/evaluation.md)
- [Legacy v1 model and synthetic data](docs/legacy.md)
