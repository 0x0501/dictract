# The v1 model and synthetic data

[Project overview](../README.md) · [v2 training](corpus.md) · [Inference](inference.md)

The first dictract model runs on Candle CPU. It uses its own block segmentation, a small Transformer and synthetic data. The fixtures live in `data/v1/` and `tests/fixtures/models/`. Report paths under `results/` refer to historical local experiments.

## Run the demo

```sh
make v1-demo
make v1-inspect INPUT=data/v1/help.jsonl
make predict MODEL=tests/fixtures/models/varied.safetensors INPUT=data/v1/help.jsonl
make trace MODEL=tests/fixtures/models/varied.safetensors INPUT=data/v1/help.jsonl
make v1-compare
make v1-bench
```

Each UTF-8 JSONL row includes `word` and `html`. Training and evaluation also require a unique `id`, a layout `family` and `labels`. The [Rust example](inference.md#use-dictract-in-a-rust-service) works with a v1 checkpoint path.

## Reproduce the training runs

Run from the repository root and choose unused output paths. The trainer seeds initialization and shuffling. Floating-point results can vary across machines.

```sh
make v1-train OUTPUT=data/my-base.safetensors EPOCHS=40
make v1-augment COPIES=2 > data/my-aug.jsonl
make v1-train INPUT=data/my-aug.jsonl OUTPUT=data/my-aug.safetensors EPOCHS=16
make v1-augment COPIES=5 > data/my-varied.jsonl
make v1-train INPUT=data/my-varied.jsonl OUTPUT=data/my-varied.safetensors EPOCHS=12
make v1-compare MODEL=data/my-base.safetensors
make v1-eval MODEL=data/my-varied.safetensors
```

| Run | Original entries | Additional layouts per entry | Training rows | Epochs |
| --- | ---: | ---: | ---: | ---: |
| tiny | 72 | 0 | 72 | 40 |
| augmented | 72 | 2 | 216 | 16 |
| varied | 72 | 5 | 432 | 12 |

The generator renames classes, changes containers, omits fields and reorders collocations. It uses only training rows and adds no independent senses. The three runs use different update counts, so these results do not isolate the effect of augmentation.

The forest in `tests/fixtures/models/forest.json` was originally trained with scikit-learn on the same 72 entries. The Rust implementation loads it for comparisons. Transformer training uses Rust and has no dependency on the forest.

## Historical results

The following holdout has 12 synthetic words and 96 blocks. It was written after the final v1 checkpoint was frozen. Exact matches require every role and parent ID to agree. Relation F1 also checks both endpoint types. The comparison cannot reveal text that the shared segmenter missed.

| Layout | Forest | Base Transformer | Varied Transformer |
| --- | ---: | ---: | ---: |
| Nested | 2/4 | 3/4 | 4/4 |
| Compact | 0/4 | 2/4 | 3/4 |
| Chinese translation first | 2/4 | 0/4 | 0/4 |
| Total | 4/12 | 5/12 | 7/12 |

The local reports are `results/holdout.json` and `results/varied-holdout.json`. The final model misclassified “from memory” as a general phrase and struggled to align translations preceding definitions. These small synthetic results do not establish performance on published dictionaries.

The development set has 18 entries, including the demo word “help”. The probe uses 12 additional words in three layouts, and the extra set adds eight entries. All three influenced development decisions. The final model matched all their labels. See [probe.rs](../examples/probe.rs) and [extra.rs](../examples/extra.rs) for the generators.

The historical `results/varied-bench.json` run warmed up on 36 short inputs twice, then alternated models for 576 measurements each. Transformer p50/p95 latency was approximately 0.30/0.55 ms, compared with 0.15/0.32 ms for the forest. This included parsing, segmentation, inference, assembly and serialization. It excluded model loading, dictionary lookup, storage and networking. Longer entries, cold starts and concurrent workloads can behave differently.

## Annotate a new sample

1. Separate training, development and blind-test families by source and DOM structure. Keep differently styled versions of a layout together. Resolve MDX redirects and decode the HTML before annotation. The v1 trainer reads only the supplied file.
2. Run `make v1-inspect` to draft labels. Check block boundaries against the original HTML and edit `role` and `parent` while preserving IDs and text. Each entry starts at block 0. See [train.jsonl](../data/v1/train.jsonl).
3. Include multiple parts of speech, competing senses and several examples. Cover translation-first layouts, untranslated definitions, short collocations, inflections and regional pronunciations. Regenerate labels after segmentation changes. Augment training examples only.
4. Inspect mistakes by layout with `make trace MODEL=tests/fixtures/models/varied.safetensors`. Low scores or missing parents can trigger review. Scores are uncalibrated. A block missing its parent may appear only in the trace. Reserve a new dictionary for blind testing after tuning.

| Role | Field | Parent |
| --- | --- | --- |
| `head`, `ipa`, `pos` | Headword, pronunciation, part of speech | `null` |
| `def` | One definition per sense | Part-of-speech ID or `null` |
| `zh`, `ex`, `pattern`, `coll` | Translation, example, pattern or collocation | Definition ID |
| `ex_zh` | Example translation | Example ID |
| `phrase`, `idiom`, `ignore` | Phrase, idiom or noise | `null` |

## Architecture and limits

- [features.rs](../src/features.rs) segments the DOM, normalizes whitespace and extracts 62 structural and textual features. The model sees numeric features while the output text comes from the HTML.
- [net.rs](../src/net.rs) projects blocks to 32 dimensions. Two bidirectional Transformer layers use four heads, a 64-dimensional feed-forward layer, relative position biases and padding masks. One head predicts 12 roles. A second uses context and 13 relation features to score up to eight compatible parents.
- [train.rs](../src/train.rs) uses AdamW with eight rows per batch. Loss is role cross-entropy plus 0.55 times parent cross-entropy. Training builds candidates from labeled roles. At inference, wrong role predictions can remove valid parents. Each model has 20,316 parameters and occupies 84,376 bytes in its FP32 checkpoint.
- [lib.rs](../src/lib.rs) validates labels and assembles entries. Audio references are entry-level and do not identify senses or accents. Phrases and idioms are also entry-level. Scans, dynamically rendered text, complex inline boundaries, etymology and cross-headword relations may require extra processing.
- Inputs over 256 blocks or 1 MiB of HTML raise an error. Split long entries at part-of-speech or sense boundaries and retain the headword. Full attention scales quadratically with block count.
