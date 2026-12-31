# Corpus preparation and training

[Project overview](../README.md) · [Devices](backends.md) · [Inference](inference.md) · [Evaluation](evaluation.md)

## Add a dictionary

1. Place the original files under `dicts/`. A separate directory per dictionary keeps resources together. Run `make sources` to list unregistered files and missing sources without exporting any entries.
2. Register each MDX file, extensionless MDX and standalone HTML page in [config/sources.json](../config/sources.json). Use project-relative paths with forward slashes and a unique positive ID, for example `"dicts/new/book.mdx": 69`. Keep existing IDs stable. ID 0 is reserved for synthetic or supplemental data. MDD files, stylesheets and images need no template ID.
3. Try a small UTF-8 JSONL file with `make draft BOOK=69 INPUT=data/local/sample.jsonl`. Each record needs `html` and should include `word`. Check `keys`, `labels[].role` and `labels[].parent`. The default rules for a new ID recognize only headwords, parts of speech and pronunciations. Add layout-specific rules to [weak.rs](../src/corpus/weak.rs) and [annotation tests](../tests/corpus.rs) before training. Run `make check`.
4. Choose held-out dictionaries before training. New sources enter both training stages by default. To hold out a book from the first stage, update [HOLDOUT](../src/corpus/fit.rs) and the [audit samples](../config/audit-samples.json). Audit IDs use the stable template number and a zero-based physical record number. When replacing an edition, recheck those record numbers and any manual labels. Keep old snapshots and audit caches separate.
5. Stop tasks reading the current corpus before rebuilding it. Back up `data/corpus/` if you need the previous version. Choose a new output directory for the experiment.

```sh
make sources
make prepare REBUILD=1 WORKERS=4
make train RUN_DIR=runs/expanded-01
make evaluate RUN_DIR=runs/expanded-01
```

A rebuild exports all files, generates weak labels, verifies coverage and creates the supplemental dataset. Adding sources can change the sorted raw file numbers. Use the manifests to pair each raw file with its labels. Keep all shards, audit caches and checkpoints from a run together.

Before training, dictract checks the registered paths and IDs against the weak-label manifest. If `dicts/` exists, it also checks the source inventory. This quick check does not recompute file hashes. Rebuild after changes to source contents, seeds or labeling rules.

The reference workflow uses source IDs 1, 51, 67 and 68 for fine-tuning. The audits also require the sources in the sample registry. If you replace the entire collection, update the [supplemental data generator](../src/bin/monolingual.rs) and audit configuration to match.

## Prepare and verify the corpus

```sh
make prepare WORKERS=4
make verify
```

Without a weak-label manifest, `make prepare` exports and labels the corpus. With existing data it verifies the inventory, row counts and shard sizes, generating a missing supplemental file as needed. `make verify` runs the coverage checks alone. Use `make draft BOOK=5` to read sample rows from standard input without modifying a shard.

| Path | Contents |
| --- | --- |
| `config/sources.json` | Relative source paths and stable template IDs |
| `data/corpus/raw/manifest.json` | Source hashes, record counts, missing records and decoding warnings |
| `data/corpus/raw/NN.jsonl` | Lookup keys and original HTML, or an MDD resource index |
| `data/corpus/weak/manifest.json` | Raw file names, per-book label distributions, links and coverage counts |
| `data/corpus/weak/NN.labels.jsonl` | One row per raw record, with byte offset `offset` and physical ordinal `id` |
| `data/corpus/weak/NN.links.jsonl` | Redirects and their resolved targets |
| `data/corpus/weak/NN.bin` | Cached model inputs and separate supervision bytes |
| `results/v2/coverage.json` | File inventory, record counts, shard checks and label totals |

`NN` is a sorted file number under `raw/` and a stable template ID under `weak/`. The reference corpus occupies about 11.8 GB. To move a prepared dataset, copy the entire `data/corpus/` directory without changing line endings or row order. On WSL, storing the corpus in the Linux filesystem can reduce the cost of repeated reads.

## Reference dataset

The reference run recorded paths, byte counts and BLAKE3 hashes for 69 files. It read 24 MDX dictionaries, including one extensionless file, with `mdictlib` for MDX v1.2 and v2.0. Export preserves duplicate keys and physical record order.

| Item | Coverage |
| --- | --- |
| Readable MDX records | 2,718,316 |
| Standalone HTML | One directory page used as a negative example |
| Pages with text | 2,075,935, including cross-references, navigation and pages without definitions |
| Weak labels | 39,355,998 blocks and 8,790,475 parent links |
| Redirects | 641,801, including 302 without a usable final key |
| Pages without visible text | 581, retained with original HTML and empty labels |
| 16 MDD archives | 274,329 resources checked for readability and indexed by key, size and content hash |
| Remaining 28 files | Stylesheets, scripts, icons, images and other assets |

Redirect chains follow exact keys within a book. Resolved rows refer to their targets through `canonical`, so training visits the target text once. Media, scripts, styles and fonts do not contribute to the text loss. Image-only entries need OCR. Pages that depend on scripts need rendering before extraction.

The index of `ODE_1912205.mdx` declares 91,789,571 bytes. The available file contains 75,986,599 bytes. The exporter extends a temporary copy to read the key table, then stops decoding at the first damaged compressed block. It recovered 205,705 records and listed 37,598 missing keys in `data/corpus/raw/13.missing.jsonl` for the reference file order. Recovering the missing content requires an intact original.

For the Modern Chinese Dictionary, the exporter checks LZO block checksums and record counts and decodes with GB18030 compatibility. It preserved the source bytes of 47 records with replacement characters in `invalid_bytes` for further review.

## Train the model

Run from the repository root. The [device guide](backends.md) covers Metal and CPU selection.

```sh
make doctor
make train RUN_DIR=runs/v2 SPLIT_STEPS=1600 EPOCHS=2
make status RUN_DIR=runs/v2
```

The workflow prepares missing data, trains with held-out books, visits the full corpus, validates the result, fine-tunes the model and checks the translations. The following commands run the individual stages.

| Command | Behavior |
| --- | --- |
| `make split STEPS=1600` | Balance the training sources and exclude books 17, 39, 43, 67 and 27. Freeze the checkpoint for cross-dictionary evaluation. |
| `make evaluate` | Evaluate the frozen split checkpoint on the registered held-out records. |
| `make all` | Start from the split checkpoint and visit every shard once in shuffled order, including the held-out books. |
| `make validate` | Check coverage for a full checkpoint and run the novel-layout and multilingual examples. |
| `make adapt EPOCHS=2` | Fine-tune a completed full checkpoint and run the translation audit. |
| `make audit` | Repeat the audit for a selected checkpoint. |
| `make status` | Show the latest checkpoint metadata in the run directory, or use `MODEL` to inspect a specific file. |

All commands default to `runs/default/`. Use the same `RUN_DIR` for related stages. Reports go under its `results/` subdirectory. An explicit `MODEL` selects an input checkpoint. Individual training stages accept `OUTPUT` for a separate destination.

The split and full stages mix in compatible synthetic examples under `blocks_by_book["0"]`. The reference split processed 709,729 blocks, including 22,015 synthetic blocks, in 1,600 steps. Reaching the step limit leaves `complete=false` if the shard traversal has yet to finish. The full reference run processed all 39,355,998 real blocks across 25 shards in 82,218 steps.

The trainer reports mean loss every 50 steps and saves weights and a matching JSON file after the first step, every 250 steps and at completion. Coverage excludes synthetic blocks. For the full pass, check `complete=true` and compare per-book counts with the manifest.

## Resume an interrupted run

```sh
make resume MODEL=runs/v2/corpus.safetensors OUTPUT=runs/recovery/corpus.safetensors
make validate RUN_DIR=runs/recovery
make adapt RUN_DIR=runs/recovery EPOCHS=2
```

Resume supports unfinished split and full passes. Copy both the `.safetensors` file and its `.safetensors.json` metadata. Keep the seed, shards, synthetic examples, training code and traversal order unchanged. The command recovers the batch budget and traversal position. Older checkpoints default to 512 padded blocks per batch. `STEPS` sets the total target step count. Switching between Candle and MLX is supported. AdamW moments reset on resume, so subsequent updates may differ from a continuous run.

## Architecture and supervision

| Parameter | v1 | v2 |
| --- | ---: | ---: |
| Encoder layers | 2 | 4 |
| Hidden size | 32 | 64 |
| Attention heads | 4 | 8 |
| Feed-forward size | 64 | 192 |
| Parameters | 20,316 | 238,140 |

Weak labels use template markers, text features and nearby compatible parents. Ambiguous markup, repeated navigation, cross-references and mixed languages can introduce errors. The network receives no source IDs, gold roles, annotated parent IDs or target JSON. It classifies blocks and ranks parents. Rust assembles the output.

Each v2 block has 70 numeric features, hashed embeddings for the first and last four Unicode characters, and a four-level DOM path with tag and class information. The character table has 4,096 rows of width 8. The path table has 2,048 rows of width 12. Hash collisions are possible. Training randomly masks some character or path features, groups windows by length and uses AdamW with a default budget of 512 padded blocks per batch. Changing `BATCH_TOKENS` changes the update count and optimization path.

The encoder uses 64-block windows. In the reference corpus, 95,438 long pages required multiple windows, including the final partial window. Attention stays within each window. Training computes ranking loss for multiple candidates when the target is in the same window. Inference joins the encoded windows and considers up to eight nearby, type-compatible parents across the page. The input limits are 16 MiB of HTML and 100,000 blocks per page.

## Fine-tuning data

The [generator](../src/bin/monolingual.rs) renders 26 hand-written two-sense entries from [mono-seeds.tsv](../config/mono-seeds.tsv) into 1,248 pages. It also rearranges 3,250 weakly labeled English, Japanese and Chinese entries, keeping 350 Japanese-Chinese bilingual controls. It relabels 1,641 Japanese usage pages from the raw HTML to distinguish examples, idioms, compounds and multiple headwords.

The reference `data/corpus/mono-extra.jsonl` contains 6,139 pages and 66,579 blocks. Of those pages, 5,789 have no translations. Generation leaves the input shards intact. Rebuilding the corpus applies the updated rules for book 67. Historical comparisons use its earlier weak labels.

Each epoch replays up to three segments per original dictionary, with revised labels replacing all entries for book 67. Training checks text, roles and parent types before updating weights and checks the supplemental block count afterward. During this stage, `blocks_by_book["0"]` counts supplemental blocks and `complete` describes fine-tuning only.

The reference `models/mono-corpus.safetensors` completed two epochs and 615 updates from `models/corpus.safetensors`. The earlier `mono-5000` started from full-pass step 5,000. Inspect `models/corpus.safetensors.json` for the original full-pass coverage.

```sh
make status MODEL=models/corpus.safetensors
make adapt MODEL=models/corpus.safetensors RUN_DIR=runs/adapt EPOCHS=2
make audit MODEL=models/mono-corpus.safetensors
```
