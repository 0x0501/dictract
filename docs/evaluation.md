# Evaluating dictract

[Project overview](../README.md) · [Corpus and training](corpus.md) · [Inference](inference.md)

## Choose the right comparison

Use `make evaluate` with a frozen split checkpoint to estimate performance on dictionaries excluded from the first training stage. Use `make audit` to measure translation behavior after fine-tuning. The final model has seen all the training sources, including the five held out earlier.

```sh
make evaluate RUN_DIR=runs/v2
make validate RUN_DIR=runs/v2 MODEL=runs/v2/mono-corpus.safetensors
make audit RUN_DIR=runs/v2 MODEL=runs/v2/mono-corpus.safetensors
```

These commands assume you have trained a model in `runs/v2/` and have the matching local corpus. Reports go to `RUN_DIR/results/`. Paths under `models/` and `results/v2/` below describe the original local runs. Record the source registry, label version, held-out IDs and decoder when comparing experiments.

Field precision, recall and F1 use micro-averaged counts across all roles except `ignore`. A relation match requires the correct child role, parent ID and parent role. An exact page requires every block label and parent link to match. False translations count pages where the reference has no translation label but the prediction contains `zh` or `ex_zh`, including unattached blocks.

## December 31, 2026 audit

The audit uses [fixed record IDs and manual corrections](../config/audit-samples.json). When a sample file is missing, dictract rebuilds it from raw HTML and weak labels. The workflow verifies membership and checks for overlap between batches. Ten monolingual and ten bilingual or multilingual dictionaries each contribute three disjoint batches of 100, 300 and 200 pages.

The following results measure agreement with weak labels on known sources. The Linux CPU rerun reproduced the overall counts in all six original reports for `models/mono-corpus.safetensors`.

| Checkpoint and group | Pages | Precision | Recall | Field F1 | Relation F1 | Exact pages | False translations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full pass, before fine-tuning | 12,000 | 90.92% | 97.81% | 94.24% | 92.88% | 8,866 (73.88%) | 0/7,890 |
| Fine-tuned, all sources | 12,000 | 90.91% | 97.80% | 94.23% | 92.86% | 8,860 (73.83%) | 0/7,890 |
| Fine-tuned, monolingual | 6,000 | 93.77% | 95.70% | 94.73% | 94.36% | 4,466 (74.43%) | 0/6,000 |
| Fine-tuned, bilingual and multilingual | 6,000 | 88.64% | 99.65% | 93.82% | 92.13% | 4,394 (73.23%) | 0/1,890 |

Fine-tuning changed the exact match count by six pages out of 12,000. For translation roles, the final checkpoint recovered 8,228 of 8,265 definition translations and all 6,937 example translations. A correct role can still have the wrong parent. Phrase and idiom labels need manual inspection, particularly for older Japanese annotations.

A separate check on the revised Japanese usage labels found the same example lists on all 1,641 pages, spanning 1,769 headword groups and 27,768 examples. The model added no definitions or example translations. These pages were part of fine-tuning.

## Held-out dictionaries

The frozen `split.safetensors` checkpoint excluded books 17, 39, 43, 67 and 27. Each dictionary contributed 300 confirmation pages disjoint from the development records. The following table uses the unified decoder in the December 31 rerun.

| Held-out dictionary | Field F1 | Recall | Relation F1 | Exact pages |
| --- | ---: | ---: | ---: | ---: |
| All five | 88.00% | 92.04% | 78.48% | 888/1,500 |
| Oxford Advanced Learner's Dictionary, 9th edition | 85.37% | 98.98% | 66.31% | 137/300 |
| Oxford Student | 92.52% | 98.42% | 84.90% | 153/300 |
| Spanish-Chinese and Chinese-Spanish | 97.97% | 97.91% | 99.55% | 285/300 |
| Japanese usage dictionary | 84.54% | 85.14% | No labeled links | 58/300 |
| FLTRP Chinese-English | 97.45% | 97.38% | 94.14% | 255/300 |

The network alone scored 76.24% field F1, 82.53% recall and 20.13% relation F1 on the same 1,500 pages. The decoder substantially improved link accuracy. On a separate small set of 25 manually reviewed pages, the unified decoder with split weights reached 96.79% field F1, 97.42% recall, 83.12% relation F1 and 21 exact pages. The final checkpoint matched 22 of those pages after training on the source dictionaries.

The Japanese usage sample has no labeled relations. Older annotations also group some idioms and compounds with normal examples. The Spanish-Chinese dictionary shares a layout with the English-Spanish training source. Templates informed the annotation and decoding rules. To measure generalization to truly new formats, reserve entire dictionaries before developing those rules and have independent reviewers label the evaluation pages.

## Functional checks

The first two sets are [novel class names](../data/novel.jsonl) and [monolingual examples](../data/monolingual.jsonl). The third is a local set of 12 hand-written layout probes from the December 31 rerun.

| Checkpoint | Novel class names | Monolingual entries | New layouts |
| --- | ---: | ---: | ---: |
| Early fine-tuning, `mono-5000` | 15/15 | 15/15 | 9/12 |
| Full pass, `corpus` | 13/15 | 11/15 | 9/12 |
| Final fine-tuning, `mono-corpus` | 15/15 | 12/15 | 10/12 |

The first two columns count exact labels and links. The last compares headwords, parts of speech, definitions, examples, translations and their order in the returned JSON. The final model omitted one English example and classified one Japanese and one Spanish example as definitions in the monolingual set. It missed two new layouts. A short translation in a flat Japanese-Chinese entry became an example, and a Chinese table lost its definition and example because both blocks were labeled `ignore`.

The novel set contains three short entries per language in English, Japanese, Chinese, Spanish and French. Each has four blocks in a fixed semantic order. The [multilingual JSONL sample](../data/multilingual.jsonl) exercises the same five languages with descriptive markup. These small checks help diagnose regressions and give limited evidence about real dictionaries.

## Earlier experiments

### Decoder changes

The original `results/v2/metrics.json` used the frozen split checkpoint before the unified translation decoder. Its historical measurements differ from the rerun above.

| Sample and decoder | Field F1 | Recall | Relation F1 | Exact pages |
| --- | ---: | ---: | ---: | ---: |
| 1,500 confirmation pages, network only | 76.24% | 82.53% | 20.13% | 305 |
| 1,500 confirmation pages, structural rules | 87.98% | 92.04% | 72.28% | 888 |
| 25 reviewed pages, network only | 70.09% | 74.84% | 22.61% | 5 |
| 25 reviewed pages, structural rules | 95.51% | 96.13% | 73.56% | 19 |

The development set also included 30 reviewed pages and 1,500 weakly labeled pages. Separately, on 600 newly sampled pages from books 17, 39 and 67, the frozen split checkpoint reached 87.50% field F1, 91.59% recall and 75.98% relation F1, with five false translation pages.

With `mono-5000` fixed, the earlier and unified decoders returned identical `entries` on all 6,000 bilingual and multilingual pages, including 15,045 attached translations. On the 6,000 monolingual pages, the only change removed an erroneous example translation in the entry for “comic”. The local comparison is in `results/v2/unified-comparison.json`.

| Earlier 3,000-page confirmation group | Checkpoint and mode | Field F1 | Recall | Relation F1 | False translation pages | Exact pages |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Monolingual | step-5000 automatic | 94.65% | 95.62% | 94.53% | 0 | 2,188 |
| Monolingual | mono-5000 automatic | 94.64% | 95.66% | 94.44% | 1 | 2,198 |
| Monolingual | mono-5000 strict monolingual | 94.64% | 95.66% | 94.44% | 0 | 2,198 |
| Bilingual and multilingual | step-5000 automatic | 94.07% | 99.23% | 91.02% | 0 | 2,154 |
| Bilingual and multilingual | mono-5000 automatic | 94.28% | 99.59% | 92.17% | 0 | 2,198 |

### Feature ablation and early checkpoints

In diagnostic reports, `markup` applies structural rules and `transfer` also masks the DOM path. `full` runs the network alone. `no-char`, `no-dom` and `neither` mask character embeddings, DOM paths or both in network-only mode. Development field F1 was 76.02%, 73.33%, 79.30% and 79.07% for `full`, `no-char`, `no-dom` and `neither` respectively. This measures sensitivity in an existing checkpoint. A comparison of training configurations would require retraining each variant.

The [step-5000 fixture](../tests/fixtures/models/step-5000.safetensors) had already seen some held-out sources during the full pass. Its results on the 15 novel examples were as follows.

| Mode | Field F1 | Recall | Relation F1 | Exact pages |
| --- | ---: | ---: | ---: | ---: |
| Network only | 74.58% | 73.33% | 56.60% | 5/15 |
| Structural rules | 83.05% | 81.67% | 69.09% | 6/15 |
| Structural rules with paths masked | 76.11% | 71.67% | 48.98% | 3/15 |

Fine-tuning that checkpoint to `mono-5000` raised network-only field F1 to 98.33% on the novel examples and from 77.70% to 95.89% on the monolingual set. Both sets reached 15 exact pages with structural rules. Both were used during development.
