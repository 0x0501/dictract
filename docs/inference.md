# Extract JSON from dictionary HTML

[Project overview](../README.md) · [Training](corpus.md) · [Evaluation](evaluation.md)

## Inputs

`make html` accepts a single UTF-8 HTML page. Pass a path with `INPUT` or pipe the page to standard input. Supply `WORD` when the lookup key is available. Without a key, v2 uses the first heading or text block as a comparison hint and returns the predicted headword.

`make predict` and `make trace` read UTF-8 JSONL with one object per line. Each object needs `html` and can include `word` and `id`. File input defaults to batches of 32 pages. Standard input returns one result at a time by default. Set `BATCH_SIZE` between 1 and 32 to override this behavior.

```sh
make html INPUT=data/entry.html WORD=harbor
make predict INPUT=data/multilingual.jsonl
make trace INPUT=data/multilingual.jsonl
```

## Checkpoint selection

1. Set `MODEL` to load a specific file. For example, use `make html INPUT=data/entry.html MODEL=models/split.safetensors` if you have that checkpoint.
2. Otherwise the CLI checks `RUN_DIR`, which defaults to `runs/default`. It prefers a completed `mono-corpus.safetensors`, then `corpus.safetensors`, then `split.safetensors`. An explicit run directory limits lookup to that directory.
3. If the default directory has no usable weights, the CLI checks `models/mono-corpus.safetensors` and `models/mono-5000.safetensors`. Each needs an accompanying JSON file with `stage=adapt` and `complete=true`. Next it tries `models/corpus.safetensors`, `models/split.safetensors` and the v1 `models/varied.safetensors`.
4. With no local checkpoint, the CLI warns on standard error and uses `tests/fixtures/models/mono-5000.safetensors`. This fixture supports demos and regression tests.

The loader identifies the network version from tensor names. To inspect a local training checkpoint and its metadata, run `make status MODEL=models/corpus.safetensors`.

## Output structure

A single `Extractor` handles monolingual, bilingual, multilingual and mixed entries. Each definition and example can have zero or more translations. The following JSONL record represents a monolingual entry.

```json
{"word":"harbor","html":"<h1>harbor</h1><b class=pos>noun</b><p class=def>a sheltered place for boats</p><p class=example>We sailed into the harbor.</p>"}
```

The `entries` field for this input contains one noun sense.

```json
[
  {
    "pos": "noun",
    "senses": [
      {
        "definition": "a sheltered place for boats",
        "translations": [],
        "examples": [{"text": "We sailed into the harbor.", "translations": []}],
        "patterns": [],
        "collocations": []
      }
    ]
  }
]
```

| Field | Meaning |
| --- | --- |
| `headwords`, `ipa` | Predicted headwords and pronunciations. A separately marked Japanese reading can appear in `ipa` as kana. |
| `entries[].pos` | Part of speech, or `null` when absent. |
| `entries[].senses[]` | Definition, translations, examples, patterns and collocations. |
| `phrases`, `idioms`, `audio_refs` | Entry-level lists of phrases, idioms and references to audio resources. |
| `unattached` | Blocks without a suitable parent. |
| `review` | Low confidence, missing parents, missing definitions and decoder overrides. |
| `trace` | Per-block text, roles, parent IDs and scores when tracing is enabled. |

The decoder copies text from the DOM, normalizing whitespace, inline markup and legacy formatting tokens. It excludes inline ruby readings from definitions and examples.

Some usage dictionaries contain examples, patterns and collocations without definitions. In that case `entries[].senses` is empty. The decoder groups content by `entries[].headword` and part of speech under `entries[].usage`. This object can contain `examples`, `collocations`, `patterns`, `idioms` and `phrases`. Some of these also appear in `unattached` or the top-level lists for compatibility. Count each item only once. These pages can trigger a `no_definition` review flag.

## Translation decisions

The network predicts one of 12 roles per block. The historical role names `zh` and `ex_zh` cover translations in any language. The decoder uses field markup, language changes and source pairs within each group. A language tag such as `lang="zh"` alone is insufficient to identify a translation. When several translations follow a source block, the decoder keeps the original source position to recognize the next sense.

For an ambiguous same-script translation immediately after a definition or example, the decoder checks for explicit markup, a language change or a matching DOM path with a role score of at least 0.90 within eight blocks. If none is present, it runs that window once more with path embeddings masked. It averages the probabilities and keeps the higher-scoring translation role if their combined probability exceeds 0.5. Otherwise it selects the best remaining role. A replacement score below 0.65 leaves the text available for review. Parent selection follows this step.

`translation_rechecked` in the trace marks a second pass. `translation_recheck` in the review list records a changed prediction. Scores are uncalibrated. Same-script translations with sparse markup can still be missed.

Older Rust callers can remove `with_monolingual` and call `predict` in place of `predict_monolingual`. The CLI still accepts the historical `markup` and `monolingual` decoder aliases. A JSONL `monolingual` flag has no effect.

## Use dictract in a Rust service

Add `dictract = { path = "../dictract" }` and `anyhow = "1"` to the service's dependencies, adjusting the local path as needed. Load the checkpoint once at startup and share the extractor across requests. Paths are relative to the service's working directory.

```rust
use dictract::Extractor;

fn main() -> anyhow::Result<()> {
    let model = Extractor::load("runs/default/mono-corpus.safetensors")?;
    let html = "<h1>book</h1><b>noun</b><p class='definition'>a set of pages</p>";
    let entry = model.extract("book", html)?;
    println!("{entry}");
    Ok(())
}
```

Pass an empty string for an unknown headword with v2. Use `predict_batch` to retain input order and page-local parent IDs across a batch. The library leaves the host's Rayon settings unchanged. The caller handles MDX reads, redirects and MDD resources. Extraction never runs page scripts or follows links.
