# Contagio

Contagio is a command-line dataset contamination microscope for machine-learning datasets. It scans JSON, JSONL, CSV, Parquet, and Arrow IPC files (including `.gz` compressed text formats, directories, and globs) for train/test overlap, paraphrase leakage, n-gram containment, temporal leakage, synthetic duplication, and benchmark contamination against explicitly supplied reference datasets.

> Contagio is an evidence generator. A finding identifies a suspicious relationship between records; it does not by itself establish intent, provenance, or scientific invalidity.

See [docs/usage.md](docs/usage.md) for practical recipes, TOML configuration examples, and CI/CD workflows, and [docs/advanced-engine.md](docs/advanced-engine.md) for engine internals.

## Capabilities

| Detector | What it checks | Default severity |
| --- | --- | --- |
| Train/test overlap | Identical normalized text across train and evaluation-style splits | High |
| Paraphrase leakage | High-similarity text crossing train and evaluation-style splits | Medium |
| Temporal leakage | Training timestamps at or after the earliest evaluation timestamp (globally or per `--group-field`) | High |
| Synthetic duplication | Exact or highly similar repetition within the same split (or unlabeled records) | Medium or low |
| Benchmark contamination | Exact or highly similar matches against supplied reference files | High or medium |
| N-gram contamination | Contiguous token n-gram containment across splits or reference files (`--ngram-size`) | High or medium |
| Semantic leakage | Optional embedding-near matches across train and evaluation splits | Medium |
| Semantic benchmark contamination | Optional embedding-near matches against reference datasets | Medium |

Contagio accepts any number of input files, directories, or glob patterns. Split labels can come from a column such as `split` (extended via `--train-label` / `--test-label`), or can be inferred from filenames containing tokens such as `train`, `test`, `eval`, `validation`, `dev`, or `development`. Timestamp checks require an explicit timestamp column.

## Installation

```bash
git clone https://github.com/ak495867/Contagio.git
cd Contagio
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

Parquet support is included through the `pandas` and `pyarrow` dependencies. Semantic matching is optional and can be installed with `python -m pip install -e ".[semantic]"` or combined with development extras as `python -m pip install -e ".[dev,semantic]"`.

## Advanced engine

Contagio uses a staged matching pipeline rather than comparing every record with every other record. Exact overlap uses a fingerprint index. Approximate matching uses token shingles to generate only records that share lexical evidence, skips oversized buckets, and then applies fuzzy similarity to the bounded candidate set. The report records candidate counts and comparisons so reviewers can see how much work the scan performed.

Near duplicates within the same split (or unlabeled records) are grouped across input files with union-find clustering. A cluster finding contains the participating row indices, the cluster type, the configured threshold, the participating sources, and the stable row keys for each member. This makes repeated templates and synthetic duplication easier to review than a flat list of pairwise matches, without double-reporting cross-split overlap.

Semantic matching is opt-in through `--semantic-model`. Contagio lazily loads the selected SentenceTransformers model, normalizes vectors, retrieves top-k cosine neighbors, and records the model name, threshold, rank, and score in each semantic finding. No model is downloaded or invoked unless the option is supplied.

Every loaded source receives a SHA-256 digest and file size. Every record carries its source digest, source path, zero-based row index, and either the configured row identifier or a deterministic row index key. Findings include left and right provenance objects, while report configuration captures the thresholds and matching controls used for reproducibility.

## Quick start

```bash
contagio \
  --input data/train.jsonl \
  --input data/test.jsonl \
  --split-field split \
  --timestamp-field created_at \
  --format markdown \
  --output contagio-report.md
```

To compare a dataset against a benchmark reference:

```bash
contagio \
  --input data/evaluation.csv \
  --reference references/benchmark.parquet \
  --text-field question \
  --text-field answer \
  --format json \
  --output contagio-report.json
```

To use the tool in CI, fail when a high-severity finding is present:

```bash
contagio --input data/train.json --input data/test.json --split-field split --fail-on high
```

The command exits with code `0` when the scan completes without reaching the selected severity, `1` for invalid input or runtime errors, and `2` when `--fail-on` is triggered.

## Input formats

| Format | Extension | Expected structure |
| --- | --- | --- |
| JSON | `.json`, `.json.gz` | One object, an array of objects, or an object containing a `data` array |
| JSON Lines | `.jsonl`, `.ndjson`, `.jsonl.gz`, `.ndjson.gz` | One JSON object per non-empty line |
| Comma-separated values | `.csv`, `.csv.gz` | A header row followed by records |
| Apache Parquet | `.parquet` | A tabular Parquet dataset streamed with PyArrow |
| Apache Arrow IPC | `.arrow`, `.ipc` | An Arrow IPC file or stream readable by PyArrow |

By default, all fields except `--split-field`, `--timestamp-field`, `--row-id-field`, and `--group-field` contribute to normalized text. Use repeated `--text-field` options to restrict comparison to selected fields, or `--key-field` to match prompt/question fields independently without dilution. Normalization applies Unicode NFKC compatibility normalization, casefolds text, replaces punctuation and symbols with whitespace while keeping Unicode letters, combining marks, and digits, collapses whitespace, serializes structured values deterministically, and fingerprints the result with SHA-256.

## CLI reference

| Option | Purpose |
| --- | --- |
| `--input`, `-i` | Input dataset path, directory, or glob; repeat for multiple inputs |
| `--reference`, `-r` | Benchmark reference path, directory, or glob; repeat for multiple references |
| `--config`, `-c` | TOML config file (auto-discovers `.contagio.toml`, `contagio.toml`, or `pyproject.toml`) |
| `--text-field` | Field included in comparison text; repeat as needed |
| `--key-field` | Field matched independently (e.g. prompt/question); repeat as needed |
| `--split-field` | Column containing split labels |
| `--timestamp-field` | Column containing ISO-8601 timestamps |
| `--group-field` | Entity/group field for per-group temporal leakage detection |
| `--row-id-field` | Column used as a stable row identifier in provenance |
| `--train-label`, `--test-label` | Custom split labels treated as training or evaluation splits |
| `--min-tokens`, `--min-chars` | Skip short normalized texts below length thresholds |
| `--ignore-fingerprint` | SHA-256 fingerprint to exclude from matching; repeat as needed |
| `--paraphrase-threshold` | Train/test similarity threshold from `0` to `1` |
| `--duplicate-threshold` | Same-split similarity threshold from `0` to `1` |
| `--benchmark-threshold` | Reference similarity threshold from `0` to `1` |
| `--similarity-mode` | `ratio`, `partial`, `token_set`, or `max` |
| `--max-findings` | Maximum findings emitted (prioritized by severity and similarity) |
| `--shingle-size` | Token shingle size used for approximate candidate generation |
| `--char-shingle-size` | Optional character n-gram shingle size for short-text candidates |
| `--max-bucket-size` | Maximum size of a shingle bucket considered for comparisons |
| `--ngram-size` | Contiguous token n-gram size for containment detection |
| `--containment-threshold` | Minimum containment ratio when `--ngram-size` is enabled |
| `--benchmark-split` | Restrict benchmark checks to specific input splits |
| `--semantic-model` | Optional SentenceTransformers model name |
| `--semantic-threshold` | Cosine similarity threshold for semantic matches |
| `--semantic-top-k` | Maximum semantic neighbors considered per record |
| `--semantic-batch-size` | Embedding batch size |
| `--semantic-cache-dir` | Optional directory to cache semantic embeddings on disk |
| `--include-snippets` | Include truncated text previews inside finding evidence |
| `--max-snippet-chars` | Maximum snippet length when `--include-snippets` is enabled |
| `--format` | `json`, `jsonl`, `markdown`, `sarif`, or `html` |
| `--output`, `-o` | Output path; stdout is used when omitted |
| `--fail-on` | Minimum severity that returns exit code `2` |
| `--verbose`, `-v` | Print scan stage progress to stderr |

## Report structure

JSON reports contain tool metadata, input summaries, findings, metrics (including contamination rates and stage timings), and the effective configuration. Every finding includes a category, severity, source path, record indices, optional related records, similarity, and evidence values. JSONL reports emit one finding object per line followed by a summary object. Markdown, SARIF (`2.1.0`), and self-contained HTML reports provide review-ready formats for humans and CI pipelines.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
python -m contagio --help
```

The repository intentionally contains no comments in its Python source files. Tests use temporary files and cover each supported input format, detector categories, indexed matching, clustering, semantic matching with a deterministic fake encoder, provenance, report serialization, threshold behavior, and CLI rendering.

## Test & benchmark results

All automated checks and synthetic/realistic end-to-end benchmarks were run on Python `3.14.5` (`Windows`):

| Check | Scope | Result |
| --- | --- | --- |
| `pytest -v --cov=contagio` | 52 unit & integration tests across 8 test modules | **52 passed in 2.16s** (`90%` statement coverage) |
| `ruff check .` | Lint rules (`E`, `F`, `I`, `UP`, `B`) | **All checks passed** |
| Realistic multi-format scan | 650 records (`train_sft.jsonl.gz` 500 + `eval_dev.parquet` 100 + `mmlu_sample.csv` 50) with `--key-field`, `--group-field`, `--ngram-size 6`, `--similarity-mode partial`, `--min-tokens 3` | **0.361s** total (`0.138s` load, `0.222s` match); 11 findings (6 high, 4 medium, 1 low), `3.00%` test contamination rate, exit code `2` on `--fail-on high` |
| Sharded directory + config scan | 2,500 records across 3 JSONL shards via auto-discovered `.contagio.toml` (`max_findings = 50`) across `json`, `jsonl`, `markdown`, `sarif`, and `html` | **0.133s** total (`0.084s` load, `0.048s` match); 50 prioritized findings emitted from 125 detected, `5.00%` test contamination rate |

## Repository layout

```text
Contagio/
├── .github/workflows/ci.yml
├── LICENSE
├── README.md
├── docs/
│   ├── advanced-engine.md
│   └── usage.md
├── pyproject.toml
├── src/contagio/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── detectors.py
│   ├── embeddings.py
│   ├── loaders.py
│   ├── matching.py
│   ├── models.py
│   ├── normalize.py
│   ├── reporting.py
│   ├── scanner.py
│   └── similarity.py
└── tests/
    ├── fixtures/
    ├── test_cli.py
    ├── test_config_reporting.py
    ├── test_detectors.py
    ├── test_embeddings.py
    ├── test_loaders.py
    ├── test_matching.py
    ├── test_normalize.py
    └── test_provenance.py
```

## License

Contagio is released under the MIT License. Copyright belongs to [ak495867](https://github.com/ak495867).
