# Contagio

Contagio is a command-line dataset contamination microscope for machine-learning datasets. It scans JSON, JSONL, CSV, and Parquet files for train/test overlap, paraphrase leakage, temporal leakage, synthetic duplication, and benchmark contamination against explicitly supplied reference datasets.

> Contagio is an evidence generator. A finding identifies a suspicious relationship between records; it does not by itself establish intent, provenance, or scientific invalidity.

## Capabilities

| Detector | What it checks | Default severity |
| --- | --- | --- |
| Train/test overlap | Identical normalized text across train and evaluation-style splits | High |
| Paraphrase leakage | High-similarity text crossing train and evaluation-style splits | Medium |
| Temporal leakage | Training timestamps at or after the earliest evaluation timestamp | High |
| Synthetic duplication | Exact or highly similar repetition within the same split (or unlabeled records) | Medium or low |
| Benchmark contamination | Exact or highly similar matches against supplied reference files | High or medium |
| Semantic leakage | Optional embedding-near matches across train and evaluation splits | Medium |
| Semantic benchmark contamination | Optional embedding-near matches against reference datasets | Medium |

Contagio accepts any number of input files. Split labels can come from a column such as `split`, or can be inferred from filenames containing tokens such as `train`, `test`, `eval`, `validation`, `dev`, or `development`. Timestamp checks require an explicit timestamp column.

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
| JSON | `.json` | One object, an array of objects, or an object containing a `data` array |
| JSON Lines | `.jsonl`, `.ndjson` | One JSON object per non-empty line |
| Comma-separated values | `.csv` | A header row followed by records |
| Apache Parquet | `.parquet` | A tabular Parquet dataset readable by pandas |

By default, all fields except `--split-field`, `--timestamp-field`, and `--row-id-field` contribute to normalized text. Use repeated `--text-field` options to restrict comparison to selected fields. Normalization applies Unicode NFKC compatibility normalization, casefolds text, replaces punctuation and symbols with whitespace while keeping Unicode letters, combining marks, and digits, collapses whitespace, serializes structured values deterministically, and fingerprints the result with SHA-256.

## CLI reference

| Option | Purpose |
| --- | --- |
| `--input`, `-i` | Input dataset path; repeat for multiple datasets |
| `--reference`, `-r` | Benchmark reference path; repeat for multiple references |
| `--text-field` | Field included in comparison text; repeat as needed |
| `--split-field` | Column containing split labels |
| `--timestamp-field` | Column containing ISO-8601 timestamps |
| `--row-id-field` | Column used as a stable row identifier in provenance |
| `--paraphrase-threshold` | Train/test similarity threshold from `0` to `1` |
| `--duplicate-threshold` | Same-split similarity threshold from `0` to `1` |
| `--benchmark-threshold` | Reference similarity threshold from `0` to `1` |
| `--max-findings` | Maximum findings emitted |
| `--shingle-size` | Token shingle size used for approximate candidate generation |
| `--max-bucket-size` | Maximum size of a shingle bucket considered for comparisons |
| `--semantic-model` | Optional SentenceTransformers model name |
| `--semantic-threshold` | Cosine similarity threshold for semantic matches |
| `--semantic-top-k` | Maximum semantic neighbors considered per record |
| `--semantic-batch-size` | Embedding batch size |
| `--format` | `json`, `jsonl`, or `markdown` |
| `--output`, `-o` | Output path; stdout is used when omitted |
| `--fail-on` | Minimum severity that returns exit code `2` |

## Report structure

JSON reports contain tool metadata, input summaries, findings, metrics, and the effective configuration. Every finding includes a category, severity, source path, record indices, optional related records, similarity, and evidence values. JSONL reports emit one finding object per line followed by a summary object. Markdown reports provide a compact review table.

## Development

```bash
python -m pip install -e ".[dev]"
pytest
ruff check .
python -m contagio --help
```

The repository intentionally contains no comments in its Python source files. Tests use temporary files and cover each supported input format, detector categories, indexed matching, clustering, semantic matching with a deterministic fake encoder, provenance, report serialization, threshold behavior, and CLI rendering.

## Repository layout

```text
Contagio/
├── .github/workflows/ci.yml
├── LICENSE
├── README.md
├── docs/
│   └── advanced-engine.md
├── pyproject.toml
├── src/contagio/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── detectors.py
│   ├── embeddings.py
│   ├── loaders.py
│   ├── matching.py
│   ├── models.py
│   ├── normalize.py
│   ├── scanner.py
│   └── similarity.py
└── tests/
    ├── fixtures/
    ├── test_cli.py
    ├── test_detectors.py
    ├── test_embeddings.py
    ├── test_loaders.py
    ├── test_matching.py
    ├── test_normalize.py
    └── test_provenance.py
```

## License

Contagio is released under the MIT License. Copyright belongs to [ak495867](https://github.com/ak495867).
