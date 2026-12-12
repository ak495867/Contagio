# Contagio Usage Guide

This guide covers common dataset contamination workflows, configuration files, and CI integration.

## 1. Train / Evaluation Split Auditing

When splits are in separate files, Contagio infers `train` and `test` from filenames (`train`, `training`, `test`, `testing`, `eval`, `evaluation`, `valid`, `validation`, `dev`, `development`):

```bash
contagio \
  --input data/train.jsonl.gz \
  --input data/eval_dev.parquet \
  --row-id-field id \
  --format markdown \
  --output contagio-report.md
```

When all splits live in a single file, specify `--split-field` (and optionally custom split labels):

```bash
contagio \
  --input data/dataset.parquet \
  --split-field split \
  --train-label sft \
  --test-label holdout
```

## 2. Instruction-Tuning & QA Datasets (`--key-field`)

In prompt/response datasets, combining `prompt` and `answer` can mask prompt-only leakage when the model answers differ. Use `--key-field` to match prompts independently while still checking full records:

```bash
contagio \
  --input data/train_sft.jsonl.gz \
  --input data/eval.jsonl \
  --key-field prompt \
  --min-tokens 3 \
  --include-snippets \
  --format html \
  --output report.html
```

Use `--min-tokens` (or `--min-chars` / `--ignore-fingerprint`) to filter trivial short answers such as `"yes"` or `"no"`.

## 3. Prompt-Wrapped & Pretraining Benchmark Audits

To detect benchmark questions embedded inside longer system prompts or pretraining documents, combine `--similarity-mode partial` with contiguous token n-gram containment (`--ngram-size`):

```bash
contagio \
  --input data/pretrain_shards/ \
  --reference references/mmlu.csv \
  --similarity-mode partial \
  --paraphrase-threshold 0.9 \
  --ngram-size 6 \
  --containment-threshold 0.8 \
  --benchmark-split train
```

For short paraphrases that share few multi-word shingles, enable character n-gram candidate generation with `--char-shingle-size 4`.

## 4. Temporal & Per-Entity Leakage

Check for training rows timestamped at or after the earliest evaluation timestamp—globally or per entity (e.g., `user_id`, `patient_id`, `ticker`) using `--group-field`:

```bash
contagio \
  --input data/events.parquet \
  --split-field split \
  --timestamp-field created_at \
  --group-field user_id
```

## 5. Semantic Paraphrase Matching

Install the optional `semantic` extra (`pip install -e ".[semantic]"`), then pass `--semantic-model` and `--semantic-cache-dir` to cache embeddings on disk across runs:

```bash
contagio \
  --input data/train.jsonl \
  --input data/test.jsonl \
  --reference references/benchmark.parquet \
  --semantic-model sentence-transformers/all-MiniLM-L6-v2 \
  --semantic-threshold 0.82 \
  --semantic-cache-dir .contagio_cache
```

## 6. Configuration File (`.contagio.toml` / `pyproject.toml`)

Contagio auto-discovers `.contagio.toml`, `contagio.toml`, or `[tool.contagio]` in `pyproject.toml` (or accepts `--config path/to/config.toml`). Explicit CLI flags always override config values:

```toml
input = ["datasets/"]
reference = ["references/mmlu.csv"]
row_id_field = "id"
key_field = ["prompt"]
min_tokens = 3
similarity_mode = "partial"
ngram_size = 6
containment_threshold = 0.8
max_findings = 200
format = "sarif"
fail_on = "high"
```

## 7. CI/CD & SARIF Integration

Fail CI builds when high-severity contamination is detected and upload SARIF (`2.1.0`) results to GitHub Code Scanning:

```bash
contagio \
  --config .contagio.toml \
  --format sarif \
  --output contagio.sarif \
  --fail-on high
```

Exit codes: `0` (below `--fail-on` threshold), `1` (invalid input or runtime error), `2` (`--fail-on` severity reached).
