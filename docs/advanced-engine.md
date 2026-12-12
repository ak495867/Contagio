# Contagio Advanced Engine

Contagio separates candidate generation from evidence scoring. Exact fingerprints are indexed in hash maps, while approximate matching uses token shingles (and optional character n-gram shingles via `--char-shingle-size`) as an inverted index. A record is compared only with records sharing at least one eligible shingle. Buckets above `max_bucket_size` are ignored to prevent common boilerplate from creating quadratic work. Approximate matching supports `ratio`, `partial`, `token_set`, and `max` scoring modes with batch RapidFuzz dispatch, while `--ngram-size` enables contiguous n-gram containment detection.

The report exposes `exact_candidates`, `approximate_candidates`, `approximate_comparisons`, `ngram_candidates`, and `semantic_candidates` under `metrics.matching`, plus `metrics.contamination` rates and `metrics.timings`. Findings are prioritized by severity and similarity so medium/low findings never starve high-severity matches under `max_findings`.

## Clustering

Within each split bucket (including unlabeled records), approximate matches across input sources become edges in a symmetric union-find graph. Connected components with at least two records are emitted as synthetic-duplication clusters without double-reporting cross-split overlap. Exact fingerprints determine whether a cluster is labeled `exact_or_near_duplicate`; otherwise it is labeled `near_duplicate`. Cluster provenance includes every participating source, source digest, row index, row key, and split value.

## Semantic matching

Semantic matching is opt-in. The `semantic` optional dependency installs SentenceTransformers, while the base package does not download models. When `--semantic-model` is supplied, Contagio encodes eligible non-empty texts in batches with fingerprint deduplication and optional disk caching (`--semantic-cache-dir`), L2-normalizes vectors, computes cosine similarity through a matrix product, selects the top-k neighbors with partial selection (`argpartition`), and keeps matches above `semantic_threshold`. Findings record the model identifier, threshold, rank, and score.

The semantic backend is intentionally lazy. Importing Contagio does not load a model. A missing semantic dependency produces an actionable runtime error only when semantic matching is requested.

## Provenance

Each input source is hashed iteratively with SHA-256 while streaming rows. The summary records the absolute source path, source digest, byte size, row count, filtered count, field list, split counts, and configured row identifier field. Each record carries the same source digest, a zero-based index, and a stable row key. A configured row identifier takes precedence; otherwise the row index is used.

Pair findings expose `provenance.left` and `provenance.right`. Cluster findings expose a `provenance.records` list. The full detector configuration is stored in the report so a finding can be reproduced with the same thresholds and matching limits.

## Operational guidance

Use `--min-tokens` or `--ignore-fingerprint` to suppress boilerplate and trivial short-answer matches. Use `--key-field` for prompt/response datasets where question overlap should be detected independently of the generated answer. Use `--similarity-mode partial` or `--ngram-size` when benchmark questions may be wrapped inside longer system prompts or multi-turn chats. Use lower `max_bucket_size` values when a dataset contains repeated templates, increase `shingle_size` for longer documents, and enable `--char-shingle-size` for short paraphrases that share few multi-word shingles.
