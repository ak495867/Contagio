# Contagio Advanced Engine

Contagio separates candidate generation from evidence scoring. Exact fingerprints are indexed in hash maps, while approximate matching uses token shingles as an inverted index. A record is compared only with records sharing at least one eligible shingle. Buckets above `max_bucket_size` are ignored to prevent common boilerplate from creating quadratic work.

The report exposes `exact_candidates`, `approximate_candidates`, and `approximate_comparisons` under `metrics.matching`. These values distinguish the number of indexed relationships from the number of fuzzy comparisons that were actually executed.

## Clustering

Within each split bucket (including unlabeled records), approximate matches across input sources become edges in a symmetric union-find graph. Connected components with at least two records are emitted as synthetic-duplication clusters without double-reporting cross-split overlap. Exact fingerprints determine whether a cluster is labeled `exact_or_near_duplicate`; otherwise it is labeled `near_duplicate`. Cluster provenance includes every participating source, source digest, row index, row key, and split value.

## Semantic matching

Semantic matching is opt-in. The `semantic` optional dependency installs SentenceTransformers, while the base package does not download models. When `--semantic-model` is supplied, Contagio encodes non-empty text in batches, normalizes vectors, computes cosine similarity through a matrix product, and keeps the top-k neighbors above `semantic_threshold`. Findings record the model identifier, threshold, rank, and score.

The semantic backend is intentionally lazy. Importing Contagio does not load a model. A missing semantic dependency produces an actionable runtime error only when semantic matching is requested.

## Provenance

Each input source is hashed with SHA-256 after loading. The summary records the absolute source path, source digest, byte size, row count, field list, split counts, and configured row identifier field. Each record carries the same source digest, a zero-based index, and a stable row key. A configured row identifier takes precedence; otherwise the row index is used.

Pair findings expose `provenance.left` and `provenance.right`. Cluster findings expose a `provenance.records` list. The full detector configuration is stored in the report so a finding can be reproduced with the same thresholds and matching limits.

## Operational guidance

Use lower `max_bucket_size` values when a dataset contains boilerplate text repeated across many rows. Increase `shingle_size` for longer documents when lexical candidate sets are too broad. Use semantic matching for paraphrases that share little vocabulary, and treat semantic findings as review candidates rather than automatic proof of contamination.
