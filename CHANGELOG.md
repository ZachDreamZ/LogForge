# Changelog

## v15.0 (LogForge-24M) & v4.0 (LogForge-55M) — 2026-12-10
- **9-Invariant Grounding Verifier:** Balanced bracket checks, multi-KV swallow rejection, unmatched `]` checks, and unparameterized 5+ digit leak detection (`0 / 20,996` false violations on `train.jsonl`).
- **Neural-Header + Universal-Body Hybrid Rescue (`T2_HYBRID`):** 8x unseen-template accuracy jump by combining verified neural headers with bijective universal body tokenization.
- **Upgraded `T3_UNIVERSAL` Parser:** Added Spark/JVM `YY/MM/DD`, Windows CBS trailing comma, multi-word `[thread]` skipping, single-letter logcat levels, and RFC 3164 `host daemon[pid]:`.
- **`NC08b` Precision-Pruned Tier-0 Cache (`1,091` rules, `conf=0.9990`):** Rebuilt strictly from `train.jsonl` with `0 / 20,996` training errors.
- **Verified Benchmarks:** `97.81%` GA / `97.77%` PA / `99.93%` `--strict` precision (24M) and `99.98%` `--strict` precision on val (55M), `0/2000` false accepts on unseen HPC holdout.
