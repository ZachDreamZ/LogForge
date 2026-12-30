<div align="center">

<img src="assets/banner.svg" alt="LogForge Banner" width="100%"/>

<br/>

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](train/cli.cpp)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(No%20Python%20%2F%20GPU)-10B981?style=for-the-badge)](build.sh)
[![SIMD](https://img.shields.io/badge/SIMD-AVX512--VNNI%20%7C%20AVX2%20%7C%20NEON-6366F1?style=for-the-badge)](train/platform.hpp)
[![Strict Precision](https://img.shields.io/badge/Strict%20Precision-99.93%25--99.98%25-38BDF8?style=for-the-badge)](#benchmarks)
[![Gates](https://img.shields.io/badge/Automated%20Gates-10%2F10%20PASS-22C55E?style=for-the-badge)](gate.mjs)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20%7C%20macOS-F59E0B?style=for-the-badge)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-A855F7?style=for-the-badge)](LICENSE)

<br/>

Parse raw logs into structured JSON with a standalone C++17 CLI. LogForge runs quantized Switch-MoE models on the CPU without Python or a GPU.

</div>

## First run

[Quick start](#quick-start) · [Example](#example-usage) · [Benchmarks](#benchmarks)

1. **Set up.** Download the [24M release archive](https://github.com/ZachDreamZ/LogForge/releases), extract it and open the `logforge24m` folder. Keep the weights, tokenizer and cache together.
2. **Try it.** Run `sh test.sh` on Linux or `.\test.ps1` in PowerShell. Then pipe the [sample HDFS log](#example-usage) into the CLI with `--explain` to inspect the JSON record.

---

## Why LogForge?

Modern log parsing forces an ugly trade-off: **fast heuristic parsers** (Drain, Spell) break without hand-written header regexes and score ~31–47% Parsing Accuracy, while **LLM parsers** (GPT-3.5, Llama-3-8B) require GPUs or cloud APIs, leak sensitive logs off-box, and cost orders of magnitude more to run.

**LogForge eliminates that trade-off:**
- **Tiny & Local-First:** `24.45M` (`25 MB` INT8) or `54.92M` (`55 MB` INT8) weights, `~22 ms` cold start, links **only** `libc`/`libm` on Linux and `KERNEL32.dll`/`msvcrt.dll` on Windows.
- **Strict RFC 8259 JSON Output:** Extracts all 5 structured fields (`ts`, `level`, `component`, `event`, `params`) in one pass with FSM grammar-constrained decoding (`100.0%` JSON validity).
- **Enterprise-Grade Safety:** Built-in **9-Invariant Grounding Verifier**, calibrated `--strict` abstention with `--dlq` zero-loss dead-letter routing (**99.93%–99.98% precision**), and inline `--redact` PII/secret scrubbing.
- **Multi-Model Cascade:** Pass multiple `--ckpt` checkpoints to run fast single-seed decode first and escalate low-confidence lines to full ensemble voting automatically.

---

## Architecture

<div align="center">
  <img src="assets/architecture.svg" alt="LogForge Architecture" width="100%"/>
</div>

### Core Engine Innovations
1. **Tier-0 `NC08b` Compiled Template Cache (`1,091` rules, `0 / 20,996` train errors):** Precision-pruned strictly on `train.jsonl` for `0.004 ms` p50 latency on recurring log families (`88.7%` hit rate).
2. **Tier-2 Switch-MoE Pointer-Generator (`24.45M` / `54.92M` INT8):** 80 SwiGLU experts with Top-1 routing, a learned pointer-copy gate for verbatim parameter spans, and a zero-overhead JSON FSM grammar mask.
3. **9-Invariant Grounding Verifier:** Verifies exact raw-line grounding of `ts`, `component`, and every parameter, plus balanced brackets, no multi-KV `" = "` swallows, and no unparameterized 5+ digit leaks (`0 / 20,996` false violations on training gold).
4. **`T2_HYBRID` + `T3_UNIVERSAL` Zero-Shot Rescue:** When Tier-2 neural produces a grounded header on an unseen template, `T2_HYBRID` slices the exact raw message body and tokenizes it bijectively; unseen structured logs (Kubernetes JSON, Go Logfmt, RFC 5424 Syslog, Apache/Nginx CLF) fast-path through `T3_UNIVERSAL`.

---

## Benchmarks

<div align="center">
  <img src="assets/benchmarks.svg" alt="LogForge Benchmarks" width="100%"/>
</div>

### Direct On-Machine Evaluation (Blind Loghub-2k Test & Zero-Shot Holdout, 2 Xeon vCPUs)

| Model / Engine | Split & Protocol | GA | PA | FGA | FTA | 5-Field JSON Exact | `--strict` Precision (Cov) | Throughput (`p50`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LogForge-24M v15.0** (INT8, 25 MB) | Blind `test.jsonl` (15 families, 4,490) | **97.81%** | **97.77%** | **98.79%** | **87.38%** | **97.75%** | **99.93%** (97.0%) | **644 l/s** (`0.004ms`) |
| **LogForge-24M v15.0** (3-Seed Cascade) | Blind `test.jsonl` (15 families, 4,490) | — | — | — | — | **97.82%** | **99.95%** (97.0%) | 199 l/s (`0.004ms`) |
| **LogForge-55M v4.0** (INT8, 55 MB) | Blind `test.jsonl` (15 families, 4,490) | 95.44% | 97.75% | 97.57% | 85.74% | 97.73% | 99.91% (97.0%) | 332 l/s (`0.004ms`) |
| **LogForge-55M v4.0** (INT8, 55 MB) | `val.jsonl` (15 families, 4,514) | — | — | — | — | **97.81%** | **99.98%** — 1 err / 4,371 | 161 l/s (`0.004ms`) |
| **Drain** (Oracle-Header Body) | Academic protocol (gold headers stripped) | 72.83% | 30.85% | 75.91% | 35.55% | 0.00% | N/A | 57,874 l/s |
| **Drain** (Raw Line, No Regex) | Raw lines without header regexes | 15.89% | 0.00% | 28.36% | 0.00% | 0.00% | N/A | 91,797 l/s |
| **LogForge-24M / 55M** (Zero-Shot) | Unseen **HPC** holdout (2,000 lines) | 68.50% | **78.25%** | 37.78% | 33.33% | 1.20% | **0 / 2,000 false accepts** | 65 / 27 l/s |

<details>
<summary><b>View Per-Family Breakdown (Blind 15-Family Test Split, LogForge-24M v15.0)</b></summary>

| Family | GA | PA | Family | GA | PA | Family | GA | PA |
|---|---:|---:|---|---:|---:|---|---:|---:|
| **Apache** | **100.0%** | **100.0%** | **Hadoop** | 80.5% | 95.7% | **OpenStack** | **100.0%** | 98.7% |
| **OpenSSH** | **100.0%** | **100.0%** | **HealthApp** | **100.0%** | 98.3% | **Thunderbird** | 99.3% | 94.6% |
| **Proxifier** | **100.0%** | **100.0%** | **Linux** | **100.0%** | 98.7% | **Windows** | **100.0%** | 99.6% |
| **Spark** | **100.0%** | **100.0%** | **Mac** | 98.3% | 87.7% | **Zookeeper** | 98.7% | 99.0% |
| **BGL** | **100.0%** | 98.0% | **HDFS** | **100.0%** | 99.0% | **Android** | 90.3% | 97.3% |

</details>

### Comparison Against Published Peer-Reviewed SOTA

| Parser | Backbone & Size | Paradigm | Hardware | Published GA | Published PA | Published FTA | Full JSON + Abstain? |
|---|---|---|---|---:|---:|---:|---|
| **LogForge-24M v15.0** | Switch-MoE Pointer (**24.45M**) | Supervised + T0/T3 | **Local CPU (25 MB)** | **97.8%** *(2k)* / 68.5% *(0-shot)* | **97.8%** *(2k)* / 78.3% *(0-shot)* | **87.4%** *(2k)* | **Yes** |
| **Drain** ([ISSTA '24](https://wiki.strrl.dev/GTD/references/lapp/03-loghub-2.0-issta24)) | Prefix Tree (0 params) | Unsupervised | Local CPU | 85.0% *(2.0)* | 47.0% *(2.0)* | — | No |
| **UniParser** ([ISSTA '24](https://wiki.strrl.dev/GTD/references/lapp/03-loghub-2.0-issta24)) | BiLSTM | Supervised | GPU | — | 68.0% *(2.0)* | — | No |
| **LogPPT** ([ISSTA '24](https://wiki.strrl.dev/GTD/references/lapp/03-loghub-2.0-issta24) / [arXiv](https://arxiv.org/html/2404.18001v1)) | RoBERTa-base (**125M**) | Few-shot | GPU | ~70% *(2.0)* | 76.0% *(2.0)* / 92.0% *(2k)* | — | No |
| **LLMParser** ([arXiv:2404.18001](https://arxiv.org/html/2404.18001v1)) | Flan-T5 / LLaMA (**250M–7B**) | Supervised | GPU | — | 96.0% *(2k)* | — | No |
| **LibreLog** ([Ma et al.](https://www.researchgate.net/publication/400574026_Unsupervised_Accurate_and_Efficient_Log_Parsing_Using_Smaller_Open_Source_Large_Language_Models)) | **Llama-3-8B** (320× larger) | Unsupervised | Local GPU | 87.2% *(2.0)* | 85.4% *(2.0)* | 65.1% *(2.0)* | No |
| **LILAC** ([arXiv:2406.03376](https://arxiv.org/html/2406.03376v1)) | **GPT-3.5-Turbo** | Few-shot (20%) | Cloud API | 91.9% *(2.0)* | 87.1% *(2.0)* | 78.9% *(2.0)* | No |
| **AdaParser** ([arXiv:2406.03376](https://arxiv.org/html/2406.03376v1)) | **GPT-3.5-Turbo** | Few-shot | Cloud API | 96.3% *(2.0)* | 93.8% *(2.0)* | 87.9% *(2.0)* | No |

---

## Quick Start

### Option 1: Download Pre-Built Release (Recommended)
Grab the ready-to-run release archive (includes pre-trained INT8 `weights.q8.bin`, `data/neural_cache.bin`, and static Linux + Windows `.exe` binaries) from [**GitHub Releases**](https://github.com/ZachDreamZ/LogForge/releases):

```bash
unzip logforge24m_release_v15.0_enterprise.zip
cd logforge24m
sh test.sh
node tools/enterprise_bench.mjs
```

On Windows PowerShell 5.1+:
```powershell
Expand-Archive logforge24m_release_v15.0_enterprise.zip -DestinationPath .
cd logforge24m
.\test.ps1
```

### Option 2: Build From Source (Linux / macOS / Windows)
```bash
git clone https://github.com/ZachDreamZ/LogForge.git
cd LogForge
sh build.sh
```

### Example Usage
```bash
echo '081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating' | \
  ./bin/logjson_cli --ckpt weights.q8.bin --tok data/tokenizer.bin --load-cache data/neural_cache.bin --format jsonl --explain
```

---

## Enterprise CLI Reference

<details>
<summary><b>Click to expand full CLI flags, streaming, PII redaction, and fine-tuning commands</b></summary>

| Flag | Description |
|---|---|
| `--ckpt <path>` | INT8 (`LQ25`/`LQ55`) or FP32 (`LJ25`/`LJ55`) weights. Repeat `--ckpt` or comma-separate for multi-seed ensemble cascade. |
| `--load-cache <path>` | Load `NC08b` compiled Tier-0 template cache (`data/neural_cache.bin`). |
| `--strict` | High-precision mode (`conf >= 0.95` + 9-invariant verification). Low-confidence/OOD lines abstain cleanly. |
| `--dlq <path>` | Write abstained lines to a dead-letter file with guaranteed zero-loss accounting (`ACCEPT + DLQ == N`). |
| `--redact` | Scrub emails, IPv4s, JWTs, API keys, and `password=...` secrets from both `params` and `event` text. |
| `--stream` | Line-buffered real-time stdin streaming mode (`--batch 1` for sub-millisecond tailing). |
| `--format <tsv\|jsonl\|csv\|pretty>` | Output format (`--explain` adds tier, verification flag, and latency in `jsonl` mode). |
| `--cascade <on\|off>` | Multi-model cascade: decode with model 0 first, escalate to ensemble only when needed (default: `on`). |
| `--simd <auto\|avx512\|avx2\|neon\|scalar>` | Explicit SIMD backend override (verified bit-for-bit equivalent to scalar). |

### Fine-Tune on Your Own Log Family (Zero Python Required)
```bash
node tools/pack_dataset.mjs --tok data/tokenizer.bin --in my_logs.jsonl --out my_logs.bin
./bin/train --train my_logs.bin --val my_logs.bin --resume weights.q8.bin --out ckpt_custom.bin --steps 100 --batch 16 --lr 1e-4
./bin/logjson_cli --ckpt ckpt_custom.bin --tok data/tokenizer.bin --export-q8 weights_custom.q8.bin
```

</details>

---

## License

MIT License — see [LICENSE](LICENSE) for details.
