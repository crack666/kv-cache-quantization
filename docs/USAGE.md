# Usage: profiling suite, backends, benchmarks

Details moved out of the front-page README. Content unchanged.

## Repository Structure

```
.
├── scripts/
│   ├── profiler_suite.py           # Main CLI: profiling + benchmarks (PPL, Needle)
│   ├── benchmarks/
│   │   ├── needle_haystack.py      # Needle-in-a-Haystack (RULER-style echo-prompt)
│   │   └── perplexity.py           # WikiText-2 / PG-19 sliding-window PPL
│   ├── core/
│   │   ├── model_loader.py         # HF model loading with KV-quant config
│   │   ├── kv_cache.py             # Cache patching, size measurement, timings
│   │   ├── vram_profiler.py        # CUDA peak memory tracking
│   │   └── metrics.py              # Prefill latency, decode throughput
│   ├── aggregate_long_context.py   # Combine the long-context JSONs into tables
│   ├── statistical_tests.py        # Spearman, Mann-Whitney, sign test
│   ├── generate_*.py               # Table/figure generation
│   ├── verify_*_numbers.py         # Check the thesis numbers against the raw data
│   ├── ollama/, vllm/, agentik/    # Side studies, not part of the thesis
│   └── legacy/                     # Early phase A pipeline
├── results/
│   ├── raw/                        # JSON measurement files
│   │   ├── long_context_final/     # Thesis dataset: 4k–32k runs (MANIFEST)
│   │   └── README.md               # Which directory is used for what
│   ├── figures/                    # Generated plots (PDF)
│   ├── tables/                     # LaTeX tables
│   └── qwen4_probe/                # Side study Qwen4 vs Qwen3.8 (README, figures, raw data)
├── requirements.txt
├── environment.yml
└── README.md
```

The thesis tables and figures read `results/raw/long_context_final/`; `results/raw/README.md` lists
every raw directory. (Until 21.12.2026 the tree showed `raw/long_context/` as the 4k–32k thesis runs;
that directory is the first run under the old protocol, measured 21.12.2026 against the scripts.)

---

## Quick Start

### 1. Setup Environment

```bash
conda env create -f environment.yml
conda activate kv-quant
# or
pip install -r requirements.txt
```

The `sage` attention backend is optional and not on PyPI in version 2.x; install it by hand, see
the comment in `requirements.txt`. (Until 20.12.2026 both files required `sageattention>=2.2.0`,
and `environment.yml` a conda build of PyTorch that does not exist, so neither install resolved.)

### 2. Run Profiling

```bash
# Full profiling + benchmarks for one model
python scripts/profiler_suite.py \
  --model mistralai/Mistral-7B-v0.1 \
  --attn-backend sdpa \
  --kv-quant none int8-hqq int4-hqq int2-hqq int2-hqq-kivi \
  --context-lengths 4096 8192 16384 32768 \
  --benchmarks ppl needle \
  --output-dir results/raw/long_context/ \
  --seed 42

# Minimal: profile one model, FP16 only
python scripts/profiler_suite.py --model gpt2 --context-lengths 128 256
```

**Output:** One JSON per (backend × kv-quant) combination containing:
- Measurements per context length (prefill, decode, VRAM, KV size, power)
- Perplexity (reference + quantized + delta)
- Needle-in-a-Haystack trials (per depth × context length)

### Power Measurement

GPU power sampling via NVML is **enabled by default** on CUDA devices. A background thread samples `nvmlDeviceGetPowerUsage()` at 20 Hz during decode — the overhead is negligible (<0.1% CPU, no GPU impact).

Output fields per context length:
- `avg_power_watts` — mean GPU power draw during decode (Watts)
- `energy_mj_per_token` — energy per generated token (millijoules)

To disable (e.g. on systems without NVML): `--no-measure-power`

### 3. Patch Benchmarks (re-run without re-profiling)

If a benchmark needs to be re-run (e.g. after fixing the needle prompt), patch existing result files without repeating expensive profiling:

```bash
# Re-run needle on all Mistral results
python scripts/profiler_suite.py \
  --model mistralai/Mistral-7B-v0.1 \
  --patch results/raw/long_context/mistral_7b_*.json \
  --benchmarks needle

# Re-run PPL on a specific file, no backup
python scripts/profiler_suite.py \
  --model mistralai/Mistral-7B-v0.1 \
  --patch results/raw/long_context/mistral_7b_v0.1_sdpa_fp16_20260502_152932.json \
  --benchmarks ppl --no-backup
```

### 4. Analyze Results

```bash
python scripts/aggregate_long_context.py      # CSV + LaTeX table into results/tables/
python scripts/statistical_tests.py           # Spearman, Mann-Whitney, sign test
python scripts/generate_thesis_plots.py       # figures into results/figures/thesis/
python scripts/pareto_analysis.py             # pareto_front.pdf/.png, budget table on stdout
python scripts/verify_thesis_numbers.py       # thesis tables vs. raw JSONs, expects 0 deviations
python scripts/verify_derived_numbers.py      # derived numbers in the text vs. CSV
python -m unittest discover tests             # tests of the scripts, no GPU; the profiler tests need torch
```

Contexts that ran out of memory are stored as stubs (`"skipped": true`). `aggregate_long_context.py` and
`merge_summary.py` leave them out, use the longest measured context and say so. `profiler_suite.py` saves the
measurements before it starts the benchmarks; if a benchmark runs out of memory, add it later with `--patch`.

The older `aggregate_results.py` and `analyze_delta_ppl.py` live in `scripts/legacy/analysis/`.
(Until 18.12.2026 this section pointed to them under `scripts/`, where they no longer exist.)

`generate_thesis_plots.py` writes eight of the nine thesis figures; `pareto_front` comes from
`pareto_analysis.py` (measured 21.12.2026 by running both). Until 21.12.2026 the README said
`generate_thesis_plots.py` regenerates every thesis figure, and `pareto_analysis.py` was missing here.

---

## Quantization Backend

We use **HQQ (Half-Quadratic Quantization)** via HuggingFace Transformers:

| Config | Bits | Group Size | `axis` | Mode |
|--------|------|-----------|------|------|
| `int8-hqq` | 8 | 64 | 1 (per token) | same axis for keys and values |
| `int4-hqq` | 4 | 64 | 1 (per token) | same axis for keys and values |
| `int2-hqq` | 2 | 64 | 1 (per token) | same axis for keys and values |
| `int2-hqq-kivi` | 2 | 64 | Keys: 0 (per channel), Values: 1 | split axes (KIVI) |

(Until 23.12.2026 this table said axis 0 for the three HQQ configs and group size 16 for INT2. The raw
files in `long_context_final/` record `axis_key: 1`, and the thesis, section on the configurations,
uses group size 64 throughout.)

**Residual Length**: 128 tokens (last 128 KV entries remain in FP16).

---

## Needle-in-a-Haystack Benchmark

Tests whether KV-cache quantization destroys long-range retrieval ability.

- **Format**: Completion/echo-prompt (RULER-style, base-model friendly)
- **Needle**: `"The special magic number for this experiment is 7492."`
- **Prompt**: `"The special magic number for this experiment is"` (model completes)
- **Scoring**: Case-insensitive string match (`"7492" in output`)
- **Reference**: Hsieh et al. (2024), "RULER", COLM 2024

---

## CLI Reference (`profiler_suite.py`)

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | *(required)* | HuggingFace model ID or local path |
| `--attn-backend` | `sdpa` | Attention backend(s): `sdpa`, `eager`, `flash_attention_2`, `sage` |
| `--kv-quant` | `none` | Quant config(s): `none`, `int8-hqq`, `int4-hqq`, `int2-hqq`, `int2-hqq-kivi` |
| `--context-lengths` | `1024 4096 8192 16384` | Context lengths to profile |
| `--benchmarks` | *(none)* | Benchmarks to run: `ppl`, `needle`, `mmlu`, `hellaswag` |
| `--warmup-runs` | `2` | Warmup iterations before measuring |
| `--measure-runs` | `5` | Timed measurement iterations |
| `--decode-tokens` | `128` | Tokens to generate for decode throughput |
| `--no-measure-power` | `false` | Disable GPU power sampling |
| `--residual-length` | `128` | FP16 residual buffer length (KIVI) |
| `--output-dir` | `results/raw/` | Output directory for JSON files |
| `--summary-file` | *(none)* | Compact summary JSON path |
| `--patch` | *(none)* | Patch existing JSON(s) with new benchmarks |
| `--seed` | `42` | Random seed for reproducibility |
