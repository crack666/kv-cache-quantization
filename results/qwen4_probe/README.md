# Qwen4-35B-A3B vs Qwen3.8-27B on one RTX 5090

**Side study, not part of the thesis.** We measured whether the new MoE model Qwen4-35B-A3B
should replace the dense Qwen3.8-27B in a local, quantized setup: 4-bit weights (Qwen3.8
`Q4_K_M`, Qwen4 Unsloth `UD-Q4_K_XL`), KV cache `q8_0` for every run, Ollama, one 32 GB GPU.
Measured 4–8 December 2026.

The vendor's chart puts Qwen4 well ahead of Qwen3.8-27B in agentic coding, for example +19.6
points on DeepSWE. The common takeaway is that it beats every earlier Qwen. In our setup it does
not do so clearly:

- **Not clearly smarter.** On 50 real repository tasks (SWE-bench Verified) both models solve
  about the same number when each runs as its model card recommends: 44 vs 43 of 50. With
  thinking off it is 36 vs 37. On five standard benchmarks without thinking the gap is at most
  3 points. On AIME 2025 with thinking, Qwen4 is 13 points ahead, but on only 30 problems. None of
  the differences is significant.
- **The one lead is a trend, not proof.** Only when Qwen4 also thinks at the highest effort,
  `xhigh`, does it pull ahead: 49 vs 43, p = 0.07. That doubles its time.
- **Faster at agentic work only when thinking.** Its decode is not faster than the dense 27B at
  any context length (125 vs 140 tokens/s at 8k, 55 vs 66 at 262k), despite 3B active
  parameters. Its prefill at long context is faster (2,868 vs 1,626 tokens/s at 262k), and with
  thinking on it writes much less, so its 50 agent tasks finish in 129 instead of 307 minutes.
- **Hungrier for memory, despite MoE and a three times smaller KV cache.** From 8k to 131k
  context, Ollama holds 4.7 to 6.9 GiB more VRAM for Qwen4. At 262k, Qwen3.8's larger cache
  catches up and the gap shrinks to 1.9 GiB: 28.8 against 30.7 of 31.8 GiB. Both run entirely on
  the card at 262k; Qwen3.8 leaves 3.0 GiB, Qwen4 1.1 GiB, before the desktop takes its share.
  Qwen4 also keeps another 10.7 GiB in system RAM.

Decision for our own use: Qwen3.8-27B stays.

## Results

### Agentic coding: SWE-bench Verified, 50 tasks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/swe_bench_solved-dark.png">
  <img src="figures/swe_bench_solved.png" alt="SWE-bench Verified, 50 tasks solved. Thinking off: Qwen3.8 74 %, Qwen4 72 %, p = 1.00. Model-card default thinking: Qwen3.8 86 %, Qwen4 88 %, p = 1.00. Both xhigh: Qwen3.8 86 %, Qwen4 98 %, p = 0.07.">
</picture>

| Thinking | Qwen3.8-27B | Qwen4-35B-A3B | only Qwen4 / only Qwen3.8 solves | exact McNemar p |
|---|---:|---:|---:|---:|
| off | 37 | 36 | 6 / 7 | 1.00 |
| model-card default: Qwen4 `high`, Qwen3.8 `xhigh` | 43 | 44 | 4 / 3 | 1.00 |
| both `xhigh` | 43 | 49 | 7 / 1 | 0.07 |

Thinking helps Qwen4 reliably: from 36 to 44 solved, 8 tasks won and none lost (p = 0.008).
For Qwen3.8 the gain is not proven: from 37 to 43 solved, 10 tasks won and 4 lost (p = 0.18). At 131k
context only, thinking barely matters for it: 9 won and 7 lost.

Qwen3.8 thinks so long at `xhigh` that 4 tasks hit the 131k context limit. We re-ran them at
262k, the context we use in production, and it solved all 4. The table counts those re-runs.
At 131k only it solves 39, which would make the gap look like 44 vs 39.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/swe_bench_time-dark.png">
  <img src="figures/swe_bench_time.png" alt="Wall-clock time for all 50 tasks. Thinking off: Qwen3.8 94 min, Qwen4 116 min. Model-card default: Qwen3.8 307 min, Qwen4 129 min. Both xhigh: Qwen3.8 307 min, Qwen4 259 min.">
</picture>

### Standard benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/standard_benchmarks-dark.png">
  <img src="figures/standard_benchmarks.png" alt="Standard benchmarks, accuracy in percent, Qwen3.8 vs Qwen4: IFEval 81.3 vs 80.2, MMLU-Pro 77.9 vs 78.0, Global-MMLU German 89.5 vs 87.4, MGSM German 89.2 vs 86.8, BBH 90.2 vs 87.4, AIME 2025 66.7 vs 80.0. No difference is significant.">
</picture>

| Benchmark | items | Qwen3.8-27B | Qwen4-35B-A3B | p |
|---|---:|---:|---:|---:|
| IFEval, prompt strict | 541 | 81.3 | 80.2 | 0.63 |
| MMLU-Pro, 40 per subject | 560 | 77.9 | 78.0 | 1.00 |
| Global-MMLU German | 285 | 89.5 | 87.4 | 0.29 |
| MGSM German, rescored | 250 | 89.2 | 86.8 | 0.26 |
| BBH, 20 per subtask | 540 | 90.2 | 87.4 | 0.08 |
| AIME 2025, thinking on | 30 | 66.7 | 80.0 | 0.29 |

With thinking off, Qwen3.8 leads slightly on four of five benchmarks. With thinking on (AIME),
Qwen4 leads. Neither gap is significant. The 95 % intervals rule out a large deficit for Qwen4
without thinking, but not one of a few points.

### Throughput and memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/throughput-dark.png">
  <img src="figures/throughput.png" alt="Prefill and decode tokens per second at 8k, 32k, 131k and 262k context. Prefill: Qwen3.8 2.5k, 3.5k, 2.2k, 1.6k; Qwen4 1.1k, 3.7k, 3.4k, 2.9k. Decode: Qwen3.8 140, 148, 94, 66; Qwen4 125, 123, 89, 55.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/vram-dark.png">
  <img src="figures/vram.png" alt="VRAM held by Ollama in GiB at 8k, 32k, 131k and 262k: Qwen3.8 17.4, 18.5, 22.6, 28.8; Qwen4 24.3, 24.7, 27.3, 30.7. The card has 31.8 GiB.">
</picture>

| GiB unless noted | Qwen3.8 131k | Qwen4 131k | Qwen3.8 262k | Qwen4 262k |
|---|---:|---:|---:|---:|
| weights on the GPU | 15.0 | 22.7 | 15.0 | 22.7 |
| KV cache, q8_0 | 4.25 | 1.33 | 8.50 | 2.66 |
| compute buffers, second KV buffer, vision encoder | 3.4 | 3.2 | 5.4 | 5.3 |
| **VRAM held by Ollama, total** | **22.6** | **27.3** | **28.8** | **30.7** |
| weights in system RAM | 0.7 | 10.7 (Engram) | 0.7 | 10.7 (Engram) |
| prefill / decode, tokens/s | 2,222 / 94 | 3,391 / 89 | 1,626 / 66 | 2,868 / 55 |
| multi-needle over 5 depths | 5/5 | 5/5 | 5/5 | 5/5 |

Qwen4's KV cache is only a third of Qwen3.8's: 10 attention layers with 2 KV heads, against 16
layers with 4. Its weights on the GPU are half as large again, though. The smaller cache only
narrows the gap, from 6.9 GiB at 8k to 4.7 GiB at 131k and 1.9 GiB at 262k.

## Setup

| | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|
| architecture | dense, 64 layers (16 attention, rest Gated DeltaNet) | MoE, 3B active, 40 layers (10 attention with sparse selection, rest Gated DeltaNet), Engram table |
| weights | `Q4_K_M`, Ollama library `qwen3.8:27b` | `UD-Q4_K_XL`, Unsloth's dynamic 4-bit GGUF, keeps some tensors at higher precision. Ollama's metadata says `Q4_K_M` (the GGUF file type) |
| KV cache | `q8_0` in every run on this page: benchmarks, throughput, agent runs | same |
| runtime | Ollama 0.40.21 (llama.cpp b12973), one slot, MTP with 3 drafts | same, MTP with 4 drafts |
| sampling, thinking off | T 0.7, top_p 0.8, top_k 20, presence 1.5 | same |
| sampling, thinking on | T 1.0, top_p 0.95, top_k 20, presence 0, as on both model cards | same |
| default effort on the model card | `xhigh` | `high` |

**Agentic test.**
- Tasks: 50 fixed tasks from SWE-bench Verified, seed 42. The list is in
  [`agentik/instanzen.txt`](agentik/instanzen.txt).
- Agent: mini-swe-agent 2.4.6, one bash tool per call, at most 250 steps, context 131k. With
  thinking on, earlier thinking blocks stay in the history, as the model cards recommend.
- Grading: the official SWE-bench harness.
- Comparison: paired, on the same tasks. p is the exact two-sided McNemar test on the tasks
  only one model solved.

**Standard benchmarks.**
- Harness: lm-eval 0.4.13 against Ollama, context 32k, at most 4,096 new tokens, seed 42.
- AIME 2025 runs with thinking on, context 40k and at most 32k new tokens.
- Comparison: paired, the same questions for both models.
- MGSM rescoring: lm-eval's `flexible-extract` took the last "number" of the answer. It also
  matches `$$`, which Qwen4 puts around its LaTeX results. We rescored both models with one rule:
  the last `\boxed{}`, else the last bold expression with a number, else the last number.
  Unrescored, MGSM shows a misleading 11-point gap.

**Throughput.** Measured with the bench harness in `scripts/ollama/`: prompt of the given length,
256 decoded tokens, two runs each. VRAM is what Ollama itself reports for its buffers
(`total_gpu_mib`), not the whole card.

## Caveats

- **50 tasks is a small sample.** The 95 % interval for a single solve rate is about ±12
  points. A lead like the vendor's +19.6 on DeepSWE would have shown up; a gap of 5 to 10 points
  cannot be told apart from chance.
- **Not the vendor's setup.** The vendor benchmarks use BF16 weights, their own agent harnesses
  and partly other benchmarks (DeepSWE, Terminal Bench). We test what runs on one consumer GPU:
  4-bit weights and a generic agent. Our numbers do not contradict the vendor's; they show how
  much of the lead survives in this setup.
- **Temperature 1 with thinking.** One run per task and mode; a second run would reshuffle
  a few tasks.
- **262k was measured in separate runs** with the same harness and Ollama version: Qwen4 in the
  night of 4/5 December, Qwen3.8 on 8 December. Until 8 December this page showed Qwen3.8 at
  262k as "not measured", with a VRAM value computed from 131k (26.8 GiB, dashed). The
  measurement is 2.0 GiB higher: besides the main KV cache, the compute buffers and a second,
  smaller KV buffer grow with the context too.
- **Qwen4 is numerically sensitive in llama.cpp.** Any change to the computation path, even a
  different micro-batch size, shifts about 5 % of its top-1 tokens (KLD ≈ 0.015 against 0.0006
  for Qwen3.8). It does not show up in task scores, but it is a reason to prefer task benchmarks
  over perplexity for this model.

## Reproduce

```bash
python scripts/plot_qwen4_vs_qwen38.py --check   # recompute every number from the raw files
python scripts/plot_qwen4_vs_qwen38.py           # also writes summary.json and figures/
```

The script reads only files committed here and needs only matplotlib:
- per-task agent results: `agentik/*/aufgaben.json` and `agentik_denken/*/aufgaben.json`
- per-question benchmark results: `raw/*nacht*.json`
- throughput: `raw/*0.40.21*.json`

Running the experiments themselves takes the agent scripts in
[`scripts/agentik/`](../../scripts/agentik/README.md) and the Ollama harness in
[`scripts/ollama/`](../../scripts/ollama/README.md). Both READMEs are in German.

The full lab notes are in [`FINDINGS.md`](FINDINGS.md), also in German. They cover KV
sensitivity (KLD per cache type), key and value kurtosis compared with the thesis models, the
vendor's chart, and every intermediate run.
