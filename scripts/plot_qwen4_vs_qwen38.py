"""Qwen4-35B-A3B vs Qwen3.8-27B: recompute the published numbers and draw the figures.

Reads only files that are committed in this repository (results/qwen4_probe/...).
It needs no network and no GPU, only matplotlib.

    python scripts/plot_qwen4_vs_qwen38.py           # summary.json + figures (light and dark)
    python scripts/plot_qwen4_vs_qwen38.py --check   # print the numbers, write nothing

Statistics: exact two-sided McNemar test on paired items (same tasks or questions for
both models); 95 % Wilson score interval for single solve rates.

Detailed lab notes (German): results/qwen4_probe/FINDINGS.md, sections 2, 5 and 5.2.
"""
from __future__ import annotations

import json
import statistics
import sys
from math import comb, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "results" / "qwen4_probe"
RAW = PROBE / "raw"
FIG = PROBE / "figures"

Q38, Q4 = "Qwen3.8-27B", "Qwen4-35B-A3B"
# Weight quantization as served: Ollama library tag qwen3.8:27b and Unsloth's dynamic GGUF
# (tag qwen4-ud:35b-a3b-q4_K_XL). Ollama's metadata says Q4_K_M for both, because that is the
# GGUF file type; the Unsloth file keeps some tensors at higher precision.
WQ = {Q38: "Q4_K_M", Q4: "UD-Q4_K_XL"}
KV = "q8_0"  # KV cache type of every run on these pages (Ollama OLLAMA_KV_CACHE_TYPE)
QUANT = f"weights {WQ[Q38]} / {WQ[Q4]}, KV cache {KV}"


# --------------------------------------------------------------------------- statistics
def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def paired(a: dict, b: dict) -> dict:
    """a, b: item -> 0/1 (or bool). Only items present in both count."""
    keys = sorted(set(a) & set(b))
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    return {"n": len(keys), "only_a": only_a, "only_b": only_b, "p": mcnemar(only_a, only_b)}


# --------------------------------------------------------------------------- SWE-bench
def swe_run(path: str) -> dict:
    return json.loads((PROBE / path / "aufgaben.json").read_text(encoding="utf-8"))


def swe_composite(base: dict, patch: dict) -> dict:
    """Pool-`agent` view: 131k run, the tasks that hit the 131k context limit re-run at 262k."""
    out = dict(base)
    out.update(patch)
    return out


def swe() -> dict:
    q38_131k = swe_run("agentik_denken/q38")
    runs = {
        "no_thinking": {Q38: swe_run("agentik/q38"), Q4: swe_run("agentik/q4")},
        # Model-card default effort: Qwen4 `high`, Qwen3.8 `xhigh`.
        "card_default": {Q38: swe_composite(q38_131k, swe_run("agentik_denken/q38k")),
                         Q4: swe_run("agentik_denken/q4")},
        "xhigh": {Q38: swe_composite(q38_131k, swe_run("agentik_denken/q38k")),
                  Q4: swe_run("agentik_denken/q4x")},
    }
    out = {}
    for mode, pair in runs.items():
        row = {}
        for model, tasks in pair.items():
            solved = [t for t, v in tasks.items() if v["geloest"]]
            k, n = len(solved), len(tasks)
            lo, hi = wilson(k, n)
            exits: dict[str, int] = {}
            for v in tasks.values():
                if not v["geloest"]:
                    exits[v["exit"]] = exits.get(v["exit"], 0) + 1
            row[model] = {
                "solved": k, "n": n, "rate": k / n, "ci95": [lo, hi],
                "minutes_total": sum(v["dauer"] for v in tasks.values()) / 60,
                "steps_median_solved": statistics.median(tasks[t]["schritte"] for t in solved),
                "unsolved_by_exit": exits,
            }
        pr = paired({t: v["geloest"] for t, v in pair[Q4].items()},
                    {t: v["geloest"] for t, v in pair[Q38].items()})
        row["paired_qwen4_vs_qwen38"] = {"only_qwen4": pr["only_a"], "only_qwen38": pr["only_b"],
                                         "n": pr["n"], "p": pr["p"]}
        out[mode] = row
    out["qwen38_xhigh_131k_only"] = {"solved": sum(v["geloest"] for v in q38_131k.values()),
                                     "n": len(q38_131k),
                                     "minutes_total": sum(v["dauer"] for v in q38_131k.values()) / 60}
    return out


# --------------------------------------------------------------------------- standard benchmarks
def one(pattern: str) -> dict:
    files = sorted(RAW.glob(pattern))
    if len(files) != 1:
        sys.exit(f"expected exactly one file for {pattern}, found {len(files)}")
    return json.loads(files[0].read_text(encoding="utf-8"))


BENCH = [  # label, task, metric, note
    ("IFEval\n(prompt strict)", "ifeval", "prompt_level_strict_acc,none", "541 prompts"),
    ("MMLU-Pro", "mmlu_pro", "exact_match,custom-extract", "40 per subject"),
    ("Global-MMLU\n(German)", "global_mmlu_de_gen", "exact_match,flexible_extract", "285 questions"),
    ("MGSM\n(German, rescored)", "mgsm_native_cot_de", "exact_match,boxed-fett-letzte", "250 problems"),
    ("BBH", "bbh_cot_zeroshot", "exact_match,flexible-extract", "20 per subtask"),
    ("AIME 2025\n(thinking on)", "aime25", "exact_match,none", "30 problems"),
]


def items(run: dict, task: str, metric: str) -> dict:
    per = run["evals"]["tasks"][task]["per_item"]
    return {(sub, i): float(v) for sub, ms in per.items() for i, v in ms[metric]}


def benchmarks() -> list[dict]:
    runs = {Q38: one("qwen3_8_27b_kvq8_0_nacht-q38-q8_2*.json"),
            Q4: one("qwen4_ud_35b_a3b_q4_k_xl_kvq8_0_nacht-q4-q8_2*.json")}
    aime = {Q38: one("qwen3_8_27b_kvq8_0_nacht-q38-q8-aime_*.json"),
            Q4: one("qwen4_ud_35b_a3b_q4_k_xl_kvq8_0_nacht-q4-q8-aime_*.json")}
    out = []
    for label, task, metric, note in BENCH:
        src = aime if task == "aime25" else runs
        a, b = items(src[Q4], task, metric), items(src[Q38], task, metric)
        pr = paired(a, b)
        out.append({"label": label.replace("\n", " "), "label_plot": label, "task": task,
                    "metric": metric, "note": note, "n": pr["n"],
                    Q38: 100 * sum(b.values()) / len(b), Q4: 100 * sum(a.values()) / len(a),
                    "only_qwen4": pr["only_a"], "only_qwen38": pr["only_b"], "p": pr["p"]})
    return out


# --------------------------------------------------------------------------- throughput, memory
def perf() -> dict:
    base = {Q38: one("qwen3_8_27b_kvq8_0_qwen38-baseline-0.40.21_*.json"),
            Q4: one("qwen4_ud_35b_a3b_q4_k_xl_kvq8_0_qwen4-udq4kxl-0.40.21_*.json")}
    night = one("qwen4_ud_35b_a3b_q4_k_xl_kvq8_0_nacht-q4-q8_2*.json")
    out = {"vram_total_mib": base[Q4]["hardware"]["vram_total_mb"], "gpu": base[Q4]["hardware"]["gpu_name"]}
    for model, run in base.items():
        rows = {}
        meas = list(run["measurements"]) + (list(night["measurements"]) if model == Q4 else [])
        for m in meas:
            b = m["buffers"]
            rows[m["context_len"]] = {
                "prefill_tok_s": m["prefill_tokens_per_sec"], "decode_tok_s": m["decode_tokens_per_sec"],
                "gpu_mib": b["total_gpu_mib"], "kv_mib": b["kv_mib"],
                "weights_gpu_mib": b["model_gpu_mib"], "weights_ram_mib": b["model_cpu_mib"],
                "estimated": False}
        out[model] = rows
    # Qwen3.8 at 262k was not measured in this series. Same weights, KV grows linearly:
    # 131k total + another 131k worth of KV cache (FINDINGS.md section 2).
    r = out[Q38][131072]
    out[Q38][262144] = {"gpu_mib": r["gpu_mib"] + r["kv_mib"], "kv_mib": 2 * r["kv_mib"],
                        "weights_gpu_mib": r["weights_gpu_mib"], "weights_ram_mib": r["weights_ram_mib"],
                        "prefill_tok_s": None, "decode_tok_s": None, "estimated": True}
    return out


# --------------------------------------------------------------------------- drawing
THEMES = {  # dataviz reference palette: categorical slots 1 and 2, chrome and ink
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", Q38: "#257de0", Q4: "#f47230"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", Q38: "#338ced", Q4: "#e76624"},
}
DPI = 150
CSS_PX = DPI / 96  # device pixels per CSS pixel


def setup(plt, th, w, h, ncols=1):
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
                         "font.size": 10, "text.color": th["ink"], "axes.labelcolor": th["ink2"],
                         "xtick.color": th["ink2"], "ytick.color": th["ink2"]})
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), dpi=DPI, facecolor=th["surface"])
    axes = axes if ncols > 1 else [axes]
    for ax in axes:
        ax.set_facecolor(th["surface"])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(th["axis"])
        ax.tick_params(length=0)
        ax.yaxis.grid(True, color=th["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def heading(fig, th, title, subtitle, top=0.965):
    fig.text(0.012, top, title, fontsize=13, fontweight="semibold", color=th["ink"], va="top")
    fig.text(0.012, top - 0.07, subtitle, fontsize=9, color=th["ink2"], va="top")


def legend(fig, th, x=0.012, y=0.80):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=th[m], label=f"{m}  {WQ[m]}") for m in (Q38, Q4)],
               loc="upper left", bbox_to_anchor=(x, y), ncol=2, frameon=False,
               fontsize=9.5, handlelength=1.0, handleheight=1.0, labelcolor=th["ink"])


def footnote(fig, th, text, y=0.02):
    fig.text(0.012, y, text, fontsize=8, color=th["ink2"], va="bottom")


def column(ax, x, w, h, color, *, outline=False, th=None):
    """Column with 4 px rounded data end and square base (drawn after limits are fixed)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    rx = min(4 * CSS_PX * (x1 - x0) / bb.width, w / 2)
    ry = min(4 * CSS_PX * (y1 - y0) / bb.height, h)
    l, r = x - w / 2, x + w / 2
    verts = [(l, 0), (l, h - ry), (l, h), (l + rx, h), (r - rx, h), (r, h), (r, h - ry), (r, 0), (l, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO,
             MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    if outline:
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor="none", edgecolor=color,
                               linewidth=1.5, linestyle=(0, (3, 2))))
    else:
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none"))


def bar_geometry(ax, groups):
    """Column width capped at 24 CSS px, 2 CSS px surface gap inside a group."""
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    per_px = (x1 - x0) / bb.width
    w = min(0.34, 24 * CSS_PX * per_px)
    gap = 2 * CSS_PX * per_px
    return w, (w + gap) / 2


def grouped(ax, th, labels, values, fmt, ymax, *, err=None, outline=None, missing="not measured"):
    """values: {model: [v or None per group]}. Labels go above the bar (or above its whisker)."""
    n = len(labels)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(n), labels)
    w, off = bar_geometry(ax, n)
    for model, sign in ((Q38, -1), (Q4, 1)):
        for i, v in enumerate(values[model]):
            x = i + sign * off
            if v is None:
                ax.text(x, ymax * 0.02, missing, rotation=90, ha="center", va="bottom",
                        fontsize=7.5, color=th["ink2"])
                continue
            dashed = bool(outline and outline[model][i])
            column(ax, x, w, v, th[model], outline=dashed)
            top = v
            if err and err[model][i]:
                lo, hi = err[model][i]
                ax.plot([x, x], [lo, hi], color=th["ink2"], linewidth=1, solid_capstyle="round")
                ax.plot([x - w * 0.25, x + w * 0.25], [hi, hi], color=th["ink2"], linewidth=1)
                ax.plot([x - w * 0.25, x + w * 0.25], [lo, lo], color=th["ink2"], linewidth=1)
                top = hi
            ax.text(x, top + ymax * 0.018, fmt(v), ha="center", va="bottom", fontsize=8.5,
                    color=th["ink"], bbox={"facecolor": th["surface"], "edgecolor": "none", "pad": 0.6})


def fig_swe_solved(plt, th, s):
    fig, (ax,) = setup(plt, th, 8.4, 5.0)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.70, bottom=0.17)
    modes = [("no_thinking", "Thinking off"),
             ("card_default", "Thinking on, model-card default\nQwen4 high · Qwen3.8 xhigh"),
             ("xhigh", "Thinking on, both xhigh")]
    vals = {m: [100 * s[k][m]["rate"] for k, _ in modes] for m in (Q38, Q4)}
    err = {m: [[100 * c for c in s[k][m]["ci95"]] for k, _ in modes] for m in (Q38, Q4)}
    grouped(ax, th, [l for _, l in modes], vals, lambda v: f"{v:.0f}%", 118, err=err)
    ax.set_yticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
    for i, (k, _) in enumerate(modes):
        p = s[k]["paired_qwen4_vs_qwen38"]
        ax.text(i, 113, f"only Qwen4 {p['only_qwen4']} · only Qwen3.8 {p['only_qwen38']} · p = {p['p']:.2f}",
                ha="center", va="center", fontsize=8, color=th["ink2"])
    heading(fig, th, "SWE-bench Verified: 50 tasks solved, by thinking mode",
            f"Higher is better · {QUANT}, Ollama 0.40.21, mini-swe-agent (≤ 250 steps), "
            "one RTX 5090\nWhiskers: 95 % Wilson interval · p: exact McNemar on the same 50 tasks")
    legend(fig, th, y=0.80)
    q = s["qwen38_xhigh_131k_only"]
    footnote(fig, th, f"Qwen3.8 xhigh hit the 131k context limit on 4 tasks; they were re-run with 262k as in "
                      f"production (all 4 solved). At 131k only: {q['solved']}/{q['n']}.")
    return fig


def fig_swe_time(plt, th, s):
    fig, (ax,) = setup(plt, th, 8.4, 4.6)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.70, bottom=0.17)
    modes = [("no_thinking", "Thinking off"),
             ("card_default", "Thinking on, model-card default\nQwen4 high · Qwen3.8 xhigh"),
             ("xhigh", "Thinking on, both xhigh")]
    vals = {m: [s[k][m]["minutes_total"] for k, _ in modes] for m in (Q38, Q4)}
    grouped(ax, th, [l for _, l in modes], vals, lambda v: f"{v:.0f}", 400)
    ax.set_yticks(range(0, 401, 100), [f"{t} min" for t in range(0, 401, 100)])
    heading(fig, th, "SWE-bench Verified: wall-clock time for all 50 tasks",
            "Lower is better · sum of per-task agent time (model calls and commands), "
            f"same runs as the solve-rate chart\n{QUANT}, one RTX 5090")
    legend(fig, th, y=0.80)
    q = s["qwen38_xhigh_131k_only"]
    footnote(fig, th, "Thinking off: Qwen4 is faster per call but needs more steps (median 40 vs 27 per solved task). "
                      "Thinking on: Qwen4 needs fewer\nsteps and about half the output tokens per step. "
                      f"Qwen3.8 xhigh includes the 4 re-runs at 262k; at 131k only it took {q['minutes_total']:.0f} min.")
    return fig


def fig_bench(plt, th, rows):
    fig, (ax,) = setup(plt, th, 9.6, 5.0)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.72, bottom=0.22)
    vals = {m: [r[m] for r in rows] for m in (Q38, Q4)}
    grouped(ax, th, [r["label_plot"] for r in rows], vals, lambda v: f"{v:.1f}", 112)
    ax.set_yticks(range(0, 101, 20))
    for i, r in enumerate(rows):
        ax.text(i, 106, f"p = {r['p']:.2f}", ha="center", va="center", fontsize=8, color=th["ink2"])
    heading(fig, th, "Standard benchmarks (lm-eval 0.4.13): accuracy in %",
            "Higher is better · same questions for both models, thinking off except AIME 2025 · "
            f"p: exact McNemar\n{QUANT}, Ollama 0.40.21")
    legend(fig, th, y=0.81)
    footnote(fig, th, "Subsets with seed 42: MMLU-Pro 40 per subject (560), Global-MMLU German 285, BBH 20 per subtask "
                      "(540). MGSM rescored with one\nrule for both models (lm-eval's flexible-extract took '\\$\\$' "
                      "from Qwen4's LaTeX answers as the number). No difference is significant.")
    return fig


CTX = [(8192, "8k"), (32768, "32k"), (131072, "131k"), (262144, "262k")]


def fig_speed(plt, th, pf):
    fig, axes = setup(plt, th, 10.0, 4.8, ncols=2)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.64, bottom=0.17, wspace=0.18)
    for ax, key, title, ymax in ((axes[0], "prefill_tok_s", "Prefill, tokens/s", 4500),
                                 (axes[1], "decode_tok_s", "Decode, tokens/s", 180)):
        vals = {m: [pf[m].get(c, {}).get(key) for c, _ in CTX] for m in (Q38, Q4)}
        fmt = (lambda v: f"{v / 1000:.1f}k") if key == "prefill_tok_s" else (lambda v: f"{v:.0f}")
        grouped(ax, th, [l for _, l in CTX], vals, fmt, ymax)
        if key == "prefill_tok_s":
            ax.set_yticks(range(0, 4001, 1000), ["0", "1k", "2k", "3k", "4k"])
        ax.set_title(title, loc="left", fontsize=10, color=th["ink"], pad=8)
        ax.set_xlabel("context length", fontsize=9)
    heading(fig, th, "Throughput by context length (Ollama 0.40.21, MTP on)",
            "Higher is better · the MoE with 3B active parameters does not decode faster than the dense 27B\n"
            f"{QUANT}, one RTX 5090")
    legend(fig, th, y=0.805)
    footnote(fig, th, "Qwen4 prefill at 8k and 32k: two runs each, spread 4.7–16.0 s; the first run after "
                      "loading likely pays for paging in the Engram table, so the mean\nunderstates Qwen4. "
                      "Qwen3.8 at 262k was not measured in this series.")
    return fig


def fig_memory(plt, th, pf):
    fig, (ax,) = setup(plt, th, 8.4, 4.8)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.70, bottom=0.17)
    gib = 1024
    vals = {m: [pf[m][c]["gpu_mib"] / gib for c, _ in CTX] for m in (Q38, Q4)}
    est = {m: [pf[m][c]["estimated"] for c, _ in CTX] for m in (Q38, Q4)}
    grouped(ax, th, [l for _, l in CTX], vals,
            lambda v: f"{v:.1f}", 36, outline=est)
    cap = pf["vram_total_mib"] / gib
    ax.axhline(cap, color=th["ink2"], linewidth=1, linestyle=(0, (4, 3)), zorder=0.5)
    ax.text(-0.55, cap + 0.5, f"card: {cap:.1f} GiB", fontsize=8, color=th["ink2"], va="bottom")
    ax.set_yticks(range(0, 31, 10), [f"{t} GiB" for t in range(0, 31, 10)])
    ax.set_xlabel("context length", fontsize=9)
    ram = pf[Q4][131072]["weights_ram_mib"] / gib
    w4, w38 = (pf[m][131072]["weights_gpu_mib"] / gib for m in (Q4, Q38))
    heading(fig, th, f"VRAM held by Ollama, by context length (KV cache {KV})",
            f"Lower is better · Qwen4's KV cache is a third of Qwen3.8's, but its weights on the GPU are "
            f"larger ({w4:.1f} vs {w38:.1f} GiB),\nand it keeps another {ram:.1f} GiB in system RAM (Engram table)")
    legend(fig, th, y=0.80)
    footnote(fig, th, "Ollama buffers (total_gpu_mib), not the whole card. Dashed: Qwen3.8 at 262k computed "
                      "from 131k plus the extra KV cache, not measured.")
    return fig


def main() -> None:
    s, rows, pf = swe(), benchmarks(), perf()
    summary = {"source": "scripts/plot_qwen4_vs_qwen38.py", "models": [Q38, Q4],
               "quantization": {"weights": WQ, "kv_cache": KV}, "swe_bench_verified": s,
               "benchmarks": [{k: v for k, v in r.items() if k != "label_plot"} for r in rows],
               "throughput_memory": {m: {str(c): v for c, v in pf[m].items()} for m in (Q38, Q4)} |
                                    {"vram_total_mib": pf["vram_total_mib"], "gpu": pf["gpu"]}}
    for k in ("no_thinking", "card_default", "xhigh"):
        p = s[k]["paired_qwen4_vs_qwen38"]
        print(f"SWE {k:13s} Qwen3.8 {s[k][Q38]['solved']:2d}  Qwen4 {s[k][Q4]['solved']:2d}  "
              f"only {p['only_qwen4']}/{p['only_qwen38']}  p={p['p']:.3f}  "
              f"min {s[k][Q38]['minutes_total']:.0f}/{s[k][Q4]['minutes_total']:.0f}")
    for r in rows:
        print(f"{r['label']:28s} n={r['n']:3d}  Qwen3.8 {r[Q38]:5.1f}  Qwen4 {r[Q4]:5.1f}  p={r['p']:.2f}")
    if "--check" in sys.argv:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    for mode, th in THEMES.items():
        for name, make, arg in (("swe_bench_solved", fig_swe_solved, s), ("swe_bench_time", fig_swe_time, s),
                                ("standard_benchmarks", fig_bench, rows), ("throughput", fig_speed, pf),
                                ("vram", fig_memory, pf)):
            fig = make(plt, th, arg)
            suffix = "" if mode == "light" else "-dark"
            fig.savefig(FIG / f"{name}{suffix}.png", facecolor=th["surface"])
            plt.close(fig)
    (PROBE / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    print(f"wrote {FIG.relative_to(ROOT)} and summary.json")


if __name__ == "__main__":
    main()
