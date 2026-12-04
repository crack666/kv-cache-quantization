#!/usr/bin/env python3
"""Standard-Benchmarks mehrerer Harness-JSONs nebeneinander, gepaart je Frage.

Liest den Block ``evals`` (Schema 2.1, ``bench_ollama.py --evals``). Je Aufgabe werden
die Einzelwerte aller Teilaufgaben gepoolt, also nach Fragenzahl gewichtet, wie lm-eval
es fuer die Gruppen mmlu_pro und bbh tut. Grundlage ist ``per_item``, nicht die
Kennzahl von lm-eval, damit Tabelle und Paarvergleich auf denselben Fragen stehen.

    python compare_evals.py A.json B.json            # Tabelle, dazu B gegen A gepaart
    python compare_evals.py A.json B.json C.json     # Tabelle, jeder gegen den ersten
    python compare_evals.py A.json B.json --markdown vergleich.md

Gepaart heisst: nur Fragen, die beide Laeufe haben (gleiche Teilaufgabe, gleiche
doc_id). Bei 0/1-Werten zaehlt der Vergleich die gekippten Fragen (nur A richtig, nur
B richtig) und prueft sie mit dem exakten McNemar-Test. Das trennt einen echten
Unterschied besser vom Rauschen als zwei Mittelwerte mit Standardfehler, denn die
meisten Fragen gehen in beiden Laeufen gleich aus. Dazu ein gepaartes Bootstrap-
Intervall (95 %) fuer die Differenz.

Schluessel der Einzelwerte: "metrik,filter" (seit 04.12.2026). Aeltere JSONs tragen
nur "metrik"; bei Aufgaben mit zwei Filtern stehen dort beide Filter vermischt, die
Zeile ist dann nicht auswertbar und wird als solche markiert.
"""

import argparse
import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

Items = Dict[str, Dict[Tuple[str, object], float]]


def load_run(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    ev = d.get("evals") or {}
    if not ev.get("tasks"):
        raise SystemExit(f"{path}: kein evals-Block mit Aufgaben")
    kv = (d.get("kv_quant") or {}).get("kv_cache_type", "?")
    return {
        "path": path,
        "id": d.get("experiment_id") or os.path.basename(path),
        "label": f"{d.get('model', '?')} | KV {kv} | think {ev.get('think', '?')}",
        "tasks": ev["tasks"],
    }


def task_items(entry: dict) -> Tuple[Items, set]:
    """{"metrik,filter": {(teilaufgabe, doc_id): wert}} und die Schluessel mit Doppeln."""
    out: Items = {}
    mixed = set()
    for sub, metrics in (entry.get("per_item") or {}).items():
        for key, pairs in metrics.items():
            bucket = out.setdefault(key, {})
            for doc_id, value in pairs:
                k = (sub, doc_id)
                if k in bucket:
                    mixed.add(key)  # mehrere Werte je Frage: Filter vermischt (altes Format)
                bucket[k] = float(value)
    return out, mixed


def mcnemar_p(b: int, c: int) -> float:
    """Exakter McNemar-Test, zweiseitig (Binomialtest auf die gekippten Fragen)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half = n * math.log(0.5)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
               for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def bootstrap_ci(diffs: List[float], reps: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def paired(a: Dict, b: Dict) -> Optional[dict]:
    common = sorted(set(a) & set(b), key=str)
    if not common:
        return None
    va = [a[k] for k in common]
    vb = [b[k] for k in common]
    diffs = [y - x for x, y in zip(va, vb)]
    res = {"n": len(common), "a": sum(va) / len(va), "b": sum(vb) / len(vb),
           "diff": sum(diffs) / len(diffs), "ci": bootstrap_ci(diffs)}
    if all(v in (0.0, 1.0) for v in va + vb):
        only_a = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
        only_b = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
        res.update(only_a=only_a, only_b=only_b, p=mcnemar_p(only_a, only_b))
    return res


def pct(v: Optional[float]) -> str:
    return "--" if v is None else f"{100 * v:.1f}"


def render(runs: List[dict]) -> str:
    lines: List[str] = []
    lines.append("## Laeufe\n")
    for i, r in enumerate(runs):
        lines.append(f"- **{chr(65 + i)}** `{r['id']}`: {r['label']}")
    lines.append("")

    task_names: List[str] = []
    for r in runs:
        for t in r["tasks"]:
            if t not in task_names:
                task_names.append(t)

    parsed = [{t: task_items(r["tasks"][t]) if "error" not in r["tasks"][t] else None
               for t in r["tasks"]} for r in runs]

    lines.append("## Ergebnis je Aufgabe (Prozent, gepoolt ueber Teilaufgaben; n Fragen)\n")
    head = "| Aufgabe | Metrik,Filter | " + " | ".join(chr(65 + i) for i in range(len(runs))) + " |"
    lines += [head, "|" + "---|" * (2 + len(runs))]
    for t in task_names:
        keys: List[str] = []
        for p in parsed:
            if p.get(t):
                keys += [k for k in p[t][0] if k not in keys]
        if not keys:
            cells = ["FEHLER" if t in r["tasks"] else "--" for r in runs]
            lines.append(f"| {t} | -- | " + " | ".join(cells) + " |")
            continue
        for k in sorted(keys):
            cells = []
            for r, p in zip(runs, parsed):
                if t not in r["tasks"]:
                    cells.append("--")
                elif p[t] is None:
                    cells.append("FEHLER")
                else:
                    vals, mixed = p[t]
                    v = vals.get(k)
                    if not v:
                        cells.append("--")
                    elif k in mixed:
                        cells.append("vermischt")
                    else:
                        cells.append(f"{pct(sum(v.values()) / len(v))} ({len(v)})")
            lines.append(f"| {t} | {k} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Laufzeit je Aufgabe (min)\n")
    lines += ["| Aufgabe | " + " | ".join(chr(65 + i) for i in range(len(runs))) + " |",
              "|" + "---|" * (1 + len(runs))]
    for t in task_names:
        cells = [f"{r['tasks'][t].get('runtime_s', 0) / 60:.1f}" if t in r["tasks"] else "--" for r in runs]
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("")

    for i in range(1, len(runs)):
        lines.append(f"## {chr(65 + i)} gegen A, gepaart je Frage\n")
        lines.append("Differenz in Prozentpunkten (positiv: besser als A), 95-%-Bootstrap-Intervall; "
                     "gekippt = nur A richtig / nur " + chr(65 + i) + " richtig; p nach McNemar (exakt).\n")
        lines += ["| Aufgabe | Metrik,Filter | n | A | " + chr(65 + i) + " | Differenz | 95 % | gekippt | p |",
                  "|---|---|---|---|---|---|---|---|---|"]
        rows_before = len(lines)
        for t in task_names:
            pa, pb = parsed[0].get(t), parsed[i].get(t)
            if not pa or not pb:
                continue
            for k in sorted(set(pa[0]) & set(pb[0])):
                if k in pa[1] or k in pb[1]:
                    lines.append(f"| {t} | {k} | -- | vermischt | vermischt | -- | -- | -- | -- |")
                    continue
                res = paired(pa[0][k], pb[0][k])
                if not res:
                    continue
                lo, hi = res["ci"]
                flip = f"{res['only_a']} / {res['only_b']}" if "p" in res else "--"
                p = ("<0.001" if res["p"] < 0.001 else f"{res['p']:.3f}") if "p" in res else "--"
                lines.append(f"| {t} | {k} | {res['n']} | {pct(res['a'])} | {pct(res['b'])} | "
                             f"{100 * res['diff']:+.1f} | {100 * lo:+.1f} .. {100 * hi:+.1f} | {flip} | {p} |")
        if len(lines) == rows_before:
            lines.append("| (keine gemeinsamen Fragen mit gleichem Metrik,Filter-Schluessel) |||||||||")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Standard-Benchmarks mehrerer Harness-JSONs vergleichen")
    ap.add_argument("runs", nargs="+", help="Ergebnis-JSONs mit evals-Block; der erste ist die Referenz A")
    ap.add_argument("--markdown", help="zusaetzlich als Markdown-Datei schreiben")
    args = ap.parse_args()
    runs = [load_run(p) for p in args.runs]
    text = render(runs)
    print(text)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
