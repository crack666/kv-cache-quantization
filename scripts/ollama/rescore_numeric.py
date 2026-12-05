#!/usr/bin/env python3
"""Zahlenantworten neu bewerten, mit einer Regel fuer alle Modelle.

Der Filter ``flexible-extract`` von lm-eval nimmt bei mgsm die letzte Zahl der Antwort,
und sein Muster zaehlt auch ``$$`` als Zahl. Qwen4 setzt das Ergebnis in LaTeX
(``$$ ... = \\boxed{18 \\text{ Meilen}} $$``), also wurde ``$$`` mit dem Ziel verglichen;
Qwen3.8 und Qwen4 haengen ausserdem gern eine Kontrollzeile oder einen Satz mit einer
weiteren Zahl an (``... 255 USD ueber 3 Monate``). Gemessen 05.12.2026 an
mgsm_native_cot_de: Qwen4 q8_0 72,4 -> 86,8, Qwen3.8 83,6 -> 89,2; der Abstand von
-11,2 Punkten (p < 0,001) schrumpfte auf -2,4 (p = 0,26).

Regel (``exact_match,boxed-fett-letzte``), der Reihe nach:
  1. letztes ``\\boxed{...}``: erste Zahl darin
  2. letzter **fett** gesetzter Ausdruck mit einer Zahl: erste Zahl darin
  3. letzte Zahl im Text
Zahlen: ``1.380`` und ``1,380`` sind Tausender, ``0,8`` und ``0{,}8`` Dezimal.
Vergleich mit dem Ziel numerisch.

Liest die Samples von lm-eval (lokal, gitignored) und schreibt in den Eintrag der Aufgabe
im Ergebnis-JSON: die Kennzahl unter ``results``, die Einzelwerte unter ``per_item`` (so
paart sie ``compare_evals.py`` mit) und unter ``nachbewertung`` Regel, Datum, Werkzeug.
Die Werte von lm-eval bleiben unveraendert daneben stehen.

    python rescore_numeric.py ERGEBNIS.json [ERGEBNIS.json ...] [--task mgsm_native_cot_de]
"""

import argparse
import datetime
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_probe import _lang  # noqa: E402  (lange Windows-Pfade)

KEY = "exact_match,boxed-fett-letzte"
NUM = re.compile(r"-?\d[\d.,]*")


def to_num(s: str):
    s = s.strip().rstrip(".,")
    if not s:
        return None
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _boxed(text: str):
    out, i = [], 0
    while True:
        j = text.find("\\boxed{", i)
        if j < 0:
            return out
        k, depth = j + 7, 1
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        out.append(text[j + 7:k - 1])
        i = k


def extract(text: str):
    """(zahl, stufe) nach der Regel im Modulkopf."""
    t = text.replace("{,}", ",").replace("\\,", "")
    b = _boxed(t)
    if b:
        m = NUM.findall(b[-1])
        if m:
            return to_num(m[0]), "boxed"
    for span in reversed(re.findall(r"\*\*(.+?)\*\*", t, flags=re.S)):
        m = NUM.findall(span)
        if m:
            return to_num(m[0]), "fett"
    m = NUM.findall(t)
    return (to_num(m[-1]) if m else None), "letzte"


def rescore(result_json: str, task: str) -> str:
    with open(result_json, encoding="utf-8") as fh:
        doc = json.load(fh)
    entry = ((doc.get("evals") or {}).get("tasks") or {}).get(task)
    if not entry or "results_file" not in entry:
        return f"{os.path.basename(result_json)}: keine Aufgabe {task}"
    work = os.path.join(os.path.dirname(os.path.abspath(result_json)), "evals", doc["experiment_id"])
    res = os.path.join(work, entry["results_file"])
    stamp = os.path.basename(res)[len("results_"):-len(".json")]
    samples = glob.glob(os.path.join(glob.escape(os.path.dirname(res)), f"samples_*_{glob.escape(stamp)}.jsonl"))
    if not samples:
        return f"{os.path.basename(result_json)}: keine Samples zu {entry['results_file']}"
    per_item = entry.setdefault("per_item", {})
    results = entry.setdefault("results", {})
    stufen = {}
    gesamt = []
    for path in sorted(samples):
        sub = os.path.basename(path)[len("samples_"):-len(f"_{stamp}.jsonl")]
        werte = {}
        with open(_lang(path), encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d["doc_id"] in werte:
                    continue  # je Filter eine Zeile, die Antwort ist dieselbe
                r = d["resps"][0]
                text = r[0] if isinstance(r, list) else r
                val, stufe = extract(text)
                ok = val is not None and math.isclose(val, float(d["target"]), abs_tol=1e-6)
                werte[d["doc_id"]] = 1.0 if ok else 0.0
                stufen[stufe] = stufen.get(stufe, 0) + 1
        pairs = sorted(werte.items())
        per_item.setdefault(sub, {})[KEY] = [[k, v] for k, v in pairs]
        results.setdefault(sub, {})[KEY] = round(sum(werte.values()) / len(werte), 4)
        gesamt += werte.values()
    entry["nachbewertung"] = {
        "am": datetime.date.today().isoformat(),
        "metrik": KEY,
        "regel": "letztes \\boxed{} (erste Zahl darin), sonst letzter **fett**-Ausdruck mit Zahl "
                 "(erste Zahl darin), sonst letzte Zahl; 1.380/1,380 Tausender, 0,8 Dezimal",
        "grund": "flexible-extract zaehlt $$ als Zahl und nimmt angehaengte Kontrollzahlen",
        "werkzeug": "rescore_numeric.py",
        "stufen": stufen,
    }
    with open(result_json, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    return f"{os.path.basename(result_json)}: {task} {KEY} = {100 * sum(gesamt) / len(gesamt):.1f} (n={len(gesamt)}, {stufen})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("result_json", nargs="+")
    ap.add_argument("--task", default="mgsm_native_cot_de")
    args = ap.parse_args()
    for p in args.result_json:
        print(rescore(p, args.task), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
