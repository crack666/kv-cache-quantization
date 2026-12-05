"""Feste Stichprobe aus SWE-bench Verified fuer den Agentik-Vergleich (ai-stack#206).

Zieht mit Seed 42 eine Stichprobe aus den 500 Aufgaben und schreibt die IDs, eine je
Zeile, in die Ausgabedatei. Beide Modelle bekommen dieselben Aufgaben, damit der
Vergleich gepaart ist (McNemar). Gibt die Verteilung nach Repo und Schwierigkeit aus.

    python instanzen.py --n 50 --out ../../results/qwen4_probe/agentik/instanzen.txt
"""
import argparse
import collections
import random

from datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    rows = sorted(ds, key=lambda r: r["instance_id"])
    pick = random.Random(a.seed).sample(rows, a.n)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in pick:
            f.write(r["instance_id"] + "\n")
    print(f"{a.n} von {len(rows)} Aufgaben, Seed {a.seed} -> {a.out}")
    for name, key in (("Repo", "repo"), ("Schwierigkeit", "difficulty")):
        c = collections.Counter(r.get(key, "?") for r in pick)
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))


if __name__ == "__main__":
    main()
