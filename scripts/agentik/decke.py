"""Aufgaben, bei denen der Kontext der Test-Tags voll war, fuer den Nachtrag mit 262k.

    python decke.py <agentik-ordner> [--modelle q4 q38] [--anteil 0.95]

Gibt die instance_ids in der Reihenfolge von agentik/instanzen.txt aus, bei denen
mindestens eines der Modelle mit KontextVoll abbrach oder einen Prompt ab 95 % von
131 072 Token hatte (auswertung.py, Zeile "Kontext zu 95 % voll"). KontextVoll umfasst auch
den RepeatedFormatError, wenn die Antworten am Kontextende abgeschnitten wurden
(auswertung.trajektorie); django-15503 hatte dabei nur 121 087 Token Prompt. swe_lauf.sh haupt
kontext rechnet genau diese Aufgaben mit beiden Modellen noch einmal mit 262 144 Token,
dem Kontext des Pools agent.
"""
import argparse
from pathlib import Path

from auswertung import KONTEXT, trajektorie

INST = Path(__file__).resolve().parents[2] / "results" / "qwen4_probe" / "agentik" / "instanzen.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ordner", type=Path)
    ap.add_argument("--modelle", nargs="+", default=["q4", "q38"])
    ap.add_argument("--anteil", type=float, default=0.95)
    a = ap.parse_args()
    for iid in INST.read_text(encoding="utf-8").split():
        for m in a.modelle:
            t = trajektorie(a.ordner / m, iid)
            if t and (t["exit"] == "KontextVoll" or t["prompt_max"] >= a.anteil * KONTEXT):
                print(iid)
                break


if __name__ == "__main__":
    main()
