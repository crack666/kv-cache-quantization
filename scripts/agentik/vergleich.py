"""Gepaarter Vergleich der SWE-bench-Ergebnisse beider Modelle (ai-stack#206).

Liest bericht_agentik-<modell>.json aus den Modellordnern (geschrieben von swe_eval.sh) und
vergleicht nur Aufgaben, die beide Modelle abgeschlossen haben und die bewertet sind.
Signifikanz per exaktem McNemar-Test (zweiseitig, Binomial auf den diskordanten Paaren).

    python vergleich.py <agentik-ordner> [--kurz] [--run agentik]
"""
import json
import sys
from math import comb
from pathlib import Path

MODELLE = ("q4", "q38")
NAMEN = {"q4": "Qwen4", "q38": "Qwen3.8"}


def lade(basis: Path, m: str, run: str) -> dict | None:
    p = basis / m / f"bericht_{run}-{m}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def main() -> None:
    basis = Path(sys.argv[1])
    kurz = "--kurz" in sys.argv
    run = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else "agentik"
    berichte = {m: lade(basis, m, run) for m in MODELLE}
    if not all(berichte.values()):
        fehlt = [m for m, b in berichte.items() if not b]
        print(f"noch kein Bericht fuer {', '.join(fehlt)}")
        return
    # bewertet = abgeschlossen (completed) oder leerer Patch (zaehlt als nicht geloest)
    bewertet = {m: set(b.get("completed_ids", [])) | set(b.get("empty_patch_ids", [])) for m, b in berichte.items()}
    geloest = {m: set(b.get("resolved_ids", [])) for m, b in berichte.items()}
    gemeinsam = sorted(bewertet["q4"] & bewertet["q38"])
    n = len(gemeinsam)
    a4 = sum(i in geloest["q4"] for i in gemeinsam)
    a38 = sum(i in geloest["q38"] for i in gemeinsam)
    b = sum(i in geloest["q4"] and i not in geloest["q38"] for i in gemeinsam)
    c = sum(i in geloest["q38"] and i not in geloest["q4"] for i in gemeinsam)
    p = mcnemar(b, c)
    if kurz:
        print(f"{n} gepaart: Qwen4 {a4}, Qwen3.8 {a38} geloest; nur Qwen4 {b}, nur Qwen3.8 {c}, p = {p:.3f}")
        return
    print(f"Gepaarte Aufgaben: {n}")
    for m, a in (("q4", a4), ("q38", a38)):
        anteil = f"{100 * a / n:.1f} %" if n else "-"
        print(f"  {NAMEN[m]:8} geloest {a:3} ({anteil})")
    print(f"  nur Qwen4 geloest: {b}, nur Qwen3.8 geloest: {c}, McNemar exakt p = {p:.3f}")
    for m in MODELLE:
        r = berichte[m]
        print(f"  {NAMEN[m]:8} leere Patches {len(r.get('empty_patch_ids', []))}, "
              f"Fehler {len(r.get('error_ids', []))}")


if __name__ == "__main__":
    main()
