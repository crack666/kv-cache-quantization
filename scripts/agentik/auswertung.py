"""Auswertung des Agentik-Tests ueber die Bewertung hinaus: Zeit, Schritte, Abbruchart, Schwierigkeit.

    python auswertung.py <agentik-ordner> [--run agentik] [--export]
    python auswertung.py ../../results/qwen4_probe/agentik_denken --run denken --export
    python auswertung.py ../../results/qwen4_probe/agentik_denken --run denken --modelle q4x q4
    python auswertung.py ../../results/qwen4_probe/agentik_denken --run denken --modelle q4k q38k --kontext 262144

Liest je Modell bericht_<run>-<m>.json (geloest oder nicht) und die Trajektorien
<m>/<id>/<id>.traj.json (gitignored, liegen nur lokal). Fehlt eine Trajektorie, gelten die
Werte aus der eingecheckten <m>/aufgaben.json, auch beim --export. Die Schwierigkeit kommt aus dem
Datensatz SWE-bench/SWE-bench_Verified (Feld difficulty); ohne das Paket datasets fehlt
nur diese Tabelle.

--export schreibt je Modell <m>/aufgaben.json mit Exit-Status, Schritten, Dauer,
Modellzeit, Ausgabe-Token und groesstem Prompt je Aufgabe. Die Datei steht im Repo, die
Trajektorien nicht.

Groesster Prompt: Ist der Kontext der Test-Tags (131 072) voll, kuerzt Ollama den Verlauf
vorn. Im Lauf ohne Denken lagen bei Qwen4 die letzten 11 Aufrufe von django-11734 zwischen
128 000 und 131 015 Token, also an der Decke. Mit Denken
waechst der Verlauf schneller, weil fruehere Denkbloecke darin bleiben.

Voller Kontext zeigt sich auf zwei Arten, beide zaehlen als KontextVoll: Ollama antwortet
mit HTTP 500 (status.exit_art), oder der Prompt passt noch, aber das Denken nicht mehr in den
Rest. Dann endet jede Antwort mit finish_reason=length bei genau num_ctx Token ohne Befehl,
und mini-swe-agent bricht mit RepeatedFormatError ab (Qwen3.8 mit Denken: django-15503,
seaborn-3069, sphinx-9229). gesamt_max ist die groesste Summe aus Prompt und Antwort.
"""
import argparse
import json
import statistics as st
from pathlib import Path

from status import exit_art  # KontextVoll statt Ollamas HTTP 500 bei vollem Kontext

# Labels = Unterordner (swe_lauf.sh): q4x Qwen4 mit xhigh, q4k/q38k mit 262k.
NAMEN = {"q4": "Qwen4", "q38": "Qwen3.8", "q4x": "Qwen4 xhigh", "q4k": "Qwen4 262k",
         "q38k": "Qwen3.8 262k"}
KONTEXT = 131072  # num_ctx der Test-Tags (swe_lauf.sh), ohne die 262k-Labels


def trajektorie(ordner: Path, iid: str, kontext: int = KONTEXT) -> dict | None:
    p = ordner / iid / f"{iid}.traj.json"
    if not p.exists():
        return None
    t = json.loads(p.read_text(encoding="utf-8"))
    info = t.get("info", {})
    ts = [m["extra"]["timestamp"] for m in t.get("messages", [])
          if isinstance((m.get("extra") or {}).get("timestamp"), (int, float))]
    # Modellzeit: von der letzten Nicht-Assistant-Nachricht bis zur Antwort.
    modell, prev, tok, prompt_max, gesamt_max = 0.0, None, 0, 0, 0
    for m in t.get("messages", []):
        usage = (((m.get("extra") or {}).get("response") or {}).get("usage") or {})
        prompt_max = max(prompt_max, usage.get("prompt_tokens") or 0)
        gesamt_max = max(gesamt_max, (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
        z = (m.get("extra") or {}).get("timestamp")
        if not isinstance(z, (int, float)):
            continue
        if m.get("role") == "assistant" and prev and prev[0] != "assistant":
            modell += z - prev[1]
            tok += (((m["extra"].get("response") or {}).get("usage") or {}).get("completion_tokens") or 0)
        prev = (m.get("role"), z)
    exit_ = exit_art(info)
    # Formatfehler, weil die Antwort am Kontextende abgeschnitten wurde: auch ein voller Kontext.
    if exit_ == "RepeatedFormatError" and gesamt_max >= 0.99 * kontext:
        exit_ = "KontextVoll"
    return {
        "exit": exit_,
        "schritte": (info.get("model_stats") or {}).get("api_calls") or 0,
        "dauer": (max(ts) - min(ts)) if len(ts) > 1 else 0.0,
        "modellzeit": modell,
        "token": tok,
        "prompt_max": prompt_max,
        "gesamt_max": gesamt_max,
    }


def schwierigkeit(ids: set[str]) -> dict[str, str]:
    try:
        from datasets import load_dataset
    except ImportError:
        return {}
    ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    return {r["instance_id"]: r["difficulty"] for r in ds if r["instance_id"] in ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ordner", type=Path)
    ap.add_argument("--run", default="agentik")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--modelle", nargs=2, default=["q4", "q38"], metavar=("A", "B"))
    ap.add_argument("--kontext", type=int, default=KONTEXT, help="262144 fuer q4k/q38k")
    a = ap.parse_args()
    modelle = {m: NAMEN[m] for m in a.modelle}
    A, B = a.modelle

    geloest, daten = {}, {}
    for m in modelle:
        b = json.loads((a.ordner / m / f"bericht_{a.run}-{m}.json").read_text(encoding="utf-8"))
        geloest[m] = set(b["resolved_ids"])
        ids = set(b["completed_ids"]) | set(b.get("empty_patch_ids", []))
        # Ohne Trajektorien (frischer Klon) aus dem Export; sonst schriebe --export eine leere Datei.
        export = a.ordner / m / "aufgaben.json"
        bestand = json.loads(export.read_text(encoding="utf-8")) if export.exists() else {}
        daten[m] = {i: trajektorie(a.ordner / m, i, a.kontext) or bestand.get(i) for i in ids}
        if a.export:
            aus = {i: {**x, "geloest": i in geloest[m],
                       "dauer": round(x["dauer"], 1), "modellzeit": round(x["modellzeit"], 1)}
                   for i, x in sorted(daten[m].items()) if x}
            export.write_text(
                json.dumps(aus, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    gepaart = sorted(set(daten[A]) & set(daten[B]))
    print(f"Gepaarte Aufgaben: {len(gepaart)}\n")

    print("| | " + " | ".join(modelle.values()) + " |")
    print("|---|" + "---:|" * len(modelle))
    zeilen = {k: [] for k in ("geloest", "abgegeben, falsch", "an der Grenze", "Kontext voll, Abbruch",
                              "Dauer gesamt",
                              "Dauer je Aufgabe, Median", "Dauer je geloester Aufgabe",
                              "Schritte je geloester Aufgabe, Median", "Modellzeit-Anteil",
                              "Ausgabe-Token je Modellsekunde", "Ausgabe-Token je Schritt",
                              "Kontext zu 95 % voll")}
    for m in modelle:
        t = {i: daten[m][i] for i in gepaart if daten[m][i]}
        g = [i for i in gepaart if i in geloest[m]]
        dauer = sum(x["dauer"] for x in t.values())
        modell = sum(x["modellzeit"] for x in t.values())
        zeilen["geloest"].append(f"{len(g)} von {len(gepaart)}")
        zeilen["abgegeben, falsch"].append(str(sum(1 for i, x in t.items()
                                                   if x["exit"] == "Submitted" and i not in geloest[m])))
        zeilen["an der Grenze"].append(str(sum(1 for x in t.values() if x["exit"] == "LimitsExceeded")))
        zeilen["Kontext voll, Abbruch"].append(str(sum(1 for x in t.values() if x["exit"] == "KontextVoll")))
        zeilen["Dauer gesamt"].append(f"{dauer / 60:.0f} min")
        zeilen["Dauer je Aufgabe, Median"].append(f"{st.median(x['dauer'] for x in t.values()) / 60:.1f} min")
        zeilen["Dauer je geloester Aufgabe"].append(f"{dauer / 60 / max(len(g), 1):.1f} min")
        zeilen["Schritte je geloester Aufgabe, Median"].append(
            f"{st.median(t[i]['schritte'] for i in g if i in t):.0f}" if g else "-")
        zeilen["Modellzeit-Anteil"].append(f"{100 * modell / max(dauer, 1):.0f} %")
        zeilen["Ausgabe-Token je Modellsekunde"].append(
            f"{sum(x['token'] for x in t.values()) / max(modell, 1):.0f}")
        zeilen["Ausgabe-Token je Schritt"].append(
            f"{sum(x['token'] for x in t.values()) / max(sum(x['schritte'] for x in t.values()), 1):.0f}")
        zeilen["Kontext zu 95 % voll"].append(
            str(sum(1 for x in t.values() if x["prompt_max"] >= 0.95 * a.kontext)))
    for k, v in zeilen.items():
        print(f"| {k} | " + " | ".join(v) + " |")

    print("\nNur von einem Modell geloest:")
    for m, anderes in ((A, B), (B, A)):
        nur = sorted(i for i in gepaart if i in geloest[m] and i not in geloest[anderes])
        print(f"  nur {modelle[m]} ({len(nur)}): "
              + ", ".join(f"{i} ({daten[anderes][i]['exit'] if daten[anderes][i] else '?'} bei {modelle[anderes]})"
                          for i in nur))

    sw = schwierigkeit(set(gepaart))
    if sw:
        print("\n| Schwierigkeit | Aufgaben | " + " | ".join(modelle.values()) + " |")
        print("|---|---:|" + "---:|" * len(modelle))
        for stufe in ("<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours"):
            ids = [i for i in gepaart if sw.get(i) == stufe]
            if ids:
                print(f"| {stufe} | {len(ids)} | "
                      + " | ".join(str(sum(1 for i in ids if i in geloest[m])) for m in modelle) + " |")


if __name__ == "__main__":
    main()
