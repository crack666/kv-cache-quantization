"""Stand einer Aufgabe im Agentik-Test: fertig, neu oder zu wiederholen.

    python status.py <modellordner> <instance_id> <schrittgrenze>

Exit-Code:
  0  fertig, ueberspringen
  3  noch nicht gelaufen (kein Eintrag in preds.json)
  4  wiederholen mit --redo-existing; der Grund steht auf stdout:
     - Abbruch durch die Infrastruktur (Verbindung, Timeout, Ollama weg). Das ist kein
       Fehlversuch des Modells. Ausnahme: Ollamas Fehler bei vollem Kontext gilt als
       KontextVoll und damit als fertig (siehe KONTEXT_VOLL).
     - LimitsExceeded unter der aktuellen Schrittgrenze, etwa aus der Probe mit 100
       Schritten, wenn der Hauptlauf 250 erlaubt.

    python status.py --stand <agentik-ordner>

gibt je Modell eine Zeile mit dem Stand aus: fertig, abgegeben, Grenze, Fehler.
"""
import json
import re
import sys
from pathlib import Path

INFRA = re.compile(r"connection|timeout|unavailable|internalserver|apierror|\b50[023]\b|ratelimit", re.I)
# Ollama 0.40.21 kuerzt einen vollen Kontext vorn. Faellt dabei die letzte Nutzernachricht
# weg, antwortet es mit HTTP 500 "no user query found in messages" (Qwen3.8 mit Denken,
# django-11734 am 06.12.2026: 137 Aufrufe, letzter Prompt 130 462 von 131 072 Token). Das
# ist kein Infrastrukturfehler, sondern ein voller Kontext: endgueltig wie die
# Schrittgrenze. Eine Wiederholung wuerde bei Temperatur 1 nur neu wuerfeln.
KONTEXT_VOLL = re.compile(r"no user query found", re.I)


def exit_art(info: dict) -> str:
    """Exit-Status einer Trajektorie; KontextVoll statt des HTTP-500 von Ollama."""
    if KONTEXT_VOLL.search(str(info.get("exception_str") or "")):
        return "KontextVoll"
    return str(info.get("exit_status"))


def traj_info(ordner: Path, iid: str) -> dict | None:
    p = ordner / iid / f"{iid}.traj.json"
    if not p.exists():
        return None
    t = json.loads(p.read_text(encoding="utf-8"))
    info = t.get("info", {})
    # Die Schrittgrenze zaehlt Modellaufrufe. Assistant-Nachrichten sind weniger, wenn ein
    # Aufruf einen Formatfehler ergab (django-11734 am 06.12.2026: 250 Aufrufe, 248
    # Nachrichten); dann galt die Aufgabe faelschlich als "unter der Grenze".
    schritte = (info.get("model_stats") or {}).get("api_calls")
    if not isinstance(schritte, int):
        schritte = sum(1 for m in t.get("messages", []) if m.get("role") == "assistant")
    return {"exit": exit_art(info), "schritte": schritte}


def status(ordner: Path, iid: str, grenze: int) -> tuple[int, str]:
    preds = ordner / "preds.json"
    if not preds.exists() or iid not in json.loads(preds.read_text(encoding="utf-8")):
        return 3, "neu"
    info = traj_info(ordner, iid)
    if info is None:
        return 4, "Eintrag ohne Trajektorie"
    if INFRA.search(info["exit"]):
        return 4, f"Infrastruktur: {info['exit']}"
    if info["exit"] == "LimitsExceeded" and info["schritte"] < grenze:
        return 4, f"Grenze {info['schritte']} < {grenze}"
    return 0, f"{info['exit']} nach {info['schritte']} Schritten"


def stand(basis: Path) -> None:
    for ordner in sorted(p for p in basis.iterdir() if p.is_dir()):
        preds = ordner / "preds.json"
        if not preds.exists():
            continue
        zaehler: dict[str, int] = {}
        for iid in json.loads(preds.read_text(encoding="utf-8")):
            info = traj_info(ordner, iid) or {"exit": "ohne Trajektorie"}
            zaehler[info["exit"]] = zaehler.get(info["exit"], 0) + 1
        print(f"{ordner.name}: {sum(zaehler.values())} fertig, "
              + ", ".join(f"{k} {v}" for k, v in sorted(zaehler.items())))


if __name__ == "__main__":
    if sys.argv[1] == "--stand":
        stand(Path(sys.argv[2]))
        sys.exit(0)
    code, grund = status(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
    print(grund)
    sys.exit(code)
