"""Standardisierte Benchmarks (lm-evaluation-harness) gegen die Bench-Instanz.

Teil der Ollama-Harness (``bench_ollama.py --evals ifeval gpqa_diamond_cot_zeroshot ...``).
Die Aufgaben laufen ueber den OpenAI-kompatiblen Endpunkt der Bench-Instanz, also
mit demselben Modell, derselben KV-Konfiguration und demselben Chat-Template wie
die Durchsatzmessung. Bewertet wird mit den Metriken von lm-eval, unveraendert.

Kontextfenster: Der OpenAI-Endpunkt von Ollama nimmt kein ``num_ctx`` an. Die
Sonde legt deshalb fuer den Lauf eine abgeleitete Modellvariante mit
``PARAMETER num_ctx`` an (nur ein Manifest, keine Kopie der Gewichte) und loescht
sie danach wieder.

Denken: ``--eval-think off`` schickt ``reasoning_effort=none`` (Ollama schaltet
das Denken dann ab, gemessen 04.12.2026 an qwen3.8:27b: 4 statt 59 Tokens);
``on`` laesst den Modell-Default; jeder andere Wert geht als reasoning_effort
durch (Qwen4: low/high/xhigh). Die Denk-Tokens zaehlen gegen max_gen_toks.

Je Aufgabe landen im Ergebnis-JSON die Kennzahlen von lm-eval und, fuer spaetere
gepaarte Vergleiche zwischen Modellen oder Quants, die Einzelwerte je doc_id.

lm-eval laeuft in einer eigenen Umgebung (nicht Standardbibliothek). Aufruf ueber
``--lm-eval-cmd`` oder die Umgebungsvariable LM_EVAL_CMD, z. B.
``wsl.exe -d Ubuntu -- /home/<user>/.venvs/kvq/bin/lm_eval``. Beginnt der Befehl
mit ``wsl``, werden Windows-Pfade fuer den Aufruf nach /mnt/<lw>/ umgeschrieben.

Eigene Aufgaben der Suite liegen in ``lm_eval_tasks/`` neben dieser Datei und
werden per ``--include_path`` mitgegeben (z. B. ``global_mmlu_de_gen``).
"""

import glob
import json
import os
import shlex
import subprocess
import time
import urllib.request
from typing import Callable, Dict, List, Optional

SUITE_TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lm_eval_tasks")


def _wsl_path(path: str) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    if len(p) > 1 and p[1] == ":":
        return f"/mnt/{p[0].lower()}{p[2:]}"
    return p


def _lang(path: str) -> str:
    """Pfad, den Windows auch ueber 260 Zeichen oeffnet (Praefix \\\\?\\, absolut).

    Die Samples von bbh liegen tief: <output-dir>/evals/<experiment_id>/<aufgabe>/<modell>/
    samples_<teilaufgabe>_<zeit>.jsonl. Relativ aus scripts/ollama kam das am 04.12.2026
    auf gut 270 Zeichen, das Einlesen brach ab und nahm alle Aufgaben des Laufs mit.
    """
    if os.name != "nt":
        return path
    p = os.path.abspath(path)
    return p if p.startswith("\\\\?\\") else "\\\\?\\" + p


def _api_delete(host: str, model: str) -> None:
    req = urllib.request.Request(f"{host}/api/delete", data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"}, method="DELETE")
    try:
        urllib.request.urlopen(req, timeout=60).read()
    except Exception:
        pass


def _per_item(samples_file: str) -> Dict[str, list]:
    """Einzelwerte je doc_id aus der lm-eval-Samples-Datei: {"metrik,filter": [[doc_id, wert], ...]}.

    Der Schluessel folgt der Schreibweise von lm-eval in den Ergebnissen
    ("exact_match,strict_match"). Aufgaben mit mehreren Filtern schreiben je Filter eine
    Zeile pro doc_id; ohne den Filter im Schluessel liefen die Werte zusammen (bis
    04.12.2026 so, global_mmlu_de_gen hatte 10 Eintraege fuer 5 Fragen).
    """
    out: Dict[str, list] = {}
    with open(_lang(samples_file), encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            flt = s.get("filter") or "none"
            for k in s.get("metrics", []):
                v = s.get(k)
                if isinstance(v, bool):
                    v = int(v)
                if isinstance(v, (int, float)):
                    out.setdefault(f"{k},{flt}", []).append([s.get("doc_id"), v])
    return out


def _collect(out_dir: str, work_dir: str, task_limit: Optional[int], secs: float) -> Optional[dict]:
    """Ergebnis einer Aufgabe aus den Dateien von lm-eval; None ohne Ergebnisdatei.

    Samples nur mit dem Zeitstempel der juengsten Ergebnisdatei: Ein wiederholter Lauf
    im selben Ordner wuerde sonst alte und neue Einzelwerte mischen.
    """
    res_files = sorted(glob.glob(os.path.join(out_dir, "**", "results_*.json"), recursive=True),
                       key=os.path.getmtime)
    if not res_files:
        return None
    with open(_lang(res_files[-1]), encoding="utf-8") as fh:
        data = json.load(fh)
    stamp = os.path.basename(res_files[-1])[len("results_"):-len(".json")]
    entry = {
        "limit": task_limit,
        "runtime_s": secs,
        "lm_eval_version": data.get("lm_eval_version") or data.get("git_hash"),
        "results": {t: {k: v for k, v in r.items() if isinstance(v, (int, float))}
                    for t, r in data.get("results", {}).items()},
        "n_samples": data.get("n-samples", {}),
        "versions": data.get("versions", {}),
        "results_file": os.path.relpath(res_files[-1], work_dir),
        "per_item": {},
    }
    for sf in glob.glob(os.path.join(os.path.dirname(res_files[-1]), f"samples_*_{stamp}.jsonl")):
        sub = os.path.basename(sf)[len("samples_"):-len(f"_{stamp}.jsonl")]
        entry["per_item"][sub] = _per_item(sf)
    return entry


def recollect(work_dir: str) -> dict:
    """Ergebnisblock aus einem vorhandenen Arbeitsordner neu einlesen, ohne lm-eval.

    Fuer Laeufe, deren Einlesen scheiterte (04.12.2026: Pfad ueber 260 Zeichen). Die
    Einstellungen stammen aus der config, die lm-eval je Aufgabe mitschreibt. Als
    Laufzeit gilt total_evaluation_time_seconds von lm-eval: ohne den Start von lm-eval,
    also wenige Sekunden kuerzer als die Wanduhr, die run_evals misst.
    """
    found = []
    for task in os.listdir(work_dir):
        out_dir = os.path.join(work_dir, task)
        res = sorted(glob.glob(os.path.join(out_dir, "**", "results_*.json"), recursive=True),
                     key=os.path.getmtime)
        if res:
            found.append((os.path.getmtime(res[-1]), task, out_dir, res[-1]))
    if not found:
        raise SystemExit(f"{work_dir}: keine Ergebnisdateien von lm-eval")
    found.sort()  # Reihenfolge des Laufs
    result: dict = {"harness": "lm-evaluation-harness", "tasks": {}}
    for _, task, out_dir, res_file in found:
        with open(_lang(res_file), encoding="utf-8") as fh:
            data = json.load(fh)
        cfg = data.get("config", {})
        limit = int(cfg["limit"]) if cfg.get("limit") else None
        secs = round(float(data.get("total_evaluation_time_seconds") or 0), 1)
        result["tasks"][task] = _collect(out_dir, work_dir, limit, secs)
        if "eval_model" in result:
            continue
        margs = cfg.get("model_args") or {}
        if isinstance(margs, str):
            margs = dict(kv.split("=", 1) for kv in margs.split(",") if "=" in kv)
        gen = cfg.get("gen_kwargs") or {}
        effort = gen.get("reasoning_effort")
        eval_model = margs.get("model", "")
        result.update({
            "endpoint": margs.get("base_url"),
            "eval_model": eval_model,
            "num_ctx": int(eval_model.rsplit("-evalctx", 1)[1]) if "-evalctx" in eval_model else None,
            "think": "off" if effort == "none" else (effort or "on"),
            "max_gen_toks": gen.get("max_gen_toks"),
            "limit": None,
            "seed": cfg.get("random_seed"),
        })
    suite = [t for t in result["tasks"] if os.path.isdir(os.path.join(SUITE_TASKS, t))]
    result["include_path"] = os.path.basename(SUITE_TASKS) if suite else None
    order = ["harness", "endpoint", "eval_model", "num_ctx", "think", "max_gen_toks", "limit",
             "seed", "include_path", "tasks"]
    return {k: result.get(k) for k in order}


def run_evals(
    host: str,
    model: str,
    tasks: List[str],
    api_post: Callable,
    num_ctx: int,
    think: str,
    max_tokens: int,
    limit: Optional[int],
    work_dir: str,
    lm_eval_cmd: str,
    seed: int = 42,
    concurrency: int = 1,
    include_path: Optional[str] = SUITE_TASKS,
) -> dict:
    """Je Aufgabe ein lm-eval-Lauf. Ergebnisblock fuer das Harness-JSON."""
    name, _, tag = model.partition(":")
    eval_model = f"{name}:{tag or 'latest'}-evalctx{num_ctx}"
    api_post(host, "/api/create", {"model": eval_model, "from": model,
                                   "parameters": {"num_ctx": num_ctx}, "stream": False}, timeout=600.0)

    cmd = shlex.split(lm_eval_cmd, posix=os.name != "nt") if lm_eval_cmd else ["lm_eval"]
    via_wsl = os.path.basename(cmd[0]).lower().startswith("wsl")
    gen = [f"max_gen_toks={max_tokens}", "temperature=0"]
    if think == "off":
        gen.append("reasoning_effort=none")
    elif think not in ("on", "default"):
        gen.append(f"reasoning_effort={think}")

    result = {
        "harness": "lm-evaluation-harness",
        "endpoint": f"{host}/v1/chat/completions",
        "eval_model": eval_model,
        "num_ctx": num_ctx,
        "think": think,
        "max_gen_toks": max_tokens,
        "limit": limit,
        "seed": seed,
        "include_path": None,
        "tasks": {},
    }
    include_args: List[str] = []
    if include_path and os.path.isdir(include_path):
        include_args = ["--include_path", _wsl_path(include_path) if via_wsl else include_path]
        result["include_path"] = os.path.relpath(include_path, os.path.dirname(SUITE_TASKS))
    try:
        for spec in tasks:
            # "aufgabe:N" setzt die Grenze nur fuer diese Aufgabe (bei Gruppen je Teilaufgabe).
            task, _, own_limit = spec.partition(":")
            task_limit = int(own_limit) if own_limit else limit
            out_dir = os.path.join(work_dir, task)
            os.makedirs(out_dir, exist_ok=True)
            args = cmd + [
                "--model", "local-chat-completions",
                "--model_args",
                f"base_url={host}/v1/chat/completions,model={eval_model},num_concurrent={concurrency},"
                "max_retries=3,tokenized_requests=False,timeout=7200",
                "--tasks", task,
                "--apply_chat_template",
                "--gen_kwargs", ",".join(gen),
                "--seed", str(seed),
                "--log_samples",
                "--output_path", _wsl_path(out_dir) if via_wsl else out_dir,
            ] + include_args
            if task_limit:
                args += ["--limit", str(task_limit)]
            print(f"     lm-eval {task} ...", flush=True)
            t0 = time.time()
            log_path = os.path.join(out_dir, "lm_eval.log")
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
            secs = round(time.time() - t0, 1)
            entry = None
            if proc.returncode == 0:
                try:
                    entry = _collect(out_dir, work_dir, task_limit, secs)
                except Exception as exc:  # trifft nur diese Aufgabe, nicht den ganzen Lauf
                    result["tasks"][task] = {"error": f"Einlesen: {type(exc).__name__}: {exc}"[:600],
                                             "runtime_s": secs}
                    print(f"     -> FEHLER {task} beim Einlesen: {exc}", flush=True)
                    continue
            if entry is None:
                with open(log_path, encoding="utf-8", errors="replace") as fh:
                    tail = fh.read()[-600:]
                result["tasks"][task] = {"error": f"Exit {proc.returncode}: {tail}", "runtime_s": secs}
                print(f"     -> FEHLER {task} (Exit {proc.returncode}), Log: {log_path}", flush=True)
                continue
            result["tasks"][task] = entry
            main = entry["results"].get(task, {})
            shown = {k: round(v, 4) for k, v in main.items() if "stderr" not in k}
            print(f"     -> {task}: {shown} ({secs:.0f} s)", flush=True)
    finally:
        try:  # entladen, sonst haelt die Variante den VRAM bis keep_alive
            api_post(host, "/api/generate", {"model": eval_model, "keep_alive": 0}, timeout=120.0)
        except Exception:
            pass
        _api_delete(host, eval_model)
    return result


def main() -> int:
    """Block 'evals' eines Harness-JSONs aus seinem Arbeitsordner neu einlesen (ohne GPU).

        python eval_probe.py ERGEBNIS.json --grund "Einlesen brach ab: Pfad ueber 260 Zeichen"

    Der alte Block bleibt unter evals.nachgelesen.vorher stehen.
    """
    import argparse
    import sys
    from datetime import datetime

    ap = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    ap.add_argument("result_json")
    ap.add_argument("--work-dir", help="Standard: <ordner des JSON>/evals/<experiment_id>")
    ap.add_argument("--grund", required=True, help="warum nachgelesen wird; landet im JSON")
    args = ap.parse_args()
    with open(args.result_json, encoding="utf-8") as fh:
        doc = json.load(fh)
    work = args.work_dir or os.path.join(os.path.dirname(os.path.abspath(args.result_json)),
                                         "evals", doc["experiment_id"])
    evals = recollect(work)
    evals["nachgelesen"] = {"am": datetime.now().isoformat(timespec="seconds"), "grund": args.grund,
                            "werkzeug": "eval_probe.py (recollect)", "vorher": doc.get("evals")}
    doc["evals"] = evals
    with open(args.result_json, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    for task, entry in evals["tasks"].items():
        main_res = entry["results"].get(task, {})
        shown = {k: round(v, 4) for k, v in main_res.items() if "stderr" not in k}
        n = sum(len(v) for m in entry["per_item"].values() for v in m.values())
        print(f"{task}: {shown} | {len(entry['per_item'])} Teilaufgaben, {n} Einzelwerte", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
