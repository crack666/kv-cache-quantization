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
    with open(samples_file, encoding="utf-8") as fh:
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
            res_files = sorted(glob.glob(os.path.join(out_dir, "**", "results_*.json"), recursive=True),
                               key=os.path.getmtime)
            if proc.returncode != 0 or not res_files:
                with open(log_path, encoding="utf-8", errors="replace") as fh:
                    tail = fh.read()[-600:]
                result["tasks"][task] = {"error": f"Exit {proc.returncode}: {tail}", "runtime_s": secs}
                print(f"     -> FEHLER {task} (Exit {proc.returncode}), Log: {log_path}", flush=True)
                continue
            data = json.load(open(res_files[-1], encoding="utf-8"))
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
            for sf in glob.glob(os.path.join(os.path.dirname(res_files[-1]), "samples_*.jsonl")):
                sub = os.path.basename(sf)[len("samples_"):].rsplit("_", 1)[0]
                entry["per_item"][sub] = _per_item(sf)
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
