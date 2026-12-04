"""KV-Cache-Empfindlichkeit per llama-perplexity: PPL und KL-Divergenz gegen f16-KV.

Teil der Ollama-Harness (``bench_ollama.py --kld-types ...``). Gemessen wird das
GGUF, das die Bench-Instanz fuer das Modell gespeichert hat, mit derselben
llama.cpp-Version wie Ollama und denselben KV-Typen, die Ollama ueber
``OLLAMA_KV_CACHE_TYPE`` einstellt. Ein Lauf mit f16-KV legt die Referenz-Logits
ab, jeder weitere KV-Typ wird gegen sie verglichen.

Warum KLD und nicht nur PPL: Die Perplexitaet mittelt Fehler in beide Richtungen
weg, die KL-Divergenz misst, wie weit sich die ganze Ausgabeverteilung je Token
verschiebt; die Top-1-Uebereinstimmung sagt, wie oft sich das wahrscheinlichste
Token aendert. Unsloth misst Gewichtsquantisierung auf dieselbe Weise; hier ist
nur der KV-Cache die Variable, die Gewichte bleiben fest.

Abweichung von der Arbeit: Dort wurde der Cache unter HuggingFace mit HQQ/quanto
simuliert quantisiert und |Delta-PPL| gegen die Key-Kurtosis gestellt. Hier ist
es die blockweise llama.cpp-Quantisierung (32 Werte je Block, je Block eine
Skala), die deutlich robuster gegen einzelne Ausreisser ist.

Nur Standardbibliothek plus ``docker``.
"""

import json
import os
import re
import subprocess
import time
from typing import Dict, List, Optional

DEFAULT_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda13-b12973"

MODEL_MEDIA = "application/vnd.ollama.image.model"

# "Mean PPL(Q)                   :   6.2001 ±   0.04" und aehnliche Zeilen der
# Statistikbloecke; Prozentwerte ("Same top p: 97.1 ± 0.05 %") ebenso.
STAT_LINE = re.compile(r"^\s*([A-Za-z0-9][^:]*?)\s*:\s*(-?[\d.]+(?:e-?\d+)?)\s*(?:±\s*([\d.]+(?:e-?\d+)?))?\s*(%)?\s*$")
FINAL_PPL = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")


def _docker(args: List[str], timeout: float = 120.0) -> str:
    return subprocess.run(["docker"] + args, capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace", check=True).stdout


def models_mount(container: str) -> str:
    """Quelle des /root/.ollama-Mounts der Bench-Instanz (fuer den llama.cpp-Container)."""
    mounts = json.loads(_docker(["inspect", container, "--format", "{{json .Mounts}}"]))
    for m in mounts:
        if m.get("Destination") == "/root/.ollama":
            return m["Source"]
    raise RuntimeError(f"{container}: kein Mount auf /root/.ollama gefunden")


def model_blobs(container: str, model: str) -> List[str]:
    """Pfade der GGUF-Blobs eines Ollama-Modells im Container (ohne Projektor)."""
    name, _, tag = model.partition(":")
    tag = tag or "latest"
    if "/" not in name:
        name = f"library/{name}"
    # Ollama 0.40 legt neue Modelle unter manifests-v2/ollama.com ab, aeltere
    # stehen weiter unter manifests/registry.ollama.ai (gesehen 04.12.2026).
    paths = [f"/root/.ollama/models/manifests-v2/ollama.com/{name}/{tag}",
             f"/root/.ollama/models/manifests/registry.ollama.ai/{name}/{tag}"]
    raw = _docker(["exec", container, "sh", "-c",
                   " || ".join(f"cat '{p}' 2>/dev/null" for p in paths)])
    manifest = json.loads(raw)
    blobs = [l["digest"].replace(":", "-") for l in manifest["layers"] if l["mediaType"] == MODEL_MEDIA]
    if not blobs:
        raise RuntimeError(f"{model}: kein GGUF-Blob im Manifest")
    return [f"/root/.ollama/models/blobs/{b}" for b in blobs]


def _q(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def _shell_script(blobs: List[str], llama_args: List[str], binary: str, gguf_py: str,
                  python: str, link_dir: str) -> str:
    """Shell-Skript fuer den llama.cpp-Container bzw. die WSL-Shell.

    Ein geteiltes GGUF findet llama.cpp nur ueber das Namensmuster
    ``<praefix>-0000N-of-0000M.gguf``. Ollama legt die Teile als Blobs mit
    SHA-Namen ab; die Reihenfolge steht in den GGUF-Metadaten (split.no), nicht
    zwingend im Manifest. Das Skript liest sie mit gguf-py und legt passend
    benannte Links an.
    """
    args = " ".join(_q(a) for a in llama_args)
    if len(blobs) == 1:
        return f"exec {_q(binary)} -m {_q(blobs[0])} {args}"
    files = " ".join(_q(b) for b in blobs)
    return (
        f"set -e; rm -rf {_q(link_dir)}; mkdir -p {_q(link_dir)}; "
        f"PYTHONPATH={_q(gguf_py)} {_q(python)} -c '\n"
        "import os, sys\n"
        "from gguf import GGUFReader\n"
        "d, paths = sys.argv[1], sys.argv[2:]\n"
        "for p in paths:\n"
        "    r = GGUFReader(p)\n"
        "    no = int(r.fields[\"split.no\"].parts[-1][0])\n"
        "    os.symlink(p, os.path.join(d, \"model-%05d-of-%05d.gguf\" % (no + 1, len(paths))))\n"
        f"' {_q(link_dir)} {files}; "
        f"exec {_q(binary)} -m {_q(link_dir)}/model-00001-of-{len(blobs):05d}.gguf {args}"
    )


def _to_wsl(path: str) -> str:
    """Windows- oder \\\\wsl$-Pfad in einen Pfad innerhalb der WSL-Distribution."""
    p = path.replace("\\", "/")
    # Ein fuehrender Schraegstrich reicht: aus Git Bash kommt "\\wsl$" als "\wsl$" an.
    m = re.match(r"^/{1,2}(?:wsl\$|wsl\.localhost)/[^/]+(/.*)$", p)
    if m:
        return m.group(1)
    if len(p) > 1 and p[1] == ":":
        return f"/mnt/{p[0].lower()}{p[2:]}"
    return p


def parse_stats(text: str) -> Dict[str, dict]:
    """Alle 'Bezeichnung : Wert [± Fehler] [%]'-Zeilen der Statistikbloecke."""
    out: Dict[str, dict] = {}
    in_stats = False
    for line in text.splitlines():
        if line.startswith("======"):
            in_stats = True
            continue
        if not in_stats:
            continue
        m = STAT_LINE.match(line)
        if m:
            label = re.sub(r"\s+", " ", m.group(1)).strip()
            entry = {"value": float(m.group(2))}
            if m.group(3):
                entry["err"] = float(m.group(3))
            if m.group(4):
                entry["unit"] = "%"
            out[label] = entry
    return out


def _pick(stats: Dict[str, dict], label: str) -> Optional[float]:
    e = stats.get(label)
    return e["value"] if e else None


def run_kld(
    container: str,
    model: str,
    kv_types: List[str],
    ctx: int,
    chunks: int,
    work_dir: str,
    text_file: str = "wiki.test.raw",
    image: str = DEFAULT_IMAGE,
    extra_args: Optional[List[str]] = None,
    keep_base: bool = False,
    log_dir: Optional[str] = None,
    seed: int = 42,
    wsl_binary: str = "",
    wsl_distro: str = "Ubuntu",
    wsl_python: str = "python3",
) -> dict:
    """f16-Referenz und je KV-Typ ein KLD-Lauf. Ergebnisblock fuer das Harness-JSON.

    Zwei Laufwege mit demselben Ergebnis: im llama.cpp-Container (``image``) oder,
    mit ``wsl_binary``, ein in WSL gebautes llama-perplexity desselben Stands. Der
    zweite Weg entstand am 04.12.2026, als ghcr.io mit 0,6 MB/s lieferte; er liest
    die Blobs direkt aus dem Modellordner der Bench-Instanz.
    """
    extra_args = extra_args or []
    mount = models_mount(container)
    blobs = model_blobs(container, model)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_").lower()
    if wsl_binary:
        models_root = _to_wsl(mount)
        blobs_run = [b.replace("/root/.ollama", models_root, 1) for b in blobs]
        eval_dir = _to_wsl(work_dir)
        src = os.path.dirname(os.path.dirname(os.path.dirname(wsl_binary)))  # <src>/build/bin/
        binary, gguf_py, python = wsl_binary, f"{src}/gguf-py", wsl_python
    else:
        blobs_run, eval_dir = blobs, "/eval"
        binary, gguf_py, python = "/app/llama-perplexity", "/app/gguf-py", "python3"
    base = f"{eval_dir}/kld-{slug}-c{ctx}-n{chunks}.base"
    link_dir = f"/tmp/kvkld-{slug}"

    def run(kv: str, more: List[str]) -> str:
        # "q8_0" setzt K und V; "q8_0/f16" setzt K und V getrennt (K/V). Ollama kennt nur
        # beide zusammen, fuer die Frage der Arbeit (sind die Keys der empfindliche Teil?)
        # braucht es die Trennung.
        # Zusaetze, kombinierbar ("f16:nofa:ub256"), gelten nur fuer diesen Lauf, nie fuer
        # die Referenz. Damit laesst sich trennen, ob eine Abweichung vom KV-Typ kommt oder
        # vom Rechenweg:
        #   ":nofa"  Flash Attention aus (nur mit f16-V moeglich): anderer Attention-Kernel.
        #   ":ubN"   Micro-Batch N statt 512: andere Kachelung aller Matmuls, die Attention
        #            und der KV-Cache bleiben gleich. Zeigt ein Modell auch hier KLD, ist es
        #            ein Rechenweg-Effekt (z. B. MoE-Routing), kein KV-Effekt.
        spec, *mods = kv.split(":")
        k_type, _, v_type = spec.partition("/")
        v_type = v_type or k_type
        fa = "off" if "nofa" in mods else "on"
        mod_args: List[str] = []
        for mod in mods:
            if re.fullmatch(r"ub\d+", mod):
                mod_args += ["-ub", mod[2:]]
            elif mod != "nofa":
                raise ValueError(f"Unbekannter Zusatz ':{mod}' in KV-Typ '{kv}'")
        llama_args = ["-f", f"{eval_dir}/{text_file}", "-c", str(ctx), "--chunks", str(chunks),
                      "-ngl", "999", "-fa", fa, "-ctk", k_type, "-ctv", v_type, "--seed", str(seed)]
        llama_args += extra_args + mod_args + more
        script = _shell_script(blobs_run, llama_args, binary, gguf_py, python, link_dir)
        stdin = None
        if wsl_binary:
            # Skript ueber stdin: Zeilenumbrueche und Anfuehrungszeichen ueberstehen die
            # Windows-Kommandozeile von wsl.exe nicht zuverlaessig.
            cmd, stdin = ["wsl.exe", "-d", wsl_distro, "--", "bash", "-s"], script
        else:
            cmd = ["docker", "run", "--rm", "--gpus", "all", "--name", f"kvkld-{slug}"[:60],
                   "-v", f"{mount}:/root/.ollama:ro", "-v", f"{work_dir}:/eval",
                   "--entrypoint", "/bin/sh", image, "-c", script]
        t0 = time.time()
        # Bytes statt Text: im Textmodus schreibt Windows \r\n in die Pipe, daran scheitert bash.
        proc = subprocess.run(cmd, input=stdin.encode("utf-8") if stdin else None, capture_output=True)
        text = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            name = (f"kld_{slug}_c{ctx}_{kv.replace('/', '-').replace(':', '-')}"
                    + ("_ref" if "--kl-divergence" not in more else ""))
            with open(os.path.join(log_dir, f"{name}.log"), "w", encoding="utf-8") as fh:
                fh.write(text)
        if proc.returncode != 0:
            raise RuntimeError(f"llama-perplexity ({kv}) Exit {proc.returncode}: {text[-600:]}")
        print(f"     KLD {kv}: {time.time() - t0:.0f} s", flush=True)
        return text

    result = {
        "engine": "llama.cpp llama-perplexity",
        "runner": f"wsl:{wsl_binary}" if wsl_binary else f"docker:{image}",
        "reference_kv": "f16",
        "context": ctx,
        "chunks": chunks,
        "text": text_file,
        "extra_args": extra_args,
        "gguf_blobs": [os.path.basename(b) for b in blobs],
        "types": {},
    }
    ref = run("f16", ["--kl-divergence-base", base])
    m = FINAL_PPL.search(ref)
    result["reference_ppl"] = float(m.group(1)) if m else None
    result["reference_ppl_err"] = float(m.group(2)) if m else None
    print(f"     f16-Referenz: PPL {result['reference_ppl']}", flush=True)

    # "f16" in kv_types ist die Kontrolle: derselbe Typ wie die Referenz, ein zweiter Lauf.
    # Was dabei an KLD herauskommt, ist Rauschen des Laufwegs (Reihenfolge der
    # Reduktionen, MoE-Routing, Indexer-Auswahl), nicht Quantisierung. Am 04.12.2026
    # zeigte Qwen4 schon bei q8_0 eine 25-mal hoehere KLD als Qwen3.8; ohne diesen
    # Boden waere nicht zu sagen, wie viel davon der KV-Typ ist.
    for kv in kv_types:
        try:
            stats = parse_stats(run(kv, ["--kl-divergence-base", base, "--kl-divergence"]))
        except Exception as exc:  # ein Typ, der nicht laeuft, ist selbst ein Befund
            result["types"][kv] = {"error": str(exc)[:400]}
            continue
        result["types"][kv] = {
            "ppl": _pick(stats, "Mean PPL(Q)"),
            "ppl_base": _pick(stats, "Mean PPL(base)"),
            "ppl_ratio": _pick(stats, "Mean PPL(Q)/PPL(base)"),
            "delta_ppl": _pick(stats, "Mean PPL(Q)-PPL(base)"),
            "kld_mean": _pick(stats, "Mean KLD"),
            "kld_median": _pick(stats, "Median KLD"),
            "kld_p99": _pick(stats, "99.0% KLD"),
            "kld_max": _pick(stats, "Maximum KLD"),
            "same_top_p_pct": _pick(stats, "Same top p"),
            "stats": stats,
        }
        t = result["types"][kv]
        print(f"     {kv}: PPL {t['ppl']} (f16 {t['ppl_base']}) | KLD {t['kld_mean']} "
              f"| gleiche Top-1 {t['same_top_p_pct']} %", flush=True)

    if not keep_base:
        # Die Referenz-Logits sind gross (n_vocab * 2 Byte je Token, bei Qwen ~0,5 MB).
        try:
            if wsl_binary:
                rm = ["wsl.exe", "-d", wsl_distro, "--", "rm", "-f", base]
            else:
                rm = ["docker", "run", "--rm", "-v", f"{work_dir}:/eval", "--entrypoint",
                      "/bin/rm", image, "-f", base]
            subprocess.run(rm, capture_output=True, timeout=120)
        except Exception:
            pass
    return result
