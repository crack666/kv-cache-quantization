#!/usr/bin/env python3
"""Prueft, ob der protokollierte KV-Typ dem tatsaechlich gefahrenen entspricht.

Hintergrund: ``--kv-cache-type`` ist in ``bench_ollama.py`` nur eine
Beschriftung. Wirksam gesetzt wird der Typ ueber ``OLLAMA_KV_CACHE_TYPE`` im
Container. Laufen zwei Messlaeufe gleichzeitig gegen dieselbe Instanz, kann der
eine den Container unter dem anderen umkonfigurieren -- die Beschriftung stimmt
dann nicht mehr. Genau das ist am 2026-08-27 passiert, als ein per TaskStop
vermeintlich beendeter Lauf als Waisenprozess weiterlief.

Die von llama.cpp gemeldete KV-Puffergroesse ist dagegen Bodenwahrheit. Aus der
Architektur folgt sie eindeutig, hier fuer Qwen3.8-27B:

    16 KV-tragende Layer x 4 KV-Heads x 256 dim x (K+V) = 32768 Werte/Token

    f16   2.0000 Byte/Wert -> 64 KiB/Token
    q8_0  1.0625 Byte/Wert -> 34 KiB/Token   (32 Werte je 34-Byte-Block)
    q4_0  0.5625 Byte/Wert -> 18 KiB/Token   (32 Werte je 18-Byte-Block)

Andere Modelle rechnet ``values_per_token`` aus ``model_config`` im JSON aus
(Qwen4: 10 Layer x 2 KV-Heads x 256). Bis 23.12.2026 galt die Tabelle oben fuer
jedes Modell, und alle Zellen von Qwen4 galten als unpruefbar.

    python validate_runs.py            # nur pruefen
    python validate_runs.py --quarantine   # Fehlzuordnungen beiseiteschieben
"""

import argparse
import glob
import json
import os
import shutil
import sys

BYTES_PER_VALUE = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
DEFAULT_VALUES_PER_TOKEN = 16 * 4 * (256 + 256)  # Qwen3.8-27B, falls model_config fehlt
TOLERANCE = 0.02  # 2 % -- die Werte sind exakt, etwas Luft fuer Rundung


def values_per_token(model_config: dict) -> int:
    """KV-Werte je Token aus der Architektur des gemessenen Modells."""
    mc = model_config or {}
    dims = (mc.get("kv_bearing_layers") or mc.get("num_layers"), mc.get("num_kv_heads"),
            mc.get("head_dim_k"), mc.get("head_dim_v") or mc.get("head_dim_k"))
    if not all(isinstance(v, int) for v in dims):
        return DEFAULT_VALUES_PER_TOKEN
    layers, heads, dim_k, dim_v = dims
    return layers * heads * (dim_k + dim_v)


def expected_kv_mib(kv_type: str, context_len: int, values: int):
    per_value = BYTES_PER_VALUE.get(kv_type)
    if per_value is None:
        return None
    return per_value * values * context_len / 2**20


def actual_kv_type(kv_mib: float, context_len: int, values: int):
    """Rueckschluss vom gemessenen Puffer auf den tatsaechlichen Typ."""
    for name in BYTES_PER_VALUE:
        exp = expected_kv_mib(name, context_len, values)
        if exp and abs(kv_mib - exp) / exp <= TOLERANCE:
            return name
    return None


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="KV-Typ-Beschriftung gegen Messung pruefen")
    p.add_argument("--raw-dir", default=os.path.join(here, "..", "..",
                                                     "results", "ollama_probe", "raw"))
    p.add_argument("--quarantine", action="store_true",
                   help="Dateien mit Fehlzuordnung nach raw_mislabeled/ verschieben")
    args = p.parse_args()

    quarantine_dir = os.path.join(os.path.dirname(args.raw_dir), "raw_mislabeled")
    bad_files, ok_cells, bad_cells, unknown = [], 0, 0, 0

    for path in sorted(glob.glob(os.path.join(args.raw_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception as exc:
            print(f"  nicht lesbar: {os.path.basename(path)} -- {exc}")
            continue

        declared = (d.get("kv_quant") or {}).get("kv_cache_type")
        values = values_per_token(d.get("model_config"))
        file_bad = False
        for m in d.get("measurements", []):
            if "error" in m:
                continue
            ctx = m.get("context_len")
            kv_mib = (m.get("buffers") or {}).get("kv_mib")
            if not (ctx and kv_mib):
                unknown += 1
                continue
            real = actual_kv_type(kv_mib, ctx, values)
            if real is None:
                print(f"  ? {os.path.basename(path)} ctx={ctx}: "
                      f"KV {kv_mib} MiB passt zu keinem Typ")
                unknown += 1
            elif real != declared:
                print(f"  FEHLZUORDNUNG {os.path.basename(path)} ctx={ctx}: "
                      f"beschriftet '{declared}', gemessen '{real}' "
                      f"({kv_mib} MiB, erwartet {expected_kv_mib(declared, ctx, values) or 0:.0f})")
                bad_cells += 1
                file_bad = True
            else:
                ok_cells += 1
        if file_bad:
            bad_files.append(path)

    print(f"\n{ok_cells} Zellen stimmig, {bad_cells} fehlzugeordnet, {unknown} unpruefbar")

    if bad_files and args.quarantine:
        os.makedirs(quarantine_dir, exist_ok=True)
        for path in bad_files:
            shutil.move(path, os.path.join(quarantine_dir, os.path.basename(path)))
        print(f"{len(bad_files)} Dateien nach {quarantine_dir} verschoben")
    elif bad_files:
        print(f"{len(bad_files)} Dateien betroffen -- mit --quarantine verschieben")

    return 1 if bad_cells else 0


if __name__ == "__main__":
    sys.exit(main())
