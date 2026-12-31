"""Auswerteskripte gegen einen Lauf mit übersprungenen Kontexten (OOM). Nur Standardbibliothek:

    python -m unittest discover tests
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def messung(ctx):
    return {"context_len": ctx, "prefill_ms": 100.0, "decode_tokens_per_sec": 50.0, "kv_cache_mb": 10.0,
            "vram_peak_mb": 9000.0 + ctx, "vram_overflow": False}


def ergebnis(messungen):
    return {"model": "org/modell", "attn_backend": "sdpa", "timestamp": "2026-07-18T03:00:00",
            "kv_quant": {"enabled": False}, "measurements": messungen,
            "benchmarks": {"perplexity": {"value": 5.0}}}


UEBERSPRUNGEN = {"context_len": 16384, "vram_overflow": True, "skipped": True, "skip_reason": "OOM"}


class Auswertung(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ordner = Path(tmp.name)
        self.schreibe("a_fp16", ergebnis([messung(4096), messung(8192), UEBERSPRUNGEN]))
        self.schreibe("kernel_probe_validation", {"rows": []})  # liegt in long_context_v2 daneben

    def schreibe(self, name, daten):
        (self.ordner / f"{name}.json").write_text(json.dumps(daten), encoding="utf-8")

    def lauf(self, skript, *argumente):
        # cp1252 wie unter Windows bei umgeleiteter Ausgabe
        umgebung = {**os.environ, "PYTHONIOENCODING": "cp1252"}
        p = subprocess.run([sys.executable, SCRIPTS / skript, *map(str, argumente)], capture_output=True, env=umgebung)
        self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
        return p.stdout.decode("utf-8")

    def test_merge_nimmt_den_laengsten_gemessenen_kontext(self):
        ziel = self.ordner / "neu_summary.json"
        for _ in range(3):  # ab dem dritten Lauf gibt es schon eine Sicherung
            aus = self.lauf("merge_summary.py", self.ordner, "--auto", "-o", ziel)
        zeile = json.loads(ziel.read_text(encoding="utf-8"))["combinations"][0]
        self.assertEqual((zeile["ctx"], zeile["contexts_skipped"], zeile["vram_overflow"]), (8192, 1, True))
        self.assertIn("contexts skipped: 1", aus)

    def test_merge_ohne_eine_einzige_messung(self):
        self.schreibe("a_fp16", ergebnis([UEBERSPRUNGEN]))
        self.assertIn("n/a", self.lauf("merge_summary.py", self.ordner, "--auto"))

    def test_aggregate_laesst_uebersprungene_kontexte_aus_und_sagt_es(self):
        aus = self.lauf("aggregate_long_context.py", "--results-dir", self.ordner, "--output-dir", self.ordner / "t")
        with open(self.ordner / "t" / "phase_b_long_context.csv", encoding="utf-8") as f:
            self.assertEqual([z["context_len"] for z in csv.DictReader(f)], ["4096", "8192"])
        self.assertIn("no measurement at [16384]", aus)


if __name__ == "__main__":
    unittest.main()
