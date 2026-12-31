"""profiler_suite.py ohne GPU und ohne Modell: Laden und Messen sind Attrappen. Braucht torch."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import torch
    import transformers  # noqa: F401
except ImportError:
    torch = None
sys.modules.setdefault("pynvml", types.ModuleType("pynvml"))  # nur zum Import nötig, gemessen wird hier nichts


class Tokenizer:
    def __call__(self, text, max_length=None, **_):
        return {"input_ids": torch.ones((1, max_length), dtype=torch.long)}


@unittest.skipIf(torch is None, "torch und transformers fehlen")
class Benchmarks(unittest.TestCase):
    def lauf(self, needle):
        import profiler_suite as ps
        info = {"kv_quant": {"enabled": False}, "text_config": None, "model_config": {}, "environment": {}}
        messen = {"measure_prefill_latency": {"past_key_values": None, "prefill_ms": 100.0, "tokens_per_sec": 80.0},
                  "measure_decode_throughput": {"decode_ms": 10.0, "tokens": 4, "tokens_per_sec": 400.0}}
        modul = types.ModuleType("benchmarks.needle_haystack")
        modul.run_needle_test = needle
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ps, "load_model", return_value=(object(), Tokenizer(), info)), \
                mock.patch.object(ps, "measure_kv_cache_size", return_value=(1.0, "fp16")), \
                mock.patch.multiple(ps, **{k: mock.Mock(side_effect=lambda *a, _v=v, **kw: dict(_v))
                                           for k, v in messen.items()}), \
                mock.patch.dict(sys.modules, {"benchmarks.needle_haystack": modul}), \
                mock.patch.object(sys, "argv", ["x", "--model", "org/m", "--device", "cpu", "--context-lengths", "8",
                                                "--benchmarks", "needle", "--output-dir", tmp]):
            ps.main()
            return [json.loads(p.read_text()) for p in Path(tmp).glob("*.json")]

    def test_messwerte_ueberleben_einen_abbruch_im_benchmark(self):
        def kein_speicher(*_, **__):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        dateien = self.lauf(kein_speicher)
        self.assertEqual(len(dateien), 1)
        self.assertEqual(dateien[0]["measurements"][0]["prefill_ms"], 100.0)
        self.assertEqual(dateien[0]["benchmarks"], {})

    def test_ganzer_lauf_schreibt_eine_datei_mit_benchmark(self):
        dateien = self.lauf(lambda *_, **__: {"summary": {"success_rate": 1.0}, "trials": []})
        self.assertEqual(len(dateien), 1)
        self.assertEqual(dateien[0]["benchmarks"]["needle_in_haystack"], {"success_rate": 1.0})
        self.assertIsNotNone(dateien[0]["combo_elapsed_s"])


if __name__ == "__main__":
    unittest.main()
