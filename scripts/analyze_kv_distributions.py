#!/usr/bin/env python3
"""Analyze KV-cache tensor distributions across layers.

Captures Key and Value tensors via forward hooks during a single WikiText-2
forward pass, then computes per-layer statistics that predict quantization
tolerance: kurtosis, outlier ratios, dynamic range, variance ratios.

Usage:
    python analyze_kv_distributions.py \
        --model mistralai/Mistral-7B-v0.1 \
        --max-tokens 4096 \
        --seed 42 \
        --output-dir ../results/raw/kv_distributions/
"""

import argparse
import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


# ═══════════════════════════════════════════════════════════════════════════
# KV Tensor Capture via Hooks
# ═══════════════════════════════════════════════════════════════════════════

class KVCaptureHook:
    """Register forward hooks on attention layers to capture K and V tensors."""

    def __init__(self, model):
        self.kv_data = {}  # {layer_idx: {"key": Tensor, "value": Tensor}}
        self._hooks = []
        self._register(model)

    def _register(self, model):
        """Find attention layers and register hooks."""
        for name, module in model.named_modules():
            # Match text-backbone attention module names across architectures
            # Mistral/Llama: model.layers.X.self_attn
            # Qwen2: model.layers.X.self_attn
            # Gemma4: model.language_model.model.layers.X.self_attn
            # Skip vision/audio towers for multimodal models
            if name.endswith(".self_attn") and "vision" not in name and "audio" not in name:
                # Extract layer index from second-to-last dot-separated component
                parts = name.split(".")
                layer_idx = int(parts[-2])
                hook = module.register_forward_hook(
                    self._make_hook(layer_idx)
                )
                self._hooks.append(hook)

        if not self._hooks:
            raise RuntimeError(
                "No attention layers found. Supported architectures: "
                "Mistral, Llama, Qwen2, Yi, Gemma4"
            )
        print(f"  Registered {len(self._hooks)} attention hooks")

    def _make_hook(self, layer_idx: int):
        """Create a hook that captures the K/V projections after the attention module."""
        def hook_fn(module, input, output):
            # output is typically (attn_output, attn_weights, past_key_value)
            # or (attn_output, past_key_value) depending on config
            # The past_key_value contains (key, value) for this layer
            # We access them from the module's internal computation

            # Strategy: Use k_proj and v_proj weights to re-derive K/V from hidden_states
            # But simpler: many attention modules store the projected tensors
            # Most reliable: capture from past_key_values in the output

            if isinstance(output, tuple):
                # Find the cache object in output
                for item in output:
                    if hasattr(item, "layers"):
                        try:
                            if len(item.layers) > layer_idx:
                                layer = item.layers[layer_idx]
                                self.kv_data[layer_idx] = {
                                    "key": layer.keys.detach().cpu().float(),
                                    "value": layer.values.detach().cpu().float(),
                                }
                        except (IndexError, AttributeError):
                            pass
        return hook_fn

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def capture_kv_from_cache(model, input_ids, device):
    """Alternative capture: run forward pass with DynamicCache and extract K/V directly."""
    from transformers import DynamicCache

    # Hybrid-Modelle brauchen den Cache aus der Konfiguration (je Layer-Typ eine eigene
    # Cache-Schicht), sonst fehlen die Rekurrenzzustaende der DeltaNet-Layer. Fuer die
    # Modelle der Arbeit bleibt es beim leeren DynamicCache(): mit Konfiguration haette
    # Gemma-4 in den Sliding-Window-Layern nur noch das Fenster behalten.
    text_cfg = model.config.get_text_config()
    hybrid = "linear_attention" in (getattr(text_cfg, "layer_types", None) or [])
    cache = DynamicCache(config=model.config) if hybrid else DynamicCache()
    with torch.no_grad():
        model(input_ids, past_key_values=cache, use_cache=True)

    kv_data = {}
    for layer_idx, layer in enumerate(cache.layers):
        keys = getattr(layer, "keys", None)
        # Hybrid-Modelle (Qwen3.5/3.8, Qwen4): Gated-DeltaNet-Layer fuehren keinen
        # KV-Cache, sondern Faltungs- und Rekurrenzzustaende. Sie fallen hier heraus;
        # der Layer-Index bleibt der absolute, damit die Position im Netz erhalten ist.
        if not torch.is_tensor(keys) or keys.dim() != 4 or keys.numel() == 0:
            continue
        entry = {
            "key": keys.detach().cpu().float(),
            "value": layer.values.detach().cpu().float(),
        }
        # Qwen4-Sparse-Attention: der Indexer legt gepoolte Keys (je 4 Tokens) ab,
        # Form [batch, gruppen, head_dim]. Eigene Kennzahl, nicht Teil des KV-Mittels.
        idx_keys = getattr(layer, "compressed_states", {}).get("indexer")
        if torch.is_tensor(idx_keys) and idx_keys.dim() == 3:
            entry["indexer_key"] = idx_keys.detach().cpu().float().unsqueeze(1)
        kv_data[layer_idx] = entry

    del cache
    return kv_data


# ═══════════════════════════════════════════════════════════════════════════
# Statistical Analysis
# ═══════════════════════════════════════════════════════════════════════════

def compute_tensor_stats(tensor: torch.Tensor, histogram_bins: int = 0) -> dict:
    """Compute distribution statistics for a KV tensor.

    Args:
        tensor: Shape [batch, heads, seq_len, head_dim]
        histogram_bins: If > 0, compute a z-scored histogram over [-6, 6]
                        and store bin edges + counts in the output dict.

    Returns:
        dict with kurtosis, outlier ratios, dynamic range, variance ratios,
        and optionally a 'histogram' sub-dict.
    """
    t = tensor.flatten().float()

    mean = t.mean().item()
    std = t.std().item()
    abs_t = t.abs()

    # Kurtosis (excess kurtosis: normal = 0)
    if std > 0:
        kurtosis = ((t - mean) / std).pow(4).mean().item() - 3.0
    else:
        kurtosis = 0.0

    # Outlier ratios
    n = t.numel()
    outlier_3sigma = (abs_t > 3 * std).sum().item() / n if std > 0 else 0.0
    outlier_6sigma = (abs_t > 6 * std).sum().item() / n if std > 0 else 0.0

    # Dynamic range: max(|x|) / mean(|x|)
    abs_mean = abs_t.mean().item()
    dynamic_range = abs_t.max().item() / abs_mean if abs_mean > 0 else 0.0

    # Per-channel vs per-token variance
    # tensor shape: [batch, heads, seq_len, head_dim]
    if tensor.dim() == 4:
        # Per-channel: variance across seq_len dimension (axis=2)
        per_channel_var = tensor.var(dim=2).mean().item()
        # Per-token: variance across head_dim dimension (axis=3)
        per_token_var = tensor.var(dim=3).mean().item()
        variance_ratio = per_channel_var / per_token_var if per_token_var > 0 else 0.0
    else:
        per_channel_var = 0.0
        per_token_var = 0.0
        variance_ratio = 0.0

    result = {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(t.min().item(), 6),
        "max": round(t.max().item(), 6),
        "kurtosis": round(kurtosis, 4),
        "outlier_ratio_3sigma": round(outlier_3sigma, 6),
        "outlier_ratio_6sigma": round(outlier_6sigma, 6),
        "dynamic_range": round(dynamic_range, 4),
        "per_channel_var": round(per_channel_var, 6),
        "per_token_var": round(per_token_var, 6),
        "variance_ratio": round(variance_ratio, 4),
        "numel": n,
    }

    if histogram_bins > 0 and std > 0:
        # Z-score the values and bin over [-6, 6] for cross-model comparability
        z = ((t - mean) / std).numpy()
        counts, edges = np.histogram(z, bins=histogram_bins, range=(-6.0, 6.0))
        # Normalize to probability density
        bin_width = edges[1] - edges[0]
        density = (counts / (counts.sum() * bin_width)).tolist()
        # Store bin centers (not edges) for direct plotting
        centers = ((edges[:-1] + edges[1:]) / 2).tolist()
        result["histogram"] = {
            "bin_centers": [round(c, 4) for c in centers],
            "density": [round(d, 6) for d in density],
        }

    return result


PER_HEAD_FIELDS = ("kurtosis", "min", "max", "outlier_ratio_3sigma",
                   "outlier_ratio_6sigma", "dynamic_range", "variance_ratio")


def per_head_stats(tensor: torch.Tensor) -> list:
    """Dieselben Kennzahlen je KV-Head. Quantisierungsgruppen (64 Werte) liegen
    stets innerhalb eines Heads; die Layer-Kennzahl mittelt ueber sie hinweg."""
    out = []
    for h in range(tensor.shape[1]):
        s = compute_tensor_stats(tensor[:, h:h + 1])
        out.append({"head": h, **{k: s[k] for k in PER_HEAD_FIELDS}})
    return out


TAIL_T = [round(0.25 * i, 2) for i in range(0, 101)]   # 0 bis 25 Standardabweichungen


def tail_survival(tensor: torch.Tensor) -> dict:
    """Anteil der Werte mit |z| > t fuer t in TAIL_T, z je Layer standardisiert.

    Das Histogramm endet bei |z| = 6; die Kurtosis wird bei leptokurtischen
    Modellen aber ueberwiegend von Werten jenseits davon bestimmt (bis ~18
    Standardabweichungen). Die Ueberschreitungsanteile zeigen die Raender
    ohne Abschneiden.
    """
    t = tensor.flatten().float()
    z = ((t - t.mean()) / t.std()).abs()
    z_sorted, _ = torch.sort(z)
    grid = torch.tensor(TAIL_T, dtype=z_sorted.dtype)
    n_le = torch.searchsorted(z_sorted, grid, right=True)
    survival = (z_sorted.numel() - n_le).double() / z_sorted.numel()
    return {"t": TAIL_T, "survival": [float(f"{s:.6g}") for s in survival.tolist()]}


def analyze_layer(layer_idx: int, kv: dict, histogram_bins: int = 0,
                  per_head: bool = False, tail: bool = False) -> dict:
    """Analyze K and V tensors for a single layer."""
    k_stats = compute_tensor_stats(kv["key"], histogram_bins=histogram_bins)
    v_stats = compute_tensor_stats(kv["value"], histogram_bins=histogram_bins)
    if per_head:
        k_stats["per_head"] = per_head_stats(kv["key"])
        v_stats["per_head"] = per_head_stats(kv["value"])
    if tail:
        k_stats["tail"] = tail_survival(kv["key"])
        v_stats["tail"] = tail_survival(kv["value"])

    out = {
        "layer": layer_idx,
        "key": k_stats,
        "value": v_stats,
        "key_shape": list(kv["key"].shape),
        "value_shape": list(kv["value"].shape),
    }
    if "indexer_key" in kv:
        out["indexer_key"] = compute_tensor_stats(kv["indexer_key"])
        out["indexer_key_shape"] = list(kv["indexer_key"].shape)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def build_parser():
    p = argparse.ArgumentParser(description="Analyze KV-cache tensor distributions")
    p.add_argument("--model", required=True, help="HuggingFace model ID")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max tokens from WikiText-2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", default="../results/raw/kv_distributions/")
    p.add_argument(
        "--histogram-bins", type=int, default=200,
        help="Number of histogram bins for z-scored distribution (0 = skip). Default: 200"
    )
    p.add_argument(
        "--split", default="test", choices=("test", "validation", "train"),
        help="WikiText-2-Split. Der Seed aendert die Stichprobe nicht (es werden die "
             "ersten --max-tokens Tokens genommen); eine zweite Stichprobe braucht "
             "einen anderen Split. Default: test"
    )
    p.add_argument("--tail", action="store_true",
                   help="Ueberschreitungsanteile P(|z| > t) fuer t = 0..25 je Layer ablegen")
    p.add_argument("--per-head", action="store_true",
                   help="Kennzahlen zusaetzlich je KV-Head ablegen")
    p.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"),
                   help="Rechen-Datentyp. Default float16 wie in der Arbeit; Modelle, die nur "
                        "als BF16/FP8 veroeffentlicht sind, mit bfloat16 (wird im JSON vermerkt)")
    p.add_argument("--max-memory-gpu", type=int, default=0,
                   help="GiB fuer die GPU bei --device auto; der Rest geht in den RAM. "
                        "Fuer Modelle, die nicht in den VRAM passen (Qwen4-35B-A3B-FP8)")
    p.add_argument("--attn-impl", default="sdpa",
                   help="attn_implementation fuer from_pretrained. Default sdpa wie in der Arbeit")
    p.add_argument("--offload-modules", default="",
                   help="Regex: passende Module in den RAM, alles andere fest auf GPU 0 (statt "
                        "--device auto). Fuer MoE-Modelle '\\.mlp\\.experts$'. Noetig fuer "
                        "Qwen4: dessen Gated DeltaNet liest conv1d.weight direkt, an accelerate "
                        "vorbei; schichtweises Auslagern endet dort mit Meta-Tensoren")
    return p


def offload_device_map(model_cls, config, pattern: str) -> dict:
    """device_map: Module, deren Name auf ``pattern`` passt, in den RAM, der Rest auf GPU 0.

    Die Namen kommen aus einem leeren Modell (keine Gewichte geladen). Ausgelagerte Module
    werden von accelerate je Forward als Ganzes auf die GPU kopiert; das funktioniert nur
    fuer Module, die ueber ihren eigenen Forward aufgerufen werden (MoE-Experten ja,
    DeltaNet-conv1d nein).
    """
    from accelerate import init_empty_weights
    rx = re.compile(pattern)
    with init_empty_weights():
        empty = model_cls.from_config(config)
    cpu = [n for n, _ in empty.named_modules() if n and rx.search(n)]
    if not cpu:
        raise SystemExit(f"--offload-modules '{pattern}' passt auf kein Modul")
    dmap = {n: "cpu" for n in cpu}
    for name, _ in list(empty.named_parameters()) + list(empty.named_buffers()):
        if any(name.startswith(c + ".") for c in cpu):
            continue
        dmap.setdefault(name.rsplit(".", 1)[0] if "." in name else name, 0)
    print(f"  Offload: {len(cpu)} Module in den RAM ({pattern}), {len(dmap) - len(cpu)} auf GPU 0")
    return dmap


def main():
    parser = build_parser()
    args = parser.parse_args()
    t0 = time.time()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 80)
    print(f"KV Distribution Analysis")
    print(f"  Model:      {args.model}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Seed:       {args.seed}")
    print("=" * 80)

    # Load model
    print("\nLoading model...")
    auto_config = AutoConfig.from_pretrained(args.model)
    is_multimodal = hasattr(auto_config, "text_config")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_kwargs = dict(
        dtype=getattr(torch, args.dtype),
        device_map=args.device,
        attn_implementation=args.attn_impl,
    )
    if args.device == "auto" and args.max_memory_gpu:
        model_kwargs["max_memory"] = {0: f"{args.max_memory_gpu}GiB", "cpu": "60GiB"}
    input_device = "cuda" if args.device in ("auto",) or args.offload_modules else args.device
    if is_multimodal:
        from transformers import AutoModelForImageTextToText
        model_cls = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM
    if args.offload_modules:
        model_kwargs["device_map"] = offload_device_map(model_cls, auto_config, args.offload_modules)
    model = model_cls.from_pretrained(args.model, **model_kwargs)
    if is_multimodal:
        print(f"  Multimodal model ({auto_config.model_type}) — loaded via AutoModelForImageTextToText")
    model.eval()
    print(f"  Loaded: {args.model} ({sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params)")

    # Load WikiText-2 input
    print("\nPreparing input from WikiText-2...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=args.split)
    text = "\n\n".join([t for t in ds["text"] if t.strip()])
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens)
    input_ids = tokens["input_ids"].to(input_device)
    actual_len = input_ids.shape[-1]
    print(f"  Input tokens: {actual_len}")

    # Capture KV tensors via DynamicCache (most reliable method)
    print("\nRunning forward pass to capture KV tensors...")
    kv_data = capture_kv_from_cache(model, input_ids, input_device)
    text_cfg = getattr(auto_config, "text_config", auto_config)
    layer_types = list(getattr(text_cfg, "layer_types", None) or [])
    print(f"  Captured {len(kv_data)} layers"
          + (f" (von {len(layer_types)}; nur Layer mit KV-Cache)" if layer_types else ""))

    # Analyze each layer
    print("\nAnalyzing distributions...")
    if args.histogram_bins > 0:
        print(f"  Histogram bins: {args.histogram_bins} (z-scored, range [-6, 6])")
    layer_stats = []
    for layer_idx in sorted(kv_data.keys()):
        stats = analyze_layer(layer_idx, kv_data[layer_idx], histogram_bins=args.histogram_bins,
                              per_head=args.per_head, tail=args.tail)
        layer_stats.append(stats)

        # Print compact summary
        k = stats["key"]
        v = stats["value"]
        flag_k = " ⚠" if k["kurtosis"] > 3 else ""
        flag_v = " ⚠" if v["kurtosis"] > 3 else ""
        print(f"  Layer {layer_idx:>2}: K kurtosis={k['kurtosis']:>8.2f}{flag_k}  "
              f"V kurtosis={v['kurtosis']:>8.2f}{flag_v}  "
              f"K outlier_6σ={k['outlier_ratio_6sigma']:.4%}  "
              f"V outlier_6σ={v['outlier_ratio_6sigma']:.4%}")

    # Free GPU memory
    del kv_data, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Aggregate model-level summary
    k_kurtosis_all = [s["key"]["kurtosis"] for s in layer_stats]
    v_kurtosis_all = [s["value"]["kurtosis"] for s in layer_stats]
    k_outlier6_all = [s["key"]["outlier_ratio_6sigma"] for s in layer_stats]
    v_outlier6_all = [s["value"]["outlier_ratio_6sigma"] for s in layer_stats]

    summary = {
        "key_kurtosis_mean": round(np.mean(k_kurtosis_all), 4),
        "key_kurtosis_max": round(np.max(k_kurtosis_all), 4),
        "value_kurtosis_mean": round(np.mean(v_kurtosis_all), 4),
        "value_kurtosis_max": round(np.max(v_kurtosis_all), 4),
        "key_outlier_6sigma_mean": round(np.mean(k_outlier6_all), 6),
        "value_outlier_6sigma_mean": round(np.mean(v_outlier6_all), 6),
        "layers_with_heavy_tails": sum(1 for k in k_kurtosis_all if k > 3) + sum(1 for v in v_kurtosis_all if v > 3),
        "total_layers": len(layer_stats),
    }
    idx_kurtosis_all = [s["indexer_key"]["kurtosis"] for s in layer_stats if "indexer_key" in s]
    if idx_kurtosis_all:
        summary["indexer_key_kurtosis_mean"] = round(np.mean(idx_kurtosis_all), 4)
        summary["indexer_key_kurtosis_max"] = round(np.max(idx_kurtosis_all), 4)

    elapsed = time.time() - t0

    # Print summary
    print(f"\n{'='*80}")
    print(f"MODEL SUMMARY — {args.model}")
    print(f"{'='*80}")
    print(f"  Key kurtosis:   mean={summary['key_kurtosis_mean']:.2f}  max={summary['key_kurtosis_max']:.2f}")
    print(f"  Value kurtosis: mean={summary['value_kurtosis_mean']:.2f}  max={summary['value_kurtosis_max']:.2f}")
    print(f"  Key outlier 6σ:   {summary['key_outlier_6sigma_mean']:.4%}")
    print(f"  Value outlier 6σ: {summary['value_outlier_6sigma_mean']:.4%}")
    print(f"  Heavy-tail layers (kurtosis>3): {summary['layers_with_heavy_tails']}/{summary['total_layers']*2}")
    print(f"  Runtime: {elapsed:.1f}s")
    print(f"{'='*80}")

    # Save results
    result = {
        "model": args.model,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "max_tokens": actual_len,
            "seed": args.seed,
            "dataset": "wikitext-2-raw-v1",
            "split": args.split,
            "per_head": args.per_head,
            "tail": args.tail,
            "histogram_bins": args.histogram_bins,
            "dtype": args.dtype,
            "device": args.device,
            "offload_modules": args.offload_modules or None,
            "attn_implementation": args.attn_impl,
            "num_hidden_layers": len(layer_types) or len(layer_stats),
            "kv_layers": [s["layer"] for s in layer_stats],
        },
        "summary": summary,
        "layers": layer_stats,
        "runtime_s": round(elapsed, 1),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_short = args.model.split("/")[-1].lower().replace("-", "_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"kv_dist_{model_short}_{ts}.json"

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
