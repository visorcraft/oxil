#!/usr/bin/env python3
"""Emit deterministic OMLX Inkling 2 reference tensors, cache summary, logits, and greedy IDs.

Run with the local OMLX environment, e.g.:

  env-omlx/bin/python scripts/inkling2_reference.py \
    --model-dir /path/to/ink-4bit \
    --tokens 199998,200000,... \
    --steps 16 \
    --output /tmp/inkling2-reference.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokens", required=True, help="comma-separated prompt token IDs")
    parser.add_argument("--steps", type=int, default=0, help="extra greedy continuation steps")
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--no-logits", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=0, help="prefill chunk size (0 = whole prompt)")
    args = parser.parse_args()

    site = Path(
        "/Users/e/.t3/projects/kernel-playground/runs/inkling/env-omlx/lib/python3.12/site-packages"
    )
    if site.is_dir() and str(site) not in sys.path:
        sys.path.insert(0, str(site))

    import mlx.core as mx
    from omlx.patches.inkling2.vlm import load
    from omlx.utils.model_loading import _patch_mlx_lm_load_config

    _patch_mlx_lm_load_config()
    model, _processor = load(args.model_dir)
    text = model.model
    unpadded = int(model.args.text.unpadded_vocab_size)
    tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
    if not tokens:
        raise SystemExit("empty token list")

    trace_records: list[dict] = []
    recording = {"on": not args.no_trace}
    if recording["on"]:
        class Proxy:
            def __init__(self, layer, idx):
                self._layer = layer
                self._idx = idx

            def __call__(self, h, blocks, cache=None, bank=None, tau=None):
                out = self._layer(h, blocks, cache=cache, bank=bank, tau=tau)
                if recording["on"]:
                    last = mx.contiguous(out[0, -1]).astype(mx.float32)
                    mx.eval(last)
                    norm = float(mx.sqrt(mx.sum(last * last)).item())
                    trace_records.append(
                        {
                            "idx": self._idx,
                            "shape": list(out.shape),
                            "dtype": str(out.dtype),
                            "last_first8": [float(x) for x in last[:8].tolist()],
                            "last_norm": norm,
                        }
                    )
                return out

            def __getattr__(self, name):
                return getattr(self._layer, name)

        text.layers = [Proxy(layer, i) for i, layer in enumerate(text.layers)]

    cache = model.make_cache()
    t0 = time.time()
    if args.chunk_size > 0:
        logits = None
        for start in range(0, len(tokens), args.chunk_size):
            chunk = tokens[start : start + args.chunk_size]
            logits = model.forward(mx.array([chunk]), cache)
            mx.eval(logits)
            if start + args.chunk_size < len(tokens):
                recording["on"] = False
    else:
        logits = model.forward(mx.array([tokens]), cache)
        mx.eval(logits)
    prefill_secs = time.time() - t0
    recording["on"] = False

    last_logits = logits[0, -1, :unpadded]
    mx.eval(last_logits)
    cache_summary = []
    if not args.no_trace:
        visits = text.visit_caches(cache)
        for visit_i, (kv, state) in enumerate(visits):
            entry: dict = {"visit": visit_i}
            if kv is None:
                cache_slots = state.cache
                keys = cache_slots[0]
                values = cache_slots[1]
                convs = [cache_slots[i] for i in range(2, 6)]
            else:
                offset = int(getattr(kv, "offset", 0))
                keys = None if kv.keys is None else kv.keys[..., :offset, :]
                values = None if kv.values is None else kv.values[..., :offset, :]
                convs = [state.cache[i] for i in range(4)]
            def summarize(name: str, arr) -> None:
                if arr is None:
                    entry[name] = None
                    return
                mx.eval(arr)
                norm = float(mx.sqrt(mx.sum(arr.astype(mx.float32) ** 2)).item())
                entry[name] = {
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "l2": norm,
                }
            summarize("keys", keys)
            summarize("values", values)
            entry["conv"] = []
            for c in convs:
                if c is None:
                    entry["conv"].append(None)
                else:
                    mx.eval(c)
                    norm = float(mx.sqrt(mx.sum(c.astype(mx.float32) ** 2)).item())
                    entry["conv"].append(
                        {"shape": list(c.shape), "dtype": str(c.dtype), "l2": norm}
                    )
            cache_summary.append(entry)

    greedy: list[int] = []
    if args.steps > 0:
        tok = int(mx.argmax(last_logits).item())
        greedy.append(tok)
        for _ in range(args.steps - 1):
            out = model.forward(mx.array([[tok]]), cache)
            mx.eval(out)
            row = out[0, -1, :unpadded]
            mx.eval(row)
            tok = int(mx.argmax(row).item())
            greedy.append(tok)

    result = {
        "model_dir": str(args.model_dir),
        "mlx_version": str(mx.__version__ if hasattr(mx, "__version__") else ""),
        "tokens": tokens,
        "prefill_secs": prefill_secs,
        "greedy_ids": greedy,
        "visit_trace": trace_records,
        "cache_summary": cache_summary,
    }
    if not args.no_logits:
        result["logits_last"] = [float(x) for x in last_logits.tolist()]
        result["logits_argmax"] = int(mx.argmax(last_logits).item())
        result["logits_max"] = float(mx.max(last_logits).item())
    Path(args.output).write_text(json.dumps(result))
    print(
        f"wrote {args.output}: tokens={len(tokens)} trace={len(trace_records)} "
        f"greedy={len(greedy)} prefill_s={prefill_secs:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
