"""Phase 3 Profiler: Measure Params, GMACs (600x400), GPU latency, and Peak VRAM."""

import argparse
import csv
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from thop import profile

from models.hybrid_mirnet import build_ablation_model


def profile_model(cfg: str, device: torch.device, h: int = 400, w: int = 600, n_warmup: int = 3, n_runs: int = 10) -> dict:
    kwargs = {}
    if cfg in ("D", "L_MIR", "L_RST"):
        kwargs = {"use_illum_attn": True, "use_snr_prior": True, "color_space": "srgb"}
    m = build_ablation_model(cfg, **kwargs).to(device).eval()
    params = sum(p.numel() for p in m.parameters())
    x = torch.rand(1, 3, h, w, device=device)

    with torch.no_grad():
        macs, _ = profile(m, inputs=(x,), verbose=False)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for _ in range(n_warmup):
                with torch.amp.autocast("cuda"):
                    _ = m(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                with torch.amp.autocast("cuda"):
                    _ = m(x)
            torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        lat_ms = 0.0
        vram_mb = 0.0

    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "config": cfg,
        "params": int(params),
        "params_M": round(params / 1e6, 3),
        "gmacs_600x400": round(macs / 1e9, 2),
        "latency_ms": round(lat_ms, 2),
        "peak_vram_mb": round(vram_mb, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["A", "B", "D", "L_MIR", "L_RST"])
    parser.add_argument("--out_prefix", default="results/phase3_efficiency_profile")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for cfg in args.configs:
        r = profile_model(cfg, device)
        rows.append(r)
        print(
            f"{cfg:6s} | Params={r['params_M']:6.3f}M | GMACs={r['gmacs_600x400']:7.2f} | "
            f"Latency={r['latency_ms']:6.2f} ms | VRAM={r['peak_vram_mb']:6.1f} MB",
            flush=True,
        )

    out_dir = os.path.dirname(os.path.join(ROOT, args.out_prefix))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(ROOT, f"{args.out_prefix}.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(ROOT, f"{args.out_prefix}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "params", "params_M", "gmacs_600x400", "latency_ms", "peak_vram_mb"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

