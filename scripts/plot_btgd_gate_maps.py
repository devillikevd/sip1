"""Plot publication-grade BTGD spatial gate maps and pixel-entropy distributions."""
import os, sys
if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = r"d:\sip project submission"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from evaluate_unified import build_datasets, load_model_from_spec, load_rgb_np


def get_gate_and_ent(ckpt, pairs, dev):
    m = load_model_from_spec("L_RST", ckpt, dev, use_ema=False)
    ents, first_w = [], None
    with torch.no_grad():
        for i, (lp_p, _) in enumerate(pairs):
            inp = load_rgb_np(lp_p)
            x = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            out = m(x, return_dict=True)
            w = out["fusion_weights"]["spatial_weights"].float().clamp(1e-6, 1.0)[0]
            h = -(w * torch.log(w)).sum(dim=0).cpu().numpy()
            ents.append(h.ravel())
            if i == 0:
                first_w = w.cpu().numpy().transpose(1, 2, 0)
    del m; torch.cuda.empty_cache()
    return first_w, np.concatenate(ents)


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_datasets(exclude_our485_md5=True)
    # Show spatial routing on LOL-v2 strict-14 00705.png (or eval15 #780 first)
    ev_scene = [p for p in ds["eval15"] if "780" in os.path.basename(p[0])]
    if not ev_scene:
        ev_scene = ds["eval15"][:1]
    val_pairs = ds["val35"]

    base = r"C:\Users\HP\.gemini\antigravity\brain\e2a095fb-8fbf-4fb0-ba8c-e550f88a5edd\scratch\btgd_ablation"
    arms = [
        ("IsupOnly\n(unreg.)", os.path.join(base, "BTGD_0_IsupOnly/checkpoints/best_model.pth"), "#7f8c8d", "--"),
        ("Unbounded L_gdiv\n(w=0.05)", os.path.join(base, "BTGD_1_Unbounded/checkpoints/best_model.pth"), "#d62728", "-"),
        ("L_btgd H_t=0.55\n(w=0.08)", os.path.join(base, "BTGD_2_Bounded055/checkpoints/best_model.pth"), "#1f77b4", "-"),
        ("L_btgd H_t=0.80\n(w=0.08)", os.path.join(base, "BTGD_3_Bounded080_s42/checkpoints/best_model.pth"), "#2ca02c", "-"),
    ]
    inp_vis = load_rgb_np(ev_scene[0][0])

    fig = plt.figure(figsize=(10.5, 4.35), dpi=220)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 0.95], hspace=0.38, wspace=0.14)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(np.clip(inp_vis * 2.5, 0, 1))
    ax0.set_title("Input (×2.5 vis.)\neval15 #780", fontsize=8.5, fontweight="bold")
    ax0.axis("off")

    ax_hist = fig.add_subplot(gs[1, :])
    bins = np.linspace(0.0, np.log(3.0) + 0.01, 90)
    centers = 0.5 * (bins[:-1] + bins[1:])

    for idx, (label, ck, col, ls) in enumerate(arms):
        w_map, _ = get_gate_and_ent(ck, ev_scene, dev)
        _, v_ents = get_gate_and_ent(ck, val_pairs, dev)
        sat = 100.0 * float((v_ents < 0.16).mean())
        h_mean = float(v_ents.mean())

        ax = fig.add_subplot(gs[0, idx + 1])
        ax.imshow(np.clip(w_map, 0, 1))
        ax.set_title(f"{label}\nH={h_mean:.3f}", fontsize=8.2, fontweight="bold", color=col if idx > 0 else "#222")
        ax.axis("off")

        hist, _ = np.histogram(v_ents, bins=bins, density=True)
        lbl_h = label.replace("\n", " ") + f"  (mean H={h_mean:.3f})"
        ax_hist.plot(centers, hist, color=col, linestyle=ls, linewidth=1.9, label=lbl_h)
        ax_hist.fill_between(centers, 0, hist, color=col, alpha=0.10)

    ax_hist.axvline(np.log(3.0), color="#444", linestyle=":", linewidth=1.2, label="Uniform max (ln 3 = 1.099)")
    ax_hist.axvline(0.55, color="#1f77b4", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_hist.axvline(0.80, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_hist.set_xlim(0.0, 1.12)
    ax_hist.set_xlabel("Per-Pixel Gate Entropy H(W_s | p)  [nats]", fontsize=8.5)
    ax_hist.set_ylabel("Density (val35)", fontsize=8.5)
    ax_hist.set_title("Spatial Gate Weight Maps (R=Raw, G=Backbone, B=Illum) & val35 Pixel-Entropy Control (s42)", fontsize=8.8, fontweight="bold", y=1.02)
    ax_hist.legend(fontsize=7.3, loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    ax_hist.grid(alpha=0.22, linestyle="--")
    ax_hist.set_ylim(bottom=0)

    fig.suptitle("Bounded Target-Entropy Gate Diversity (L_btgd): Eliminating Uniform & One-Hot Collapse", fontsize=10.2, fontweight="bold", y=0.985)
    out_p = os.path.join(ROOT, "Results/btgd_gate_maps.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()

