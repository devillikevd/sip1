"""Generate upgraded Fig. 14 qualitative unpaired showcase:
Input | Retinexformer (LOLv1) | LSRW_s2 Raw (no ISP) | LSRW_s2 + ISP v2 (Ours)
across LIME, DICM, MEF, and VV (reporting exact per-image BRISQUE / CLIP-IQA / clip%).
"""
import json, os, sys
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
from isp_finish import adaptive_isp_finish
from scripts.eval_official_sota import load_retinexformer
from scripts.eval_unpaired import load_img_tensor
from scripts.eval_unpaired_wilcoxon import infer_pad8
from scripts.evaluate_unified import load_model_from_spec


def main():
    os.chdir(ROOT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = json.load(open("Results/lsrw_s2_wilcoxon_n128.json"))["per_image"]

    dirs = {
        "LIME": "data/benchmarks/LIME",
        "DICM": "data/benchmarks/DICM_69",
        "MEF": "data/benchmarks/MEF",
        "VV": "data/benchmarks/VV",
    }
    chosen = []
    for bn in ("LIME", "DICM", "MEF", "VV"):
        sub = [r for r in data if r["dataset"] == bn]
        # Deterministic selection: scene with highest RF clip99% (illustrating solarization) where LSRW_s2_ISP stays <2% clipped
        safe = [r for r in sub if r["LSRW_s2_ISP"]["clip99"] < 0.02]
        pick = max(safe if safe else sub, key=lambda r: r["Retinexformer_LOLv1"]["clip99"] - r["LSRW_s2_ISP"]["clip99"])
        chosen.append(pick)
        print(f"Picked {bn}/{pick['file']}: RF clip={100*pick['Retinexformer_LOLv1']['clip99']:.1f}%, LSRW_ISP clip={100*pick['LSRW_s2_ISP']['clip99']:.2f}%, LSRW_ISP BR={pick['LSRW_s2_ISP']['brisque']:.1f} CI={pick['LSRW_s2_ISP']['clip_iqa']:.3f}")

    m_rf = load_retinexformer("LOL_v1.pth", dev)
    m_ls = load_model_from_spec("L_RST", "experiments/kaggle_outputs_lrst_lsrw_dmef_v2/outputs/s2_lol600/checkpoints/best_model.pth", dev, use_ema=False)

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 6.2), dpi=220)
    col_titles = ["Input", "Retinexformer (LOLv1)", "LSRW_s2 Raw (no ISP)", "LSRW_s2 + ISP v2 (Ours)"]
    for r_idx, rec in enumerate(chosen):
        bn, fn = rec["dataset"], rec["file"]
        fp = os.path.join(ROOT, dirs[bn], fn)
        inp = load_img_tensor(fp, max_side=640).squeeze(0).numpy().transpose(1, 2, 0)
        rf = infer_pad8(m_rf, inp, dev)
        raw = infer_pad8(m_ls, inp, dev)
        isp = adaptive_isp_finish(raw, inp, use_edge_crisp=True, use_auto_deblock=True)
        imgs = [inp, rf, raw, isp]
        keys = ["Raw", "Retinexformer_LOLv1", "LSRW_s2_Raw", "LSRW_s2_ISP"]
        for c_idx, (im, mk) in enumerate(zip(imgs, keys)):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(im, 0, 1))
            sc = rec[mk]
            lbl = f"{bn}/{fn}" if c_idx == 0 else ""
            sub_t = f"BR {sc['brisque']:.1f} | CI {sc['clip_iqa']:.2f} | C {100*sc['clip99']:.1f}%"
            title = f"{col_titles[c_idx]}\n{sub_t}" if r_idx == 0 else sub_t
            ax.set_title(title, fontsize=6.7, fontweight="bold" if (r_idx == 0 or c_idx == 3) else "normal", color="#0F294A" if c_idx == 3 else "#111827", pad=2.2)
            if c_idx == 0:
                ax.set_ylabel(bn, fontsize=8.0, fontweight="bold", labelpad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.6)

    plt.subplots_adjust(left=0.04, right=0.995, top=0.935, bottom=0.015, wspace=0.04, hspace=0.22)
    out_p = "Results/isp_finish_showcase_lsrw.png"
    fig.savefig(out_p, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()

