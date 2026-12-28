"""Two-Sided Wilcoxon + Holm-Bonferroni Multiple-Comparison Audit & 95% Bootstrap CIs.

Addresses Reviewer #1 Critique #12 & Reviewer #2 caveat #5: replaces unadjusted
one-sided tests with strict two-sided Wilcoxon signed-rank tests, family-wise
Holm-Bonferroni correction, and 10,000-resample paired bootstrap 95% CIs.
"""
import json, os
import numpy as np
from scipy.stats import wilcoxon

ROOT = r"d:\sip project submission"
os.chdir(ROOT)


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_stats(a, b, higher_better=True, rng=None, n_boot=10000):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    p_two = float(wilcoxon(diff, alternative="two-sided").pvalue)
    wins = int((diff > 0).sum()) if higher_better else int((diff < 0).sum())
    if rng is None:
        rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(len(diff)),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "wins": f"{wins}/{len(diff)}",
        "p_two_sided": p_two,
    }


def extract(comp, model_key, split, metric):
    rows = sorted(comp[model_key]["splits"][split]["per_image"], key=lambda r: r["image"])
    return [r[metric] for r in rows]


def extract_3seed_mean(comp, prefix, split, metric):
    mats = [extract(comp, f"{prefix}_{s}", split, metric) for s in ("s42", "s123", "s456")]
    return list(np.mean(mats, axis=0))


def apply_family(name, items):
    adj = holm_adjust([x["p_two_sided"] for x in items])
    print(f"\n=== Family: {name} (m={len(items)} tests, Holm-Bonferroni) ===")
    out = []
    for x, ph in zip(items, adj):
        row = dict(x)
        row["p_holm"] = float(ph)
        row["sig_005"] = bool(ph < 0.05)
        out.append(row)
        print(
            f"  {row['test']:36s} diff={row['diff']:+.4f} CI95={row['ci95']} "
            f"wins={row['wins']:7s} p2={row['p_two_sided']:.3e} p_holm={ph:.3e} {'*' if ph < 0.05 else 'ns'}"
        )
    return out


def main():
    rng = np.random.default_rng(2026)
    comp = json.load(open("experiments/eval_results/comprehensive_eval.json"))
    unp = json.load(open("Results/unpaired_wilcoxon_n128.json"))["per_image"]

    # Family 1: Clean 130ep pairwise tests (strictly paired per image)
    f1 = []
    for label, ma, mb, sp, met, hb in [
        ("CleanD vs CleanB (eval15 PSNR)", "D_130ep_clean", "B_130ep_clean", "eval15", "psnr", True),
        ("CleanD vs CleanB (eval15 SSIM)", "D_130ep_clean", "B_130ep_clean", "eval15", "ssim", True),
        ("CleanD vs CleanB (eval15 LPIPS)", "D_130ep_clean", "B_130ep_clean", "eval15", "lpips", False),
        ("CleanD vs CleanB (val35 LPIPS)", "D_130ep_clean", "B_130ep_clean", "val35", "lpips", False),
        ("CleanD vs ConfigA (eval15 PSNR)", "D_130ep_clean", "A_20ep", "eval15", "psnr", True),
        ("CleanD vs ConfigA (eval15 SSIM)", "D_130ep_clean", "A_20ep", "eval15", "ssim", True),
    ]:
        r = paired_stats(extract(comp, ma, sp, met), extract(comp, mb, sp, met), hb, rng)
        r["test"] = label
        f1.append(r)

    # Family 2: 15ep 3-seed seed-averaged per-image controls (n=35 val35, independent image units!)
    f2 = []
    for label, pa, pb, met, hb in [
        ("D vs B (val35 PSNR, 3s-avg n=35)", "D_15ep", "B_15ep", "psnr", True),
        ("D vs B (val35 LPIPS, 3s-avg n=35)", "D_15ep", "B_15ep", "lpips", False),
        ("D vs E (val35 LPIPS, 3s-avg n=35)", "D_15ep", "E_15ep", "lpips", False),
        ("D vs F (val35 PSNR, 3s-avg n=35)", "D_15ep", "F_15ep", "psnr", True),
        ("D vs F (val35 LPIPS, 3s-avg n=35)", "D_15ep", "F_15ep", "lpips", False),
        ("D vs G (val35 PSNR, 3s-avg n=35)", "D_15ep", "G_15ep", "psnr", True),
        ("D vs G (val35 LPIPS, 3s-avg n=35)", "D_15ep", "G_15ep", "lpips", False),
    ]:
        r = paired_stats(extract_3seed_mean(comp, pa, "val35", met), extract_3seed_mean(comp, pb, "val35", met), hb, rng)
        r["test"] = label
        f2.append(r)

    # Family 3: Unpaired N=128 DCDM+ISP vs Retinexformer & Raw
    f3 = []
    for label, a_k, b_k, met, hb in [
        ("DCDM+ISP vs RF (CLIP-IQA)", "DCDM_ISP", "Retinexformer_LOLv1", "clip_iqa", True),
        ("DCDM+ISP vs RF (clip99%)", "DCDM_ISP", "Retinexformer_LOLv1", "clip99", False),
        ("DCDM+ISP vs Raw (BRISQUE)", "DCDM_ISP", "Raw", "brisque", False),
        ("DCDM+ISP vs Raw (CLIP-IQA)", "DCDM_ISP", "Raw", "clip_iqa", True),
        ("DCDM+ISP vs Raw (clip99%)", "DCDM_ISP", "Raw", "clip99", False),
    ]:
        va = [r[a_k][met] for r in unp]
        vb = [r[b_k][met] for r in unp]
        if met == "clip99":
            va = [100.0 * v for v in va]
            vb = [100.0 * v for v in vb]
        r = paired_stats(va, vb, hb, rng)
        r["test"] = label
        f3.append(r)

    results = {
        "clean_130ep": apply_family("Clean 130ep Pairwise", f1),
        "ablation_15ep_3seed_imgavg": apply_family("15ep 3-Seed Image-Avg Controls (n=35)", f2),
        "unpaired_n128": apply_family("Unpaired N=128", f3),
    }
    out_p = "Results/significance_holm_audit.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
