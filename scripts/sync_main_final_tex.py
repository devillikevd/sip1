"""Generate synced Overleaf-ready 8-page paper/main_final.tex (v4 — All 39 Review Items).

Mirrors Paper_FINAL_IEEE.pdf dynamically from verified JSONs:
- Unified naming: L_RST (2.89M), HybridMIRNet (32.56M), No gate loss, Unbounded,
  Target-Ent. 0.55 / 0.80, Per-Px 0.55.
- 8 figures, Tables I-XI, 26 verified BibTeX citations in strict [1..26] order.
"""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def load_j(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


ep = load_j("Results/uniform_ep30_and_eval15_noise.json")
hmir = load_j("Results/hybridmirnet_32m_btgd.json")
gb = load_j("Results/gate_bimodal_entropy_bins.json")
cf = load_j("Results/cf_ablation_and_saturation.json")["cf_single_term_ablation_lrst_20ep"]
cpg = load_j("Results/causal_gate_and_pg_noise.json")
v4 = load_j("Results/v4_skip_intv_and_dhash.json")
ss = load_j("Results/phase4_samesplit_sota.json")
rf_off = load_j("Results/phase4_official_retinexformer.json")["Retinexformer_LOLv1_Official"]["eval15"]["standard"]

cl, e15n, hme15 = ep["lrst_ep30_clean"], ep["lrst_ep30_eval15_noise"], ep["hmir_eval15_noise"]
hr = lambda a: f"{min(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}--{max(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}"
sr = lambda a: f"{min(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}--{max(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}\\%"
fp = lambda p: f"${f'{p:.2e}'.split('e')[0]}\\times 10^{{{int(f'{p:.2e}'.split('e')[1])}}}$" if p < 1e-2 else f"{p:.3f}"

eb = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
er = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)
rf40, sn40 = ss["retinexformer_SameSplit_40ep"], ss["snrnet_SameSplit_40ep"]
rh_isup, rh_b80, hm_b80 = cl["IsupOnly"], cl["Bounded080"], hmir["HMIR_Bounded080"]

t3_rows = [f"{al} & {cl[ak]['val35_mean']['psnr']:.2f} / {cl[ak]['val35_mean']['ssim']:.4f} / {cl[ak]['val35_mean']['lpips']:.4f} / {cl[ak]['val35_mean']['de76']:.2f} & {cl[ak]['eval15_mean']['psnr']:.2f} / {cl[ak]['eval15_mean']['ssim']:.4f} / {cl[ak]['eval15_mean']['lpips']:.4f} / {cl[ak]['eval15_mean']['de76']:.2f} & {cl[ak]['val35_mean']['pixel_ent']:.3f} [{hr(ak)}] & {cl[ak]['val35_mean']['mean_branch_ent']:.3f} & {cl[ak]['val35_mean']['pct_max_gt_095']:.2f}\\% & {cl[ak]['val35_mean']['ws_std_mean']:.3f} \\\\"
           for ak, al in [("IsupOnly", "No gate loss (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "Target-Ent. 0.55 (0.08)"), ("Bounded080", "\\textbf{Target-Ent. 0.80 (0.08)}"), ("PerPixel055", "\\textbf{Per-Px 0.55 (0.08)}")]]

ep30b = gb["lrst_val35_3seed_ep30"]
t4a_rows = [f"{bl} & {ep30b[bk]['pct_H_lt_005']:.1f}\\% & {ep30b[bk]['pct_H_lt_023']:.1f}\\% & {ep30b[bk]['pct_H_023_055']:.1f}\\% & {ep30b[bk]['pct_H_055_080']:.1f}\\% & {ep30b[bk]['pct_H_080_100']:.1f}\\% & {ep30b[bk]['pct_H_ge_100']:.1f}\\% \\\\"
            for bk, bl in [("IsupOnly", "No gate loss"), ("Unbounded", "Unbounded"), ("Mean055", "Target-Ent. 0.55"), ("Mean080", "Target-Ent. 0.80"), ("PerPixel055", "Per-Px 0.55")]]
t4b_rows = [f"{cl_lbl} & {cf[ck]['psnr']:.2f} / {cf[ck]['ssim']:.4f} / {cf[ck]['lpips']:.4f} & {cf[ck]['L_std']:.4f} & {cf[ck]['pixel_ent']:.3f} & {cf[ck]['pct_max_gt_095']:.1f}\\% \\\\"
            for ck, cl_lbl in [("CF_0_Base", "Base (no extra terms)"), ("CF_1_IsupOnly", "+Illum.\\ sup.\\ (0.5, 0.2)"), ("CF_2_SNR_AttnOnly", "+SNR attn.\\ only"), ("CF_3_GDivOnly", "+Unbounded ($w{=}0.01$)"), ("CF_4_Full", "All terms ($w{=}0.01$)")]]

wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
fmt = lambda t, d: f"{t['diff']:+.{d}f} ({t['wins']}, {fp(t['p_holm'])}{'*' if t['sig_005'] else ' ns'})"
t5_rows = [f"$\\sigma{{=}}{sv}$ & {e15n['summary']['Bounded080'][sv]['psnr']['mean']:.2f} / {e15n['summary']['Bounded080'][sv]['ssim']['mean']:.3f} & {fmt(wt15[f'B080 vs Unbounded s={sv} PSNR'], 3)} & {fmt(wt15[f'B080 vs Unbounded s={sv} SSIM'], 4)} & {fmt(wt15[f'B080 vs IsupOnly s={sv} PSNR'], 3)} & {fmt(wt15[f'B080 vs IsupOnly s={sv} SSIM'], 4)} \\\\"
           for sv in ("0.01", "0.02", "0.03", "0.05", "0.08")]

t6_rows = [f"{al} & {e15n['summary'][ak]['0.05']['psnr']['mean']:.2f}$\\pm${e15n['summary'][ak]['0.05']['psnr']['std']:.2f} & {e15n['summary'][ak]['0.05']['ssim']['mean']:.4f} / {e15n['summary'][ak]['0.05']['lpips']['mean']:.3f} / {e15n['summary'][ak]['0.05']['de76']['mean']:.2f} & {str(e15n['summary'][ak]['0.05']['psnr']['seeds'])} \\\\"
           for ak, al in [("IsupOnly", "No gate loss (0.0\\%)"), ("Unbounded", "Unbounded (94.0\\%)"), ("Bounded055", "Target-Ent. 0.55 (24.2\\%)"), ("Bounded080", "\\textbf{Target-Ent. 0.80 (0.0\\%)}"), ("PerPixel055", "Per-Px 0.55 (0.03\\%)")]]

t7_rows = [f"{al} & {hmir[ak]['val35']['psnr']:.2f} / {hmir[ak]['val35']['ssim']:.4f} / {hmir[ak]['val35']['lpips']:.4f} / {hmir[ak]['val35']['de76']:.2f} & {hmir[ak]['eval15']['psnr']:.2f} / {hmir[ak]['eval15']['ssim']:.4f} / {hmir[ak]['eval15']['lpips']:.4f} / {hmir[ak]['eval15']['de76']:.2f} & {hmir[ak]['val35']['pixel_ent']:.3f} & {hmir[ak]['val35']['mean_branch_ent']:.3f} & {hmir[ak]['val35']['pct_max_gt_095']:.2f}\\% / {hmir[ak]['eval15']['pct_max_gt_095']:.2f}\\% & {float(np.mean(hmir[ak]['val35']['ws_std'])):.3f} \\\\"
           for ak, al in [("HMIR_IsupOnly", "No gate loss (0.00)"), ("HMIR_Unbounded", "Unbounded (0.05)"), ("HMIR_Bounded080", "\\textbf{Target-Ent. 0.80 (0.08)}")]]

ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
t8_rows = []
for sv in ("0.0", "0.01", "0.03", "0.05"):
    sm = hme15["summary"]
    fm = lambda a: f"{sm[a][sv]['psnr']:.2f}/{sm[a][sv]['ssim']:.3f}/{sm[a][sv]['lpips']:.3f}"
    cell = lambda ref: " / ".join(f"{ht15[f'B080 vs {ref} s={sv} {mk}']['diff']:+.{d}f}{'*' if ht15[f'B080 vs {ref} s={sv} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
    t8_rows.append(f"$\\sigma{{=}}{sv}$ & {fm('HMIR_IsupOnly')} & {fm('HMIR_Unbounded')} & {fm('HMIR_Bounded080')} & {cell('HMIR_Unbounded')} & {cell('HMIR_IsupOnly')} \\\\")

lpg, hpg = cpg["lrst_ep30_pg_eval15"]["summary"], cpg["hmir_ep20_pg_eval15"]["summary"]
lpt = {t["test"]: t for t in cpg["lrst_ep30_pg_eval15"]["wilcoxon_holm_18"]}
hpt = {t["test"]: t for t in cpg["hmir_ep20_pg_eval15"]["wilcoxon_holm_18"]}
t9_rows = []
for rk, rl in [("PG_low", "PG-Low"), ("PG_med", "PG-Med"), ("PG_high", "PG-High")]:
    fm = lambda a: f"{lpg[a][rk]['psnr']:.2f}/{lpg[a][rk]['ssim']:.3f}/{lpg[a][rk]['lpips']:.3f}"
    cu = " / ".join(f"{lpt[f'B080 vs Unbounded {rk} {mk}']['diff']:+.{d}f}{'*' if lpt[f'B080 vs Unbounded {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
    ci = " / ".join(f"{lpt[f'B080 vs IsupOnly {rk} {mk}']['diff']:+.{d}f}{'*' if lpt[f'B080 vs IsupOnly {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
    t9_rows.append(f"L\\_RST {rl} & {fm('IsupOnly')} & {fm('Unbounded')} & {fm('Bounded080')} & {cu} & {ci} \\\\")
for rk, rl in [("PG_low", "PG-Low"), ("PG_med", "PG-Med"), ("PG_high", "PG-High")]:
    fm = lambda a: f"{hpg[a][rk]['psnr']:.2f}/{hpg[a][rk]['ssim']:.3f}/{hpg[a][rk]['lpips']:.3f}"
    cu = " / ".join(f"{hpt[f'B080 vs HMIR_Unbounded {rk} {mk}']['diff']:+.{d}f}{'*' if hpt[f'B080 vs HMIR_Unbounded {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
    ci = " / ".join(f"{hpt[f'B080 vs HMIR_IsupOnly {rk} {mk}']['diff']:+.{d}f}{'*' if hpt[f'B080 vs HMIR_IsupOnly {rk} {mk}']['sig_005'] else ''}" for mk, d in (("PSNR", 2), ("SSIM", 3), ("LPIPS", 3)))
    t9_rows.append(f"HMIR {rl} & {fm('HMIR_IsupOnly')} & {fm('HMIR_Unbounded')} & {fm('HMIR_Bounded080')} & {cu} & {ci} \\\\")

ls_, hs_ = v4["lrst_3seed_skip_intv_e15_s005"], v4["hmir_s42_skip_intv_e15_s005"]
t10_rows = [
    f"{lbl} & {hs_[ak]['natural']['psnr']:.2f} & {hs_[ak]['skip_only_Im']['psnr']:.2f} & {hs_[ak]['uniform']['psnr']:.2f} & {hs_[ak]['raw']['psnr']:.2f} & {hs_[ak]['backbone']['psnr']:.2f} & {hs_[ak]['illum']['psnr']:.2f} & {hs_[ak]['noskip_natural']['psnr']:.2f} \\\\"
    for lbl, ak in [("HybridMIRNet No gate loss (s42)", "HMIR_IsupOnly"), ("HybridMIRNet Target-Ent. 0.80 (s42)", "HMIR_Bounded080"), ("\\textbf{HybridMIRNet Unbounded (s42)}", "HMIR_Unbounded")]
] + [
    f"{lbl} & {ls_[ak]['natural']['mean']:.2f}$\\pm${ls_[ak]['natural']['std']:.2f} & {ls_[ak]['skip_only_Im']['mean']:.2f}$\\pm${ls_[ak]['skip_only_Im']['std']:.2f} & {ls_[ak]['uniform']['mean']:.2f}$\\pm${ls_[ak]['uniform']['std']:.2f} & {ls_[ak]['raw']['mean']:.2f}$\\pm${ls_[ak]['raw']['std']:.2f} & {ls_[ak]['backbone']['mean']:.2f}$\\pm${ls_[ak]['backbone']['std']:.2f} & {ls_[ak]['illum']['mean']:.2f}$\\pm${ls_[ak]['illum']['std']:.2f} & {ls_[ak]['noskip_natural']['mean']:.2f}$\\pm${ls_[ak]['noskip_natural']['std']:.2f} \\\\"
    for lbl, ak in [("L\\_RST No gate loss (3 seeds)", "IsupOnly"), ("\\textbf{L\\_RST Target-Ent. 0.80 (3 seeds)}", "Bounded080"), ("L\\_RST Unbounded (3 seeds)", "Unbounded")]
]

tex = r"""% Flagship 8-Page IEEE Conference Manuscript (v4 — Addresses All 39 Review Items)
% Mirrors Paper_FINAL_IEEE.pdf (8 figures, Tables I-XI, 26 verified citations [1..26]).
% Toggle double-blind review: \blindtrue (anonymous) / \blindfalse (camera-ready).
\newif\ifblind
\blindfalse

\documentclass[conference,a4paper]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{cite}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

\begin{document}
\title{Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement:\\When a Target-Entropy Penalty Helps---and When It Does Not}
\ifblind
\author{\IEEEauthorblockN{Anonymous Authors}\IEEEauthorblockA{Double-blind review submission}}
\else
\author{\IEEEauthorblockN{Vyom Dubey, Vijendra, and Gautam}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering}, IIIT Sonepat, Haryana, India\\
dubeyvyom26@gmail.com \quad | \quad Code: \url{https://github.com/devillikevd/sip1}}}
\fi
\maketitle

\begin{abstract}
We study fusion-gate saturation in multi-stream low-light enhancement. A negative mutual-information regularizer---known from clustering and mixture-of-experts routing to favor confident, balanced assignments---drives near-one-hot gating (94.0\% on a 2.89M Restormer hybrid, L\_RST; 87.3\% on a 32.56M CNN, HybridMIRNet), whereas removing gate regularization leaves gates nearly uniform (0.0\% saturation). A target-entropy penalty ($H_t{=}0.80$) removes saturation (0.00\% and 0.23\%). On L\_RST (15 runs: 5 arms $\times$ 3 seeds, uniform Epoch~30), the penalty improves image-level results over the unbounded loss under stronger synthetic Gaussian and Poisson-Gaussian noise, although gains over no gate loss are small relative to seed variation (e.g., $+0.25$~dB vs.\ $\pm 0.36$~dB at $\sigma{=}0.05$) and mild noise favors no gate loss. On HybridMIRNet (single seed), unbounded gating performs better under heavy Gaussian ($+0.49$~dB) and PG-High ($+0.52$~dB) noise. Skip-ablated forced-gate experiments show that the Stage-4 backbone skip carries most of the output ($\Delta I$-only drops to 6.6--6.9~dB), preventing clean branch isolation; on HybridMIRNet, the heavy-noise difference is already present in the Stage-2 output before Stage-3 fusion.
\end{abstract}

\begin{IEEEkeywords}
Low-light enhancement, gate saturation, mutual information, target-entropy penalty, skip ablation.
\end{IEEEkeywords}

\section{Introduction}
Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors~\cite{land1977retinex,guo2017lime} with deep restoration backbones~\cite{zamir2020mirnet,zamir2022restormer} to lift exposure while suppressing noise. Because auxiliary streams are supervised indirectly through final reconstruction loss, adaptive fusion gates can either stay nearly uniform across pixels or collapse into near-binary switches when paired with standard information-theoretic diversity losses.

In discriminative clustering (RIM~\cite{krause2010rim}, IMSAT~\cite{hu2017imsat}) and mixture-of-experts (MoE) routing~\cite{shazeer2017moe,fedus2022switch}, maximizing mutual information (MI) between inputs and discrete assignments intentionally pushes assignments toward confident, balanced one-hot states---akin to the inverse of confidence penalties~\cite{pereyra2017conf}. Meanwhile, multimodal studies document modality imbalance and co-adaptation~\cite{wang2020hard,peng2022ogm}, often mitigated via stochastic stream dropout~\cite{neverova2016moddrop}. For continuous image fusion, this creates a practical question: \textit{when is gate regularization useful compared with leaving gates unregularized (0\% saturation), and when does hard switching unexpectedly help?}

This diagnostic study evaluates that question using uniform final-epoch rules, MD5 plus perceptual-hash leakage audits, realistic shot+read noise, and skip-ablated forced-gate tests across two multi-stream models:
\begin{itemize}
  \item \textbf{Classical characterization \& target-entropy penalty:} We recall why negative-MI gating favors balanced one-hot gates~\cite{krause2010rim,hu2017imsat}, verify optimum-manifold existence for a target-entropy penalty ($H_t$), and evaluate two target levels (0.55, 0.80) plus a per-pixel variant against both Unbounded and No-gate-loss baselines.
  \item \textbf{Confound-aware evaluation \& realistic noise:} On untouched \textit{eval15} (15 runs: 5 arms $\times$ 3 seeds on L\_RST; 3 runs on HybridMIRNet), we test additive Gaussian and heteroscedastic Poisson-Gaussian noise, report all three metrics and both directions without pooling \textit{val35}, and explicitly document remaining weight and model confounds.
  \item \textbf{Skip-ablated intervention \& perceptual-hash audit:} Ablating the Stage-4 skip ($I_m$) shows residual $\Delta I$ cannot stand alone (6.6--6.9~dB), invalidating naive branch-isolation claims; on HybridMIRNet, the heavy-noise gap already appears in $I_m$ alone (16.47 vs.\ 15.37/15.03~dB). A 64-bit dHash audit reveals 13/15 \textit{LOL-v1 eval15} GT frames are near-duplicates (dHash${\le}5$) of \textit{our485}, whereas internal \textit{LOL-v2} splits show 0/100.
\end{itemize}

\section{Related Work}
\textit{Mutual-Information, Confidence \& Multimodal Regularization.} Maximizing MI via marginal minus conditional entropy originates in discriminative clustering (RIM~\cite{krause2010rim}, IMSAT~\cite{hu2017imsat}). Sparsely-gated MoE~\cite{shazeer2017moe} and Switch Transformers~\cite{fedus2022switch} combine hard top-$k$ routing with load balancing. Conversely, Pereyra et al.~\cite{pereyra2017conf} penalize overly confident (low-entropy) outputs to improve generalization. In multimodal learning, ModDrop~\cite{neverova2016moddrop} drops entire streams during training to curb co-adaptation, while Wang et al.~\cite{wang2020hard} and Peng et al.~\cite{peng2022ogm} address uneven gradient rates across modalities---directly motivating controlled tests of whether soft or hard gating aids multi-stream restoration.

\textit{Retinex \& Multi-Stream LLIE.} Classical Retinex~\cite{land1977retinex} and LIME~\cite{guo2017lime} precede learned decomposition/unfolding networks (RetinexNet~\cite{wei2018retinexnet}, KinD~\cite{zhang2019kind}, URetinex-Net~\cite{wu2022uretinex}) and quadratic-curve methods (Zero-DCE~\cite{guo2020zerodce}, Zero-DCE++~\cite{li2022zerodcepp}). Multi-scale and Transformer/wavelet backbones include MIRNet~\cite{zamir2020mirnet}, MIRNet-v2~\cite{zamir2023mirnetv2}, Restormer~\cite{zamir2022restormer}, SNR-Net~\cite{xu2022snrnet}, Retinexformer~\cite{cai2023retinexformer}, RetinexMamba~\cite{bai2024retinexmamba}, HVI-CIDNet~\cite{yan2025hvicidnet}, DarkIR~\cite{feijoo2025darkir}, and CWNet~\cite{zhang2025cwnet}; generative models~\cite{jiang2021enlightengan,hou2023gsad} cover unpaired enhancement.

\section{Method and Remark}
\subsection{Shared Four-Stage Architecture \& Equations}
Both models share four stages (Fig.~\ref{fig:arch}): \textbf{HybridMIRNet} (32,561,699 params; 32.21M Stage-2 MIRNet CNN~\cite{zamir2020mirnet}, 74.3K Stage~1) and \textbf{L\_RST} (2,892,427 params; 2.69M Stage-2 three-scale Restormer U-Net~\cite{zamir2022restormer}, 44.4K Stage~1, $\mathrm{dim}{=}48$, blocks $(2,3,4)$, heads $(2,4,8)$). \textbf{Stage~1} runs dilated depthwise-separable SE blocks on $I{\in}[0,1]^{3\times H\times W}$ to predict illumination $L{\in}(0,1]^{1\times H\times W}$, eight curve maps $A_k{\in}[-1,1]$ applied iteratively via $X_k{=}X_{k-1}{+}A_k X_{k-1}(1{-}X_{k-1})$ ($k{=}1..8$) yielding $I_{il}$, and 64-ch features $F_{il}$. \textbf{Stage~2} restores $I_{il}$ to $(I_m,F_m)$. \textbf{Stage~3 (AFF)} encodes raw input $I$ into $F_o$, modulates $F_m$ with $L$, concatenates $[F_o,F_m,F_{il},M_{\mathrm{snr}},L]$, and applies a 3-layer conv gate + softmax to produce $W_s{\in}[0,1]^{3\times H\times W}$ ($\sum_b W_{s,b}{=}1$). A global channel head reweights each branch before a 2-conv residual block outputs $F_{\mathrm{fused}}$. \textbf{Stage~4} outputs $\hat{I}{=}\mathrm{clamp}(I_m{+}\Delta I(F_{\mathrm{fused}}),0,1)$.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig01_arch_simple.png}
  \caption{Shared four-stage multi-stream architecture for HybridMIRNet (32.56M total; 32.21M Stage-2 MIRNet CNN) and L\_RST (2.89M total; 2.69M Stage-2 Restormer U-Net). Notice Stage~4 adds residual $\Delta I$ directly onto backbone output $I_m$, which bypasses Stage-3 gating.}\label{fig:arch}
\end{figure*}

\subsection{Losses, SNR Prior \& Target-Entropy Penalty}
Illumination supervision $\mathcal{L}_{\mathrm{isup}}$, auxiliary curve anchor $\mathcal{L}_{\mathrm{iaux}}$, and local SNR prior $M_{\mathrm{snr}}$ follow:
\begin{align}
  \mathcal{L}_{\mathrm{isup}} &= \bigl\| L - \operatorname{clamp}\!\bigl(B_9(\max_c I)/(B_9(\max_c I_{\mathrm{gt}})+0.05),\,0.02,\,1\bigr) \bigr\|_1,\\
  \mathcal{L}_{\mathrm{iaux}} &= \| I_{il} - I_{\mathrm{gt}} \|_1, \qquad M_{\mathrm{snr}} = \frac{s}{s+1},
\end{align}
where $Y{=}0.299R{+}0.587G{+}0.114B$ is input luminance, $B_9/B_5$ are reflect box blurs (target detached), and $s{=}B_5(Y)/(|Y{-}B_5(Y)|{+}10^{-3})$. Reconstruction uses \textbf{L1 (1.0) + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$}, where $\mathcal{L}_{\mathrm{color}}$ sums gray-world channel-mean RMS $\sqrt{(\mu_R{-}\mu_G)^2+(\mu_R{-}\mu_B)^2+(\mu_G{-}\mu_B)^2+10^{-8}}$ and pixel angular deviation $1{-}\cos(\hat{I}{+}10^{-4},I_{\mathrm{gt}}{+}10^{-4})$, and $\mathcal{L}_{\mathrm{smooth}}$ combines edge-aware TV on $L$ (weighted by $\exp(-10|\nabla Y|)$) with $0.5{\times}$ quadratic TV on $\{A_k\}$. The negative-MI gate loss is $\mathcal{L}_{\mathrm{gdiv}}{=}\mathbb{E}_p[H(W_s|p)]{-}H(\mu_W)$ ($W_s$ clamped to $[10^{-6},1]$, nats); its mean and per-pixel target-entropy penalties are:
\begin{align}
  \mathcal{L}_{\mathrm{btgd}} &= \bigl(\mathbb{E}_p[H(W_s|p)] - H_t\bigr)^2 - H(\mu_W),\\
  \mathcal{L}_{\mathrm{btgd,px}} &= \mathbb{E}_p\bigl[(H(W_s|p) - H_t)^2\bigr] - H(\mu_W).
\end{align}

\noindent\fbox{\parbox{0.96\columnwidth}{\footnotesize
\textbf{Remark 1 (Classical Negative-MI Optimum \& Target Manifold).} For $K{=}3$ softmax branches~\cite{krause2010rim,hu2017imsat}: (i)~Since $H(W_s|p){\ge}0$ (eq.\ iff one-hot) and $H(\mu_W){\le}\ln 3$ (eq.\ iff $\mu_W{=}1/3$ by Gibbs' inequality), $\mathcal{L}_{\mathrm{gdiv}}$ has its unique global minimum $-\ln 3{\approx}-1.099$ at $1/3$-balanced one-hot gates (below 2-way 50/50 at $-0.406$ and uniform at $0.000$). (ii)~For any $H_t{\in}[0,\ln 3]$, both $(\mathbb{E}_p[H]{-}H_t)^2$ and $-H(\mu_W)$ attain their minima simultaneously at $\mathbb{E}_p[H]{=}H_t$, $\mu_W{=}1/3$ (lifting one-hot to $-0.796$ at $H_t{=}0.55$ and $-0.459$ at $0.80$). By the Intermediate Value Theorem, there exists $p^*{=}(a,b,b)$ with $a{+}2b{=}1$ and $H(p^*){=}H_t$; cyclically permuting it across three equal pixel subsets attains $-\ln 3$ for both Eqs.~(3) and~(4).}}

\section{Experimental Setup and Protocols}
\textit{Training \& Confound Disclosure.} On \textbf{LOL-v1} (\textit{our485} split into 450 train / 35 \textit{val35}; held-out \textit{eval15}), all \textbf{15 L\_RST runs (5 arms $\times$ 3 seeds: $\{42,123,456\}$)} train 30 epochs @ $128{\times}128$ random crops (random flip aug., bs=$4{\times}2$, AdamW lr=$3{\times}10^{-4}$, cosine$\to 10^{-6}$, 2ep warmup, FP16), sharing $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$, with $w_{\mathrm{gdiv}}{=}0.00$ (No gate loss), $0.05$ (Unbounded), and $0.08$ (Target-Ent.\ 0.55, 0.80, Per-Px 0.55). $H_t{\in}\{0.55,0.80\}$ were chosen exploratorily to bracket $\ln 2{=}0.693$. \textbf{HybridMIRNet} (32.56M) trains 20 epochs @ $128{\times}128$ (bs=$2{\times}4$, grad-ckpt, lr=$2{\times}10^{-4}$, s42) with identical loss weights. \textit{Confound note:} gate weights (0.05 vs.\ 0.08) and backbone recipes (epochs, LR, batch, seed count, capacity) are unmatched; Section~VI states the resulting scope limits.

\textit{Evaluation \& Statistics.} All checkpoints are evaluated at exact final epochs (Epoch~30 for L\_RST; Epoch~20 for HybridMIRNet, equal to best) at native resolution in \textbf{sRGB [0,1] without GT-mean scaling}: PSNR, channel-axis SSIM, LPIPS (AlexNet v0.1), and CIE $\Delta E_{76}$ (via \textit{rgb2lab}). Synthetic noise uses fixed NumPy seed 2026. Pairwise tests use two-sided Wilcoxon signed-rank tests with Holm--Bonferroni correction ($p_H$) \textbf{across untouched \textit{eval15} images ($n{=}15$)} using 3-seed image means (pooled $n{=}50$ removed). Image-level $p_H$ values do not establish seed-level significance.

\begin{table}[t]\centering
\caption{Exact MD5 \& 64-Bit Perceptual Hash (dHash) Audit}\label{tab:dhash}\scriptsize
\begin{tabular}{lccccc}\toprule
Split Comparison (GT Images) & Tr / Te & MD5 & dHash=0 & dHash${\le}5$ & Min / Med\\\midrule
\textbf{LOL-v1 \textit{our485} vs.\ \textit{eval15}} & 485 / 15 & 0 & 4 & \textbf{13} & 0 / 2\\
\textbf{\textit{our485} vs.\ LOL-v2 Real test} & 485 / 100 & 6 & \textbf{91} & \textbf{91} & 0 / 0\\
LOL-v2 Real train vs.\ test & 689 / 100 & 0 & 0 & 0 & 10 / 16\\
LOL-v2 Syn train vs.\ test & 900 / 100 & 0 & 0 & 0 & 6 / 15\\\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} MD5 catches exact files only. Pixel SSIM confirms 12/15 LOL-v1 \textit{eval15} GT images share SSIM 0.891--0.994 with adjacent-ID frames in \textit{our485} (e.g., $79{\leftrightarrow}81$: 0.994, $55{\leftrightarrow}53$: 0.984). Internal LOL-v2 splits show zero near-duplicates (dHash${\le}5$).}
\end{table}

\begin{table*}[t]\centering
\caption{Direct LOL-v1 Comparison --- Short-Budget Controlled Split (450/35/15) vs.\ Full-485 Published Baselines}\label{tab:lolv1}\scriptsize
\begin{tabular}{lccccc}\toprule
Method (Source / Schedule) & Params & GMACs@$256^2$ & \textit{val35} (P / S / L) & LOL-v1 \textit{eval15} (P / S / L) & Protocol / Split\\\midrule
SNR-Net~\cite{xu2022snrnet} (40ep, 1 seed, \texttt{nframes=5}) & 39.12M$^*$ & 26.35 & """ + f"{sn40['val35']['standard']['psnr']:.2f} / {sn40['val35']['standard']['ssim']:.4f} / {sn40['val35']['standard']['lpips']:.4f} & {sn40['eval15']['standard']['psnr']:.2f} / {sn40['eval15']['standard']['ssim']:.4f} / {sn40['eval15']['standard']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
Retinexformer~\cite{cai2023retinexformer} (40ep, 1 seed) & 1.61M & 15.57 & """ + f"{rf40['val35']['standard']['psnr']:.2f} / {rf40['val35']['standard']['ssim']:.4f} / {rf40['val35']['standard']['lpips']:.4f} & {rf40['eval15']['standard']['psnr']:.2f} / {rf40['eval15']['standard']['ssim']:.4f} / {rf40['eval15']['standard']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
HybridMIRNet Target-Ent.\ 0.80 (20ep, s42) & 32.56M & ---$^\dagger$ & """ + f"{hm_b80['val35']['psnr']:.2f} / {hm_b80['val35']['ssim']:.4f} / {hm_b80['val35']['lpips']:.4f} & {hm_b80['eval15']['psnr']:.2f} / {hm_b80['eval15']['ssim']:.4f} / {hm_b80['eval15']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
L\_RST No gate loss (30ep, 3 seeds) & 2.89M & 42.75 & """ + f"{rh_isup['val35_mean']['psnr']:.2f} / {rh_isup['val35_mean']['ssim']:.4f} / {rh_isup['val35_mean']['lpips']:.4f} & {rh_isup['eval15_mean']['psnr']:.2f} / {rh_isup['eval15_mean']['ssim']:.4f} / {rh_isup['eval15_mean']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
\textbf{L\_RST Target-Ent.\ 0.80 (30ep, 3 seeds)} & \textbf{2.89M} & \textbf{42.75} & \textbf{""" + f"{rh_b80['val35_mean']['psnr']:.2f} / {rh_b80['val35_mean']['ssim']:.4f} / {rh_b80['val35_mean']['lpips']:.4f}" + r"""} & \textbf{""" + f"{rh_b80['eval15_mean']['psnr']:.2f} / {rh_b80['eval15_mean']['ssim']:.4f} / {rh_b80['eval15_mean']['lpips']:.4f}" + r"""} & \textbf{Same 450/35/15 split}\\
CWNet~\cite{zhang2025cwnet} (ICCV'25, pub.) & --- & --- & --- & 23.60 / 0.850 / --- & Full-485 published$^\ddagger$\\
\textbf{Retinexformer~\cite{cai2023retinexformer} (official ckpt)} & \textbf{1.61M} & \textbf{15.57} & \textbf{---} & \textbf{""" + f"{rf_off['psnr']:.2f} / {rf_off['ssim']:.4f} / {rf_off['lpips']:.4f}" + r"""} & \textbf{Full-485 long sched.}\\\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} $^*$Exact instantiated parameter count of the local 40ep SNR-Net run (default \texttt{nframes=5}; paper reports a 4.01M variant). $^\dagger$HybridMIRNet uses 508.3 GMACs @$600{\times}400$ (L\_RST: 156.6). $^\ddagger$CWNet reports 23.60/0.850 on LOL-v1 (rounded from 0.8496) and updates LOL-v2-Real to 21.65/0.8604. Baselines HVI-CIDNet~\cite{yan2025hvicidnet}, DarkIR~\cite{feijoo2025darkir}, and MIRNet-v2~\cite{zamir2023mirnetv2} are cited in Section~II but not re-trained locally.}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_cross_arch_v4.png}
  \caption{Controlled LOL-v1 450/35/15 comparison: L\_RST (30ep, 3 seeds) vs.\ HybridMIRNet (20ep, s42). Unbounded gating ($w{=}0.05$) saturates both models ($94.0\%/87.3\%$); target-entropy penalty ($H_t{=}0.80$, $w{=}0.08$) cuts saturation ($0.00\%/0.23\%$). Clean PSNR spreads: 0.06/0.08~dB (L\_RST \textit{val35}/\textit{eval15}, 3 arms) and 0.21/0.29~dB (HybridMIRNet \textit{val35}/\textit{eval15}).}\label{fig:crossarch}
\end{figure*}

\section{Experimental Results}
\subsection{LOL-v1 Benchmark Context \& Overlap Findings}
Table~\ref{tab:lolv1} places our short-budget models alongside same-split baselines and full-485 published leaders. On the 450/35/15 split, L\_RST Target-Ent.\ 0.80 (30ep, 3-seed mean: """ + f"{rh_b80['eval15_mean']['psnr']:.2f}~dB / {rh_b80['eval15_mean']['ssim']:.4f} / {rh_b80['eval15_mean']['lpips']:.4f}) edges single-seed 40ep Retinexformer~\\cite{{cai2023retinexformer}} ({rf40['eval15']['standard']['psnr']:.2f}~dB, margin $+0.18$~dB) and 40ep SNR-Net~\\cite{{xu2022snrnet}} (39.12M default, {sn40['eval15']['standard']['psnr']:.2f}~dB), while using $2.7\\times$ more GMACs than Retinexformer (42.75 vs.\\ 15.57 @$256^2$). Because the 40ep baselines are single seeds designed for longer schedules, this comparison is not convergence-matched. Against full-485 leaders, L\\_RST trails Retinexformer ({rf_off['psnr']:.2f}~dB) by 4.63~dB and CWNet~\\cite{{zhang2025cwnet}} (23.60~dB) by 3.08~dB." + r"""

\textit{HybridMIRNet Underperformance \& Dataset Caveat.} Notably, the 32.56M \textbf{HybridMIRNet} run (20ep, s42) scores \textbf{19.74~dB} on \textit{eval15}---0.60~dB \textit{behind} the 1.61M 40ep Retinexformer (20.34~dB) and 0.78~dB behind L\_RST (20.52~dB), reflecting its short 20-epoch budget and smaller batch/LR. Separately, Table~\ref{tab:dhash} shows why perceptual hashing matters alongside MD5: standard \textit{LOL-v1 eval15} contains 12/15 near-duplicate burst frames (SSIM 0.89--0.994) of \textit{our485}, and 91/100 \textit{LOL-v2 Real} test GTs match \textit{our485} at dHash=0. Future benchmarks should prefer the clean internal \textit{LOL-v2} splits (0/100 dHash${\le}5$) or real-noisy datasets. A 3-seed prolonged-training \textit{LOL-v2 Synthetic} run (omitted here because unbounded $w_{\mathrm{gdiv}}{=}0.005$ saturated $98.9\%$ of pixels) is documented in the supplementary material.

\begin{table*}[t]\centering
\caption{Uniform Final-Epoch (Epoch~30) 15-Run Control on L\_RST (5 Arms $\times$ 3 Seeds, $128{\times}128$, LOL 450/35/15)}\label{tab:btgd}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 3 seeds; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ [range] & $H_\mu$ & $\max{>}0.95$ & $ws$ std\\\midrule
""" + "\n".join(t3_rows) + r"""\bottomrule
\multicolumn{7}{p{0.96\textwidth}}{\textit{Notes:} All 15 runs evaluated at exact final Epoch~30. Shared loss: L1 + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$, $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$ (\textit{val35} $L_{\mathrm{std}}{=}0.065$). Unbounded ($w_{\mathrm{gdiv}}{=}0.05$) vs.\ Target-Entropy (0.08) weights are unmatched; see Section~VI. Clean PSNR spans 0.17~dB (\textit{val35}) and 0.09~dB (\textit{eval15}) across all 5 arms.}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{phase2_diag_btgd.png}
  \caption{(a) Illumination map $L(x)$ spatial-pixel distribution on \textit{val35} (40ep HybridMIRNet without vs.\ with $\mathcal{L}_{\mathrm{isup}}/\mathcal{L}_{\mathrm{iaux}}$: std $0.0098{\to}0.0468$). (b) L\_RST spatial gate maps (R=Raw, G=Backbone, B=Illum, \textit{eval15} \#780) and \textit{val35} entropy histograms (s42 best-\textit{val35} snapshot: $H{=}0.796$ vs.\ final Ep30 $H{=}0.795$).}\label{fig:diag}
\end{figure*}

\subsection{Gate Saturation \& Illumination Probe (Epoch~30)}
Table~\ref{tab:btgd} and Figs.~\ref{fig:diag}--\ref{fig:htcurve} evaluate the target-entropy penalty across 15 runs (5 arms $\times$ 3 seeds) at uniform Epoch~30. Every seed of Unbounded ($w_{\mathrm{gdiv}}{=}0.05$) collapses to near-binary switching (\textbf{$H{=}$""" + hr("Unbounded") + r"""}, $\max{>}0.95{=}$""" + sr("Unbounded") + r"""), lowering mean SSIM ($-0.0067$ \textit{val35}, $-0.0058$ \textit{eval15}) and raising LPIPS ($+0.0090/+0.0070$) relative to No gate loss. Leaving gates unregularized keeps them flat (\textbf{$H{=}$""" + hr("IsupOnly") + r"""}, $0.00\%$ sat, $ws$ std $0.016$).

Target-Entropy tracks $H_t$ accurately (0.55: \textbf{""" + hr("Bounded055") + r"""}; 0.80: \textbf{""" + hr("Bounded080") + r"""}, $H_\mu{=}1.098$). Observed \textit{val35} histograms (Table~\ref{tab:bins}(a)) show Target-Ent.\ 0.55 places $16.6\%$ of pixels at $H{<}0.05$ and $24.2\%$ below $H{=}0.23$; Target-Ent.\ 0.80 eliminates near-one-hot pixels ($0.00\%$); and Per-Px~0.55 concentrates $98.0\%$ inside $[0.23,0.80)$ at $-0.11$~dB clean \textit{val35} PSNR. Clean PSNR spans 0.17~dB (\textit{val35}) and 0.09~dB (\textit{eval15}) across all five arms.

\textit{Illumination Supervision Probe (Table~\ref{tab:bins}(b)).} Supervising $L$ against a non-flat target necessarily increases $L_{\mathrm{std}}$ (spatial std across \textit{val35} pixels: $0.0004{\to}0.0681$ in 20ep L\_RST, vs.\ $0.0098{\to}0.0468$ per-image mean std in 40ep HybridMIRNet, Fig.~\ref{fig:diag}(a)). In the single-seed 20ep probe (s42), illumination supervision raises PSNR ($+0.26$~dB) and lowers LPIPS ($-0.0128$) while slightly lowering SSIM ($-0.0009$).

\begin{table}[t]\centering
\caption{(a) Ep30 \textit{val35} Entropy Bins \& (b) 20ep Single-Term Probe}\label{tab:bins}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 8.4M px/s) & $H{<}.05$ & $H{<}.23$ & $[.23,.55)$ & $[.55,.80)$ & $[.80,1)$ & ${\ge}1.0$\\\midrule
""" + "\n".join(t4a_rows) + r"""\bottomrule
\end{tabular}\\[3pt]
\begin{tabular}{lcccc}\toprule
20ep L\_RST Single-Term (s42) & \textit{val35} P / S / L & $L_{\mathrm{std}}$ & $H$ (nats) & $\max{>}.95$\\\midrule
""" + "\n".join(t4b_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} Exact gate weight in rows 4--5: $w_{\mathrm{gdiv}}{=}0.01$ (lower than $w_{\mathrm{gdiv}}{=}0.05$ in Table~\ref{tab:btgd}, explaining $H{=}0.850/1.095$ vs.\ $0.034$). $L_{\mathrm{std}}$ is spatial pixel std aggregated across \textit{val35} (20ep L\_RST).}
\end{table}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{btgd_ht_curve_v4.png}
  \caption{Uniform Epoch-30 target-entropy control on L\_RST (3 seeds). Unbounded ($w{=}0.05$) and No gate loss ($w{=}0.00$) have no target $H_t$ and appear as horizontal reference lines.}\label{fig:htcurve}
\end{figure*}

\begin{table*}[t]\centering
\caption{L\_RST (Epoch~30) Additive Gaussian Noise on Untouched \textit{eval15} Only ($n{=}15$; 20-Test Holm--Bonferroni)}\label{tab:noise}\scriptsize
\begin{tabular}{lccccc}\toprule
$\sigma$ & Target-Ent.\ 0.80 (P/S) & vs.\ Unbnd.\ $\Delta P$ (wins, $p_H$) & vs.\ Unbnd.\ $\Delta S$ (wins, $p_H$) & vs.\ No-loss $\Delta P$ (wins, $p_H$) & vs.\ No-loss $\Delta S$ (wins, $p_H$)\\\midrule
""" + "\n".join(t5_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Image-level two-sided Wilcoxon tests across 3-seed image means (pooled $n{=}50$ removed per review; NOT seed-level tests). Positive $\Delta$ favors Target-Ent.\ 0.80; negative $\Delta$ ($\sigma{=}0.01$ SSIM) favors No gate loss.}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_multinoise_delta_v4.png}
  \caption{Non-overlapping $\Delta$ plots on untouched \textit{eval15} (L\_RST, Epoch~30, 3 seeds): Target-Ent.\ 0.80 minus Unbounded (red) and minus No gate loss (blue). Asterisks ($^*$) denote image-level Holm--Bonferroni $p_H{<}0.05$ (20-test family).}\label{fig:delta}
\end{figure*}

\subsection{Additive Gaussian Noise on Untouched \textit{eval15}}
Table~\ref{tab:noise} and Fig.~\ref{fig:delta} evaluate \textbf{untouched \textit{eval15} ($n{=}15$)} across five Gaussian levels $\sigma{\in}\{0.01..0.08\}$. Out of 20 image-level Holm--Bonferroni tests, """ + f"{eb+er}" + r"""/20 reach $p_H{<}0.05$: \textbf{""" + f"{eb}" + r""" favor Target-Ent.\ 0.80} ($\sigma{=}0.05/0.08$ PSNR \& SSIM vs.\ both references, plus $\sigma{=}0.01$--$0.03$ SSIM vs.\ Unbounded) and \textbf{""" + f"{er}" + r""" favors No gate loss} ($\sigma{=}0.01$ SSIM: $-0.0074$, 0/15, $p_H{=}1.22{\times}10^{-3}$). Note that absolute PSNR drops to 12.4--14.1~dB at $\sigma{=}0.05$--$0.08$, reflecting zero noise augmentation during training; noise-augmented training and real noisy benchmarks remain essential next steps.

\textit{Small Gains Relative to Seed Variation.} At $\sigma{=}0.05$, Target-Ent.\ 0.80 improves over No gate loss by $+0.251$~dB ($p_H{=}0.048$, 14/15 images), which is \textit{smaller} than No gate loss's own 3-seed std ($\pm 0.36$~dB; overlapping seeds [13.92--14.33] vs.\ [13.46--14.13]~dB). With only 3 seeds, variance ratios are unreliable and are not claimed.

\begin{table}[t]\centering
\caption{All-5-Arm \textit{eval15} Snapshot at $\sigma{=}0.05$ (L\_RST Ep30, 3 Seeds)}\label{tab:s05}\scriptsize
\begin{tabular}{lccc}\toprule
Arm (Ep30, 3 seeds; sat\%) & PSNR$\pm$std & SSIM / LPIPS / $\Delta E$ & Seeds [s42,s123,s456]\\\midrule
""" + "\n".join(t6_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} Target-Ent.\ 0.55 edges 0.80 on mean PSNR (14.15 vs.\ 14.12~dB) and LPIPS (1.042 vs.\ 1.044) with wider seed spread ($\pm 0.53$ vs.\ $\pm 0.21$~dB) and $24.2\%$ saturation. Per-Px~0.55 removes saturation ($0.03\%$) but drops to $13.80{\pm}0.48$~dB.}
\end{table}

\textit{Interpretation.} Target-Ent.\ 0.80 gives a consistent low-saturation balance at $\sigma{=}0.05$--$0.08$ across the tested targets, though it does not beat Target-Ent.\ 0.55 on peak single-seed PSNR (14.74~dB, s123) and loses to No gate loss at $\sigma{=}0.01$ SSIM.

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M Clean Splits \& Gate Statistics (Epoch~20, s42; \textit{val35} $L_{\mathrm{std}}{=}0.064$)}\label{tab:hmirclean}\scriptsize
\begin{tabular}{lcccccc}\toprule
HybridMIRNet (Ep20, s42; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ (/1.099) & $H_\mu$ & $\max{>}0.95$ (v/e) & $ws$ std\\\midrule
""" + "\n".join(t7_rows) + r"""\bottomrule\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M Additive Gaussian Noise on Untouched \textit{eval15} (All 3 Metrics \& Both Directions; 24-Test Holm)}\label{tab:hmirnoise}\scriptsize
\begin{tabular}{lccccc}\toprule
$\sigma$ (\textit{eval15}) & No gate loss (P/S/L) & Unbounded (P/S/L) & Target-Ent.\ 0.80 (P/S/L) & T0.80 vs.\ Unbnd.\ ($\Delta P/\Delta S/\Delta L$) & T0.80 vs.\ No-loss ($\Delta P/\Delta S/\Delta L$)\\\midrule
""" + "\n".join(t8_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} $^*p_H{<}0.05$ (two-sided image-level Wilcoxon, 24-test Holm family). $\Delta{=}\mathrm{T0.80}{-}\mathrm{Ref.}$ (for LPIPS, negative $\Delta$ favors T0.80). All 3 metrics \& both directions shown; pooled $n{=}50$ removed.}
\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{Realistic Poisson-Gaussian Noise on Untouched \textit{eval15} (All 3 Metrics \& Both Directions; 18-Test Holm per Model)}\label{tab:pg}\scriptsize
\begin{tabular}{lccccc}\toprule
Model / PG (\textit{eval15}) & No gate loss (P/S/L) & Unbounded (P/S/L) & Target-Ent.\ 0.80 (P/S/L) & T0.80 vs.\ Unbnd.\ ($\Delta P/\Delta S/\Delta L$) & T0.80 vs.\ No-loss ($\Delta P/\Delta S/\Delta L$)\\\midrule
""" + "\n".join(t9_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Low: $(a{=}.002,b{=}.008)$; Med: $(.008,.015)$; High: $(.020,.025)$. $^*p_H{<}0.05$ (18-test Holm per model). PG-Med \& PG-High reported separately; PG-Low shows no reversal on HybridMIRNet (19.35 vs.\ 19.40~dB, ns). L\_RST PG-High 3-seed stds: No-loss $\pm 0.56$, Unbnd $\pm 0.30$, Target-Ent.\ 0.55 $\pm 0.42$ (15.28~dB), Target-Ent.\ 0.80 $\pm 0.03$ (15.07~dB), Per-Px 0.55 $\pm 0.41$ (14.92~dB).}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_pg_noise_v4.png}
  \caption{Realistic Poisson-Gaussian (shot + read) sensor noise on untouched \textit{eval15}: (a) L\_RST (3-seed mean $\pm$ std) and (b) HybridMIRNet (s42).}\label{fig:pg}
\end{figure*}

\subsection{HybridMIRNet \& Realistic Poisson-Gaussian Noise}
Tables~\ref{tab:hmirclean}--\ref{tab:hmirnoise} report HybridMIRNet (32.56M, Ep20, s42) with \textbf{all three metrics and both pairwise directions}. Unbounded collapses $87.31\%$ (\textit{val35}) / $88.59\%$ (\textit{eval15}) of pixels; Target-Ent.\ 0.80 cuts saturation to $0.23\% / 0.07\%$. On clean \textit{val35}, No gate loss edges Target-Ent.\ 0.80 on SSIM/LPIPS (0.8464/0.2095 vs.\ 0.8448/0.2168). At $\sigma{=}0.01$, Target-Ent.\ 0.80 gains $+0.25$~dB PSNR over No gate loss (ns) while slightly trailing SSIM/LPIPS (ns). At $\sigma{=}0.03$--$0.05$, \textbf{Unbounded outperforms Target-Ent.\ 0.80 on all three metrics} ($\sigma{=}0.05$: $+0.49$~dB PSNR, $+0.023$ SSIM$^*$, $-0.081$ LPIPS$^*$).

\textit{Poisson-Gaussian Split (Table~\ref{tab:pg} \& Fig.~\ref{fig:pg}).} Under heteroscedastic shot+read noise $y{=}\mathrm{clip}(\mathrm{Poisson}(x/a){\cdot}a{+}\mathcal{N}(0,b^2),0,1)$: on \textbf{L\_RST} (3 seeds), Target-Ent.\ 0.80 beats Unbounded on SSIM/LPIPS at all three regimes (PG-High: $15.07{\pm}0.03$ vs.\ $14.66{\pm}0.30$~dB, $p_H{=}0.014^*$), while Target-Ent.\ 0.55 reaches $15.28{\pm}0.42$~dB. On \textbf{HybridMIRNet} (s42), \textbf{PG-Low shows no reversal} (19.35 vs.\ 19.40~dB, ns); \textbf{PG-Med} reverses modestly ($-0.25$~dB PSNR ns, $-0.012$ SSIM$^*$, $+0.021$ LPIPS$^*$); and \textbf{PG-High} reverses strongly ($-0.52$~dB PSNR ns, $-0.022$ SSIM$^*$, $+0.058$ LPIPS$^*$). Because capacity, epochs, LR, batch, and seed count differ between L\_RST and HybridMIRNet, this contrast cannot yet be attributed purely to Transformer vs.\ CNN architecture.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_skip_intv_3seed_v4.png}
  \caption{Skip-ablated forced-gate intervention on \textit{eval15} at $\sigma{=}0.05$: (a) HybridMIRNet (s42) and (b) L\_RST (all 3 seeds, mean $\pm$ std). Zeroing $I_m$ ($\Delta I$ Only) collapses every model to 6.6--6.9~dB because Stage-4 residual $\Delta I$ is trained atop $I_m$. On L\_RST (3 seeds), Target-Ent.\ 0.80 beats Unbounded under Learned (14.12 vs.\ 13.63), Uniform (14.00 vs.\ 13.39), and Raw (13.96 vs.\ 12.76).}\label{fig:intv}
\end{figure*}

\begin{table*}[t]\centering
\caption{Skip-Ablated Forced-Gate Intervention (\textit{eval15}, $\sigma{=}0.05$ PSNR [dB]; All 3 Seeds for L\_RST)}\label{tab:intv}\scriptsize
\begin{tabular}{lccccccc}\toprule
Model / Arm (\textit{eval15}, $\sigma{=}0.05$) & Learned & $I_m$ Only ($\Delta I{=}0$) & Uniform & Raw (1,0,0) & Back.\ (0,1,0) & Illum.\ (0,0,1) & $\Delta I$ Only ($I_m{=}0$)\\\midrule
""" + "\n".join(t10_rows) + r"""\bottomrule
\multicolumn{8}{p{0.96\textwidth}}{\textit{Notes:} Removing $I_m$ breaks residual scaling (all arms 6.38--7.29~dB across forced gates), so forced-gate tests do not isolate branches in this architecture. On HybridMIRNet, $I_m$ alone ($\Delta I{=}0$) already reaches 16.47~dB under Unbounded vs.\ 15.37 (Target-Ent.\ 0.80) and 15.03 (No gate loss).}
\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{15-Epoch Three-Seed Architectural Controls (Initial Recipe, No Gate/Illum.\ Reg.; Holm--Bonferroni)}\label{tab:archabl}\scriptsize
\begin{tabular}{lcccc}\toprule
Architecture Control (15ep @ 128, 3 seeds) & \textit{val35} (P / S / L) & \textit{eval15} (P / S / L) & Seed Spread & vs.\ Full Hybrid (\textit{val35} LPIPS $p_H$)\\\midrule
Backbone only (single stream) & 20.96 / 0.832 / 0.275 & 19.26 / 0.780 / 0.288 & --- & $8.15{\times}10^{-10*}$ (34/35)\\
Sequential (no adaptive fusion) & 20.37 / 0.822 / 0.250 & 19.18 / 0.781 / 0.261 & 2.19 dB range & unstable baseline\\
\textbf{Full Hybrid (3-branch AFF)} & \textbf{20.99 / 0.836 / 0.225} & \textbf{19.23 / 0.789 / 0.244} & --- & --- (reference)\\
Curve-free + AFF & 21.23 / 0.837 / 0.234 & 19.30 / 0.788 / 0.249 & $\pm 0.14$ dB std & $1.27{\times}10^{-3*}$ (26/35)\\
Uniform 1/3 avg.\ fusion & 20.16 / 0.829 / 0.230 & 18.60 / 0.784 / 0.251 & $\pm 0.56$ dB std & $1.64{\times}10^{-4*}$ (29/35)\\
$1{\times}1$ concat fusion & 19.95 / 0.826 / 0.237 & 18.70 / 0.783 / 0.255 & $\pm 0.64$ dB std & $1.15{\times}10^{-8*}$ (34/35)\\\bottomrule
\multicolumn{5}{p{0.96\textwidth}}{\textit{Notes:} Full Hybrid vs.\ Backbone-only: $+0.04$~dB \textit{val35} PSNR ($p_H{=}0.942$, ns) and $-0.03$~dB \textit{eval15} PSNR; beats Uniform 1/3 and $1{\times}1$ concat on \textit{val35} PSNR by $+0.83/+1.04$~dB ($p_H{\le}1.04{\times}10^{-4*}$). Curve-free achieves higher PSNR on both splits (21.23/19.30~dB).}
\end{tabular}\end{table*}

\subsection{Skip-Ablated Intervention \& Architectural Controls}
Because Stage~4 computes $\hat{I}{=}\mathrm{clamp}(I_m{+}\Delta I,0,1)$, forcing $W_s{=}\mathrm{Raw}$ (1,0,0) does \textit{not} block backbone output $I_m$. Table~\ref{tab:intv} and Fig.~\ref{fig:intv} test both $I_m$-only ($\Delta I{=}0$) and $\Delta I$-only ($I_m{=}0$) across \textbf{all three L\_RST seeds} and HybridMIRNet (s42) at $\sigma{=}0.05$. \textbf{Key finding 1 (skip dominates):} Removing $I_m$ drops every model to \textbf{6.6--6.9~dB} regardless of gate choice, so forced-gate tests in this residual architecture cannot isolate branches; retraining without the $I_m$ skip is required for causal isolation.

\textit{Key Finding 2 (Backbone Output) \& Table~\ref{tab:archabl} Controls.} On \textbf{HybridMIRNet} (s42), $I_m$ alone ($\Delta I{=}0$) already reaches \textbf{16.47~dB} under Unbounded versus 15.37 (Target-Ent.\ 0.80) and 15.03 (No gate loss)---accounting for most of the 16.63 vs.\ 16.24~dB gap under forced uniform gates. On \textbf{L\_RST} (3 seeds), $I_m$ alone is nearly identical across arms (12.12--12.15~dB), and single-branch spreads are \textit{not} monotonic (No gate loss: 1.36~dB; Target-Ent.\ 0.80: 0.86~dB; Unbounded: 1.00~dB), with Target-Ent.\ 0.80 leading Unbounded under Learned, Uniform, and Raw. Finally, Table~\ref{tab:archabl} shows Full Hybrid ties Backbone-only on PSNR ($+0.04$~dB \textit{val35}, ns; $-0.03$~dB \textit{eval15}) and trails Curve-free on PSNR (20.99 vs.\ 21.23), while lowering \textit{val35} LPIPS ($0.275{\to}0.225$, $p_H{=}8.15{\times}10^{-10*}$) and beating Uniform/Concat fusion ($+0.83/+1.04$~dB \textit{val35}).

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig08_gate_visuals_v4.png}
  \caption{Enhanced outputs and RGB spatial gate maps (R=Raw, G=Backbone, B=Illumination) on LOL-v1 \textit{eval15} (\#146, \#780; L\_RST, s42, Ep30): No gate loss stays flat/uniform ($H{\approx}1.09$~nats), Unbounded collapses into primary-color one-hot regions ($H{=}0.016$--$0.036$), and Target-Ent.\ 0.80 produces smooth spatial blending ($H{=}0.715$--$0.870$). Note No gate loss achieves higher PSNR/SSIM on \#780.}\label{fig:qual}
\end{figure*}

\section{Discussion and Limitations}
\textbf{Summary \& Missing Controls.} Target-entropy regularization ($H_t{=}0.80$) eliminates near-one-hot saturation ($94.0\%{\to}0.00\%$ on L\_RST; $87.3\%{\to}0.23\%$ on HybridMIRNet) and produces smooth spatial blending (Fig.~\ref{fig:qual}). However, it does not consistently beat leaving gates unregularized ($0\%$ saturation) on clean or mild-noise inputs, and it loses to Unbounded under strong noise on HybridMIRNet. Key limitations requiring additional compute: (1)~\textit{Unmatched weights \& missing controls:} Unbounded ($w_{\mathrm{gdiv}}{=}0.05$) vs.\ Target-Ent.\ (0.08) needs a matched grid across $\{0.01,0.05,0.08\}$, marginal-balance-only, softmax temperature, entropy-maximization, and branch-dropout (ModDrop-style~\cite{neverova2016moddrop}) arms. (2)~\textit{Model-vs.-backbone confound:} L\_RST and HybridMIRNet differ in capacity, epochs (30 vs.\ 20), LR, batch, and seed count (3 vs.\ 1); 3-seed matched recipes are needed before claiming architecture dependence. (3)~\textit{Statistical power:} 3 seeds yield noisy variance estimates; 5+ seeds with CIs are needed. (4)~\textit{Skip-free retraining:} isolating branches causally requires retraining without Stage-4's $I_m$ skip. (5)~\textit{Real noise \& clean splits:} noise-augmented training, converged baselines, real noisy datasets (SID/LSRW), and clean internal \textit{LOL-v2} splits (Table~\ref{tab:dhash}) are needed. (6)~\textit{Architectural controls:} Table~\ref{tab:archabl} uses a 15-epoch initial recipe without gate/illumination regularization; rerunning with the final recipe is needed to justify curves and the full fusion block.

\section{Conclusion}
A negative mutual-information regularizer pushes multi-stream fusion gates toward near-one-hot saturation, whereas a target-entropy penalty ($H_t{=}0.80$) removes saturation without matching the unregularized baseline uniformly on clean or mild-noise inputs. On L\_RST (3 seeds), the penalty improves image-level scores over Unbounded under strong synthetic Gaussian and Poisson-Gaussian noise, with modest margins over No gate loss relative to seed variation. On HybridMIRNet (single seed), Unbounded performs better under heavy noise, with most of the gap already present in backbone output $I_m$ prior to Stage-3 fusion. Matched weight sweeps, branch-dropout controls, skip-free retraining, and real-noisy benchmarks are required to determine when gate regularization provides net practical benefit.

\section*{Acknowledgment \& AI Tool Disclosure}
\ifblind
\textbf{Use of AI Tools.} \textit{Google Gemini / Antigravity} assisted with prose editing, PDF/\LaTeX{} formatting, and evaluation/plotting scripts. \textit{Anthropic Claude} provided simulated peer-review critique of earlier drafts. All code, equations, runs, and claims were verified by the authors.
\else
\textbf{Acknowledgment.} Compute was provided by CSE Dept., IIIT Sonepat, India. \textbf{Use of AI Tools.} \textit{Google Gemini / Antigravity} assisted with prose editing, PDF/\LaTeX{} formatting, and evaluation/plotting scripts. \textit{Anthropic Claude} provided simulated peer-review critique of earlier drafts. All code, equations, runs, and claims were verified by the authors.
\fi

\bibliographystyle{IEEEtran}
\bibliography{references}
\end{document}
"""

with open("paper/main_final.tex", "w", encoding="utf-8") as f:
    f.write(tex)

with open("paper/compile_notes_final.txt", "w", encoding="utf-8") as f:
    f.write("""Overleaf / IEEEtran Compilation Notes — v4 Paper_FINAL_IEEE
==========================================================
1. Upload to Overleaf (pdfLaTeX):
   - paper/main_final.tex
   - paper/references.bib  (26 verified citations [1..26])
   - paper_figures/focused/fig01_arch_simple.png
   - paper_figures/focused/fig_cross_arch_v4.png
   - Results/phase2_diag_btgd.png
   - paper_figures/focused/btgd_ht_curve_v4.png
   - paper_figures/focused/fig_multinoise_delta_v4.png
   - paper_figures/focused/fig_pg_noise_v4.png
   - paper_figures/focused/fig_skip_intv_3seed_v4.png
   - paper_figures/focused/fig08_gate_visuals_v4.png
2. Toggle line 5: \\blindtrue (double-blind review) / \\blindfalse (camera-ready).
3. Double-blind check: remove GitHub URL/names/institution before submission (handled by \\blindtrue).
""")
print("Synced v4 paper/main_final.tex and paper/compile_notes_final.txt!")
