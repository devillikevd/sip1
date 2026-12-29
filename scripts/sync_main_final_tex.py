"""Generate synced Overleaf-ready 8-page paper/main_final.tex & paper/compile_notes_final.txt.

Mirrors Paper_FINAL_IEEE.pdf dynamically from verified JSONs:
- 8 figures, 11 tables (I-XI), 22 BibTeX citations in strict [1..22] order.
- Complete Proposition 1 + IVT existence proof, code-exact loss, uniform Ep30/Ep20.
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
hm_n50 = load_j("Results/hmir_32m_noise_n50_wilcoxon.json")
syn = load_j("Results/lolv2syn_multiseed_1x_audit.json")
se = load_j("Results/lolv2syn_3seed_soup_ensemble.json")
mtta = load_j("Results/matched_tta_comparison.json")
sab = load_j("Results/lrst_lolv2syn_btgd_ab.json")
mn_old = load_j("Results/btgd_multinoise_n50_wilcoxon.json")
gb = load_j("Results/gate_bimodal_entropy_bins.json")
cf = load_j("Results/cf_ablation_and_saturation.json")["cf_single_term_ablation_lrst_20ep"]

cl, e15n, n50n, hme15 = ep["lrst_ep30_clean"], ep["lrst_ep30_eval15_noise"], ep["lrst_ep30_n50_noise"], ep["hmir_eval15_noise"]

hr = lambda a: f"{min(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}--{max(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}"
sr = lambda a: f"{min(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}--{max(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}\\%"
fp = lambda p: f"${f'{p:.2e}'.split('e')[0]}\\times 10^{{{int(f'{p:.2e}'.split('e')[1])}}}$" if p < 1e-2 else f"{p:.3f}"

s_l, n_s = syn["models_1x"], syn["n_seeds"]
ema_p = float(np.mean([s_l[k]["standard"]["psnr"] for k in syn["seeds"]]))
ema_ps = float(np.std([s_l[k]["standard"]["psnr"] for k in syn["seeds"]], ddof=1))
ema_s = float(np.mean([s_l[k]["standard"]["ssim"] for k in syn["seeds"]]))
ema_lp = float(np.mean([s_l[k]["standard"]["lpips"] for k in syn["seeds"]]))
ema_gp = float(np.mean([s_l[k]["gt_mean"]["psnr"] for k in syn["seeds"]]))
ema_gs = float(np.mean([s_l[k]["gt_mean"]["ssim"] for k in syn["seeds"]]))
rf8 = mtta["lolv2_syn"]["Retinexformer_LOLv2Syn_Off"]["8x"]
tt = {t["test"]: t for t in syn["wilcoxon_holm_ema_vs_rf"]}
kp = next(v for k, v in tt.items() if "std psnr" in k)
ks = next(v for k, v in tt.items() if "std ssim" in k)
kl = next(v for k, v in tt.items() if "std lpips" in k)
kde = next(v for k, v in tt.items() if "std de76" in k)
kgp = next(v for k, v in tt.items() if "gt psnr" in k)
kgs = next(v for k, v in tt.items() if "gt ssim" in k)

eb = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
er = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)
nb = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
nr = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)

# Table III: L_RST Ep30 clean
t3_rows = []
for ak, al in [("IsupOnly", "IsupOnly (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "$\\mathcal{L}_{\\mathrm{btgd}}$ 0.55 (0.08)"), ("Bounded080", "\\textbf{$\\mathcal{L}_{\\mathrm{btgd}}$ 0.80 (0.08)}"), ("PerPixel055", "\\textbf{$\\mathcal{L}_{\\mathrm{btgd,px}}$ 0.55 (0.08)}")]:
    mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
    t3_rows.append(f"{al} & {mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f} & {me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f} & {mv['pixel_ent']:.3f} [{hr(ak)}] & {mv['mean_branch_ent']:.3f} & {mv['pct_max_gt_095']:.2f}\\% & {mv['ws_std_mean']:.3f} \\\\")

# Table IV(a): Ep30 entropy bins
ep30b = gb["lrst_val35_3seed_ep30"]
t4a_rows = []
for bk, bl in [("IsupOnly", "IsupOnly"), ("Unbounded", "Unbounded"), ("Mean055", "Mean 0.55"), ("Mean080", "Mean 0.80"), ("PerPixel055", "Per-Px 0.55")]:
    b = ep30b[bk]
    t4a_rows.append(f"{bl} & {b['pct_H_lt_005']:.1f}\\% & {b['pct_H_lt_023']:.1f}\\% & {b['pct_H_023_055']:.1f}\\% & {b['pct_H_055_080']:.1f}\\% & {b['pct_H_080_100']:.1f}\\% & {b['pct_H_ge_100']:.1f}\\% \\\\")

# Table IV(b): 20ep single-term ablations
t4b_rows = []
for ck, cl_lbl in [("CF_0_Base", "CF-0: Base (none)"), ("CF_1_IsupOnly", "CF-1: $+\\mathcal{L}_{\\mathrm{isup}}{+}\\mathcal{L}_{\\mathrm{iaux}}$"), ("CF_2_SNR_AttnOnly", "CF-2: +SNR attn only"), ("CF_3_GDivOnly", "CF-3: $+\\mathcal{L}_{\\mathrm{gdiv}}$ only$^*$"), ("CF_4_Full", "CF-4: All terms$^*$")]:
    cv = cf[ck]
    t4b_rows.append(f"{cl_lbl} & {cv['psnr']:.2f} / {cv['ssim']:.4f} / {cv['lpips']:.4f} & {cv['L_std']:.4f} & {cv['pixel_ent']:.3f} & {cv['pct_max_gt_095']:.1f}\\% \\\\")

# Table V: L_RST noise Holm-Bonferroni
wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
wt50 = {t["test"]: t for t in n50n["wilcoxon_holm_20"]}
t5_rows = []
for ref, rl in (("Unbounded", "Unbnd."), ("IsupOnly", "Isup.")):
    for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
        ep_, es_ = wt15[f"B080 vs {ref} s={sv} PSNR"], wt15[f"B080 vs {ref} s={sv} SSIM"]
        np_, ns_ = wt50[f"B080 vs {ref} s={sv} PSNR"], wt50[f"B080 vs {ref} s={sv} SSIM"]
        bm_p, bm_s = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"], e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
        fl = lambda x: "*" if x["sig_005"] else " ns"
        t5_rows.append(f"$\\sigma{{=}}{sv}$ {rl} & {bm_p:.2f} / {bm_s:.3f} & {ep_['diff']:+.3f} ({fp(ep_['p_holm'])}{fl(ep_)}) & {es_['diff']:+.4f} ({fp(es_['p_holm'])}{fl(es_)}) & {np_['diff']:+.3f} ({np_['wins']}, {fp(np_['p_holm'])}{fl(np_)}) & {ns_['diff']:+.4f} ({ns_['wins']}, {fp(ns_['p_holm'])}{fl(ns_)}) \\\\")

# Table VI: All-5-arm sigma=0.05
t6_rows = []
for ak, al in [("IsupOnly", "IsupOnly (0.0\\%)"), ("Unbounded", "Unbnd. (94.0\\%)"), ("Bounded055", "Mean 0.55 (24.2\\%)"), ("Bounded080", "\\textbf{Mean 0.80 (0.0\\%)}"), ("PerPixel055", "Per-Px 0.55 (0.03\\%)")]:
    de = e15n["summary"][ak]["0.05"]
    dn = n50n["summary"][ak]["0.05"]
    t6_rows.append(f"{al} & {de['psnr']['mean']:.2f}$\\pm${de['psnr']['std']:.2f} & {de['ssim']['mean']:.4f}/{de['lpips']['mean']:.3f}/{de['de76']['mean']:.2f} & {dn['psnr']['mean']:.2f}$\\pm${dn['psnr']['std']:.2f} & {dn['ssim']['mean']:.4f}/{dn['lpips']['mean']:.3f} \\\\")

# Table VII: HMIR clean
t7_rows = []
for ak, al in [("HMIR_IsupOnly", "HMIR IsupOnly (0.00)"), ("HMIR_Unbounded", "HMIR Unbounded (0.05)"), ("HMIR_Bounded080", "\\textbf{HMIR $\\mathcal{L}_{\\mathrm{btgd}}$ 0.80 (0.08)}")]:
    rv, re_ = hmir[ak]["val35"], hmir[ak]["eval15"]
    t7_rows.append(f"{al} & {rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f} / {rv['de76']:.2f} & {re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f} / {re_['de76']:.2f} & {rv['pixel_ent']:.3f} & {rv['mean_branch_ent']:.3f} & {rv['pct_max_gt_095']:.2f}\\% / {re_['pct_max_gt_095']:.2f}\\% & {float(np.mean(rv['ws_std'])):.3f} \\\\")

# Table VIII: HMIR noise
ht50 = {t["test"]: t for t in hm_n50["wilcoxon_holm"]}
ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
t8_rows = []
for sp_lbl, sm, hd in [("n=50", hm_n50["summary"], ht50), ("e15", hme15["summary"], ht15)]:
    for sv in ("0.0", "0.01", "0.03", "0.05"):
        fm = lambda a: f"{sm[a][sv]['psnr']:.2f} / {sm[a][sv]['ssim']:.3f} / {sm[a][sv]['lpips']:.3f}"
        tu = hd[f"B080 vs HMIR_Unbounded s={sv} SSIM"]
        ti = hd[f"B080 vs HMIR_IsupOnly s={sv} " + ("PSNR" if sv in ("0.0", "0.01") else "SSIM")]
        ul = f"{'B$>$U' if tu['diff'] > 0 else 'U$>$B'} S ({fp(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"
        il = f"{'B$>$I' if ti['diff'] > 0 else 'I$>$B'} {'P' if sv in ('0.0', '0.01') else 'S'} ({fp(ti['p_holm'])}{'*' if ti['sig_005'] else ' ns'})"
        t8_rows.append(f"$\\sigma{{=}}{sv}$ ({sp_lbl}) & {fm('HMIR_IsupOnly')} & {fm('HMIR_Unbounded')} & {fm('HMIR_Bounded080')} & {ul} & {il} \\\\")

# Table IX: Branch-mass routing (Ep30 clean L_RST + s42 noise + HMIR s42)
lc, ln = gb["lrst_val35_3seed_ep30"], gb["lrst_s42_noise005_shift"]
hc, hn = gb["hmir_val35_s42"], gb["hmir_s42_noise005_shift"]
t9_rows = []
for lbl, c0, n5 in [
    ("L\\_RST IsupOnly", lc["IsupOnly"], ln["IsupOnly"]),
    ("L\\_RST Unbnd.", lc["Unbounded"], ln["Unbounded"]),
    ("L\\_RST B080", lc["Mean080"], ln["Mean080"]),
    ("HMIR IsupOnly", hc["HMIR_IsupOnly"], hn["HMIR_IsupOnly"]),
    ("\\textbf{HMIR Unbnd.}", hc["HMIR_Unbounded"], hn["HMIR_Unbounded"]),
    ("HMIR B080", hc["HMIR_Bounded080"], hn["HMIR_Bounded080"]),
]:
    wm0, wm5 = c0["ws_mean"], n5["ws_mean"]
    t9_rows.append(f"{lbl} & {wm0[0]:.2f}/{wm0[1]:.2f}/{wm0[2]:.2f} & {wm5[0]:.2f}/{wm5[1]:.2f}/{wm5[2]:.2f} & {wm5[1]-wm0[1]:+.3f} & {c0['pct_max_gt_095']:.1f}$\\to${n5['pct_max_gt_095']:.1f}\\% \\\\")

sa = mn_old["lolv2_syn_gate_audit"]
tex = r"""% Flagship 8-Page IEEE Conference Manuscript (Overleaf-ready)
% Mirrors Paper_FINAL_IEEE.pdf (8 figures, Tables I-XI, 22 citations in strict [1..22] order).
% Toggle double-blind review: \blindtrue (anonymous) / \blindfalse (camera-ready).
\newif\ifblind
\blindfalse

\documentclass[conference,a4paper]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\newtheorem{proposition}{Proposition}

\begin{document}
\title{Diagnosing and Fixing Illumination-Map and Fusion-Gate Collapse\\in Multi-Stream Low-Light Image Enhancement}
\ifblind
\author{\IEEEauthorblockN{Anonymous Authors}\IEEEauthorblockA{Double-blind review submission}}
\else
\author{\IEEEauthorblockN{Vyom Dubey, Vijendra, and Gautam}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering}, IIIT Sonepat, Haryana, India\\
dubeyvyom26@gmail.com \quad | \quad Code: \url{https://github.com/devillikevd/sip1}}}
\fi
\maketitle

\begin{abstract}
Multi-stream Retinex enhancement networks suffer two silent internal failure modes: auxiliary illumination maps collapse to flat scalars, and adaptive fusion gates stay nearly uniform or saturate into near-binary switches under unbounded negative mutual-information diversity penalties. We prove analytically that unbounded mutual-information gating places its unique global minimum at balanced one-hot gates (and establish optimum-manifold existence for bounded targets via the Intermediate Value Theorem). We evaluate bounded target-entropy regularization ($\mathcal{L}_{\mathrm{btgd}}$) with Retinex illumination supervision under uniform final-epoch rules across 15 matched three-seed runs on Restormer-hybrid \textit{L\_RST} (2.89M, Epoch~30) and 32.56M HybridMIRNet CNN (Epoch~20, s42). Illumination supervision expands spatial variance $4.8\times$, while $H_t{=}0.80$ drops saturation from $94.0\%{\to}0.00\%$ on \textit{L\_RST} and $87.3\%{\to}0.23\%$ on HybridMIRNet. At moderate-to-high noise ($\sigma{=}0.05$--$0.08$), $\mathcal{L}_{\mathrm{btgd}}$ improves over unbounded gating and \textit{IsupOnly} on \textit{L\_RST} under image-level Holm--Bonferroni tests (""" + f"{nb}" + r"""/20 favoring $\mathcal{L}_{\mathrm{btgd}}$ on $n{=}50$; """ + f"{eb}" + r"""/20 on untouched \textit{eval15}; \textit{IsupOnly} wins mild-noise $\sigma{=}0.01$--$0.02$ SSIM). On HybridMIRNet, \textit{IsupOnly} matches or edges clean SSIM/LPIPS and $\sigma{=}0.01$ metrics, while unbounded gating reverses at $\sigma{=}0.03$--$0.05$ via $1.79\times$ higher denoiser routing. As supporting backbone context on zero-leakage \textit{LOL-v2 Synthetic}, 3-seed \textit{L\_RST} beats official Retinexformer on 4/6 matched $1\times$ tests (""" + f"{ema_p:.2f}~dB / {ema_gp:.2f} GT-mean; 3-seed ensemble $8\\times$: {se['ens3_ema_8x']['std']['psnr']:.2f} / {se['ens3_ema_8x']['gt']['psnr']:.2f}~dB" + r""").
\end{abstract}

\begin{IEEEkeywords}
Low-light image enhancement, illumination supervision, gate regularization, entropy control, Retinex.
\end{IEEEkeywords}

\section{Introduction}
Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors~\cite{land1977retinex,guo2017lime} with deep restoration backbones~\cite{zamir2020mirnet,zamir2022restormer} to lift exposure while suppressing ISO noise. Because auxiliary branches are typically supervised only indirectly through the final reconstruction loss, two distinct internal failure modes remain hidden behind competitive benchmark PSNR.

First, learned illumination maps $L$ collapse to nearly constant scalars, depriving downstream gating and curve modulation of spatial structure. Second, our initial negative mutual-information gate diversity loss ($\mathcal{L}_{\mathrm{gdiv}}$) places its global minimum at balanced one-hot branch weights, biasing optimization toward hard binary switching. Even a small penalty ($w_{\mathrm{gdiv}}{=}0.005$) drives $98.9\%$ of pixels to near-one-hot saturation across three independent seeds after prolonged training.

Rather than bundling unrelated post-processing or detection pipelines, this study isolates both collapse pathologies under uniform final-epoch evaluation, MD5 leakage audits, and transparent reporting of mixed and negative outcomes. Our contributions are threefold:
\begin{itemize}
  \item \textbf{Proposition~1 (with existence proof):} We prove unbounded $\mathcal{L}_{\mathrm{gdiv}}$ attains its unique global minimum at $1/3$-balanced one-hot gates, prove optimum-manifold existence for $\mathcal{L}_{\mathrm{btgd}}$ and $\mathcal{L}_{\mathrm{btgd,px}}$ via the Intermediate Value Theorem, and derive the idealized $\{0,\ln 2\}$ estimate $1{-}H_t/\ln 2$.
  \item \textbf{Cross-architecture $\mathcal{L}_{\mathrm{btgd}}$ validation:} Under uniform final-epoch rules (Epoch~30 across 15 three-seed \textit{L\_RST} runs; Epoch~20 on 32.56M HybridMIRNet CNN), $H_t{=}0.80$ drops saturation from $94.0\%{\to}0.00\%$ and $87.3\%{\to}0.23\%$ respectively, matching exact 8.4M-pixel entropy bins.
  \item \textbf{Selection-free noise, mechanism \& SOTA context:} Separating untouched \textit{eval15} from pooled $n{=}50$, quantifying all five arms at $\sigma{=}0.05$, mapping the $\sigma{=}0.05$ denoiser-routing reversal ($1.79\times$ CNN mass), and benchmarking 3-seed \textit{L\_RST} ($1\times$, soup, ensemble) against 2022--2025 leaders (Section~V-A).
\end{itemize}

\section{Related Work}
\textit{Classical \& Paired Retinex Methods.} Retinex theory~\cite{land1977retinex} and LIME~\cite{guo2017lime} decompose illumination analytically, while RetinexNet~\cite{wei2018retinexnet}, KinD~\cite{zhang2019kind}, and URetinex-Net~\cite{wu2022uretinex} learn decomposition or unfolding networks. Zero-DCE~\cite{guo2020zerodce} and Zero-DCE++~\cite{li2022zerodcepp} regress pixel-wise quadratic curves efficiently without multi-scale spatial denoising.

\textit{Transformers, State-Space \& 2024--2025 Leaders.} MIRNet~\cite{zamir2020mirnet} and MIRNet-v2~\cite{zamir2023mirnetv2} fuse multi-resolution context via dual attention; Restormer~\cite{zamir2022restormer} captures global channel dependencies efficiently. Domain models pair physical priors with modern backbones: SNR-Net~\cite{xu2022snrnet}, Retinexformer~\cite{cai2023retinexformer}, and RetinexMamba~\cite{bai2024retinexmamba}. Recent 2024--2025 advances decouple color and intensity in HVI space (HVI-CIDNet~\cite{yan2025hvicidnet}), unify multi-task restoration efficiently (DarkIR~\cite{feijoo2025darkir}, 3.31M), apply causal wavelets (CWNet~\cite{zhang2025cwnet}), expand unpaired restoration (EnlightenGAN~\cite{jiang2021enlightengan}, GSAD~\cite{hou2023gsad}), or push \textit{LOL-v2 Synthetic} accuracy via lightweight YUV Transformers (LYT-Net~\cite{brateanu2025lytnet}), Kolmogorov-Arnold attention (KAN-T~\cite{brateanu2024kant}), generative codebook retrieval (GLARE~\cite{zhou2024glare}), and dual-path error compensation (DPEC~\cite{wang2025dpec}).

\textit{Positioning.} Prior work reports final PSNR/SSIM under heterogeneous schedules while rarely auditing whether auxiliary illumination maps or fusion gates collapse internally. Our study isolates those internal dynamics directly under reproducible multi-seed controls.

\section{Method and Collapse Analysis}
\subsection{Dual Multi-Stream Architectures}
Both networks share identical four-stage Retinex conditioning and adaptive three-branch fusion (Fig.~\ref{fig:arch}): \textbf{HybridMIRNet} (32,561,699 params; 32.21M Stage-2 MIRNet CNN~\cite{zamir2020mirnet}, 74.3K Stage~1) and \textbf{\textit{L\_RST}} (2,892,427 params, $11.3\times$ smaller; 2.69M Stage-2 three-scale Restormer U-Net~\cite{zamir2022restormer}, 44.4K Stage~1, $\mathrm{dim}{=}48$, blocks $(2,3,4)$, heads $(2,4,8)$). Given $I{\in}[0,1]^{3\times H\times W}$, Stage~1 estimates illumination $L$ and eight quadratic curves $\{A_k\}$, outputting conditioned image $I_{il}$ and 64-ch features $F_{il}$; Stage~2 restores $I_{il}$ to $(I_m,F_m)$; Stage~3 merges $(F_o,F_m,F_{il})$ via AFF softmax weights $W_s{\in}[0,1]^{3\times H\times W}$ ($\sum_b W_{s,b}{=}1$); Stage~4 adds bounded residual $\Delta I$ to $I_m$.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig01_arch_simple.png}
  \caption{Four-stage multi-stream architecture shared by HybridMIRNet (32.56M total; 32.21M Stage-2 CNN) and \textit{L\_RST} (2.89M total; 2.69M Stage-2 Restormer U-Net): Stage~1 estimates $L$ and 8 curves (D: 74.3K, 12.15~GMACs @ $600{\times}400$; \textit{L\_RST}: 44.4K); Stage~2 restores $I_{il}$; Stage~3 fuses raw, backbone, and illumination streams via SNR-guided AFF; Stage~4 predicts residual $\Delta I$.}\label{fig:arch}
\end{figure*}

\subsection{Illumination Supervision and SNR Gate Prior}
Without explicit supervision, Stage~1 collapses $L$ toward a near-constant scalar (\textit{val35} spatial std $0.0098$). We add self-consistent Retinex supervision and an auxiliary curve anchor:
\begin{align}
  \mathcal{L}_{\mathrm{isup}} &= \bigl\| L - \operatorname{clamp}\!\bigl(B_9(\max_c I)/(B_9(\max_c I_{\mathrm{gt}})+0.05),\,0.02,\,1\bigr) \bigr\|_1,\\
  \mathcal{L}_{\mathrm{iaux}} &= \| I_{il} - I_{\mathrm{gt}} \|_1, \qquad M_{\mathrm{snr}} = \frac{s}{s+1},
\end{align}
where $B_9$ is a $9{\times}9$ reflect box blur (target detached from gradients) and $s{=}B_5(Y)/(|Y{-}B_5(Y)|{+}10^{-3})$ feeds local SNR into AFF.

\subsection{Gate-Collapse Mechanism and Bounded Entropy Fix}
Our initial negative mutual-information diversity loss was $\mathcal{L}_{\mathrm{gdiv}}{=}\mathbb{E}_p[H(W_s|p)]{-}H(\mu_W)$, where $\mu_W$ is the spatial-batch mean branch vector and $H$ is Shannon entropy in nats ($W_s$ clamped to $[10^{-6},1]$). We replace it with bounded target-entropy $\mathcal{L}_{\mathrm{btgd}}$ and per-pixel probe $\mathcal{L}_{\mathrm{btgd,px}}$:
\begin{align}
  \mathcal{L}_{\mathrm{btgd}} &= \bigl(\mathbb{E}_p[H(W_s|p)] - H_t\bigr)^2 - H(\mu_W),\\
  \mathcal{L}_{\mathrm{btgd,px}} &= \mathbb{E}_p\bigl[(H(W_s|p) - H_t)^2\bigr] - H(\mu_W).
\end{align}

\begin{proposition}[One-Hot Optimum \& Manifold Existence]
For $K{=}3$ softmax branches: (i)~Unbounded $\mathcal{L}_{\mathrm{gdiv}}$ attains its unique global minimum $-\ln 3{\approx}-1.099$ strictly at $1/3$-balanced one-hot gates ($H{=}0$, $\mu_W{=}1/3$), below 2-way 50/50 ($-0.406$) and uniform ($0.000$), favoring binary switching. (ii)~Bounded $\mathcal{L}_{\mathrm{btgd}}$ attains $-\ln 3$ on $\mathbb{E}_p[H]{=}H_t$, $\mu_W{=}1/3$, raising one-hot above the optimum ($-0.796$ at $H_t{=}0.55$; $-0.459$ at $0.80$). (iii)~For an \textit{exact} $\{0,\ln 2\}$ bimodal mixture under mean-entropy $\mathcal{L}_{\mathrm{btgd}}$, $\alpha{=}1{-}H_t/\ln 2$ ($20.7\%$ at $0.55$). Continuous softmax pixels, $\max{>}0.95$ thresholds ($H{\le}0.23$~nats), and feasible $\{0,\ln 3\}$ mixtures deviate slightly. Per-pixel $\mathcal{L}_{\mathrm{btgd,px}}$ penalizes every pixel directly.
\end{proposition}
\begin{proof}
(i)~$H(W_s|p){\ge}0$ (eq.\ iff one-hot) and $H(\mu_W){\le}\ln 3$ (eq.\ iff $\mu_W{=}1/3$ by Gibbs' inequality), so $\mathcal{L}_{\mathrm{gdiv}}{\ge}-\ln 3$ uniquely at balanced one-hot gates. (ii)~Both $(\mathbb{E}_p[H]{-}H_t)^2{\ge}0$ and $-H(\mu_W){\ge}-\ln 3$ minimize at $\mathbb{E}_p[H]{=}H_t$, $\mu_W{=}1/3$; one-hot yields $H_t^2{-}\ln 3{>}-\ln 3$ for $H_t{>}0$. \textit{Existence:} for any $H_t{\in}[0,\ln 3]$, by the Intermediate Value Theorem there exists $p^*{=}(a,b,b)$ with $a{+}2b{=}1$, $H(p^*){=}H_t$; cyclically permuting $(a,b,b),(b,a,b),(b,b,a)$ over 3 equal pixel subsets achieves $H(W_s|p){=}H_t$ $\forall p$ and $\mu_W{=}1/3$, so $-\ln 3$ is genuinely attained for both $\mathcal{L}_{\mathrm{btgd}}$ and $\mathcal{L}_{\mathrm{btgd,px}}$. (iii)~Matching $(1{-}\alpha)\ln 2{=}H_t$ gives $\alpha{=}1{-}H_t/\ln 2$ ($\le 0$ for $H_t{>}\ln 2$); under $\mathcal{L}_{\mathrm{btgd,px}}$, both $0$ and $\ln 2$ incur positive penalties for $0{<}H_t{<}\ln 2$.
\end{proof}

\section{Experimental Setup and Protocols}
\textit{Datasets \& MD5 Audit.} On \textbf{LOL-v1}, we split \textit{our485} into 450 train / 35 validation (\textit{val35}) and hold out \textit{eval15}. MD5 auditing finds 86/100 \textit{LOL-v2 Real} test pairs share exact input/GT files with \textit{our485}, leaving \textbf{14 zero-overlap pairs (\textit{strict-14})}. Internally, \textit{LOL-v2 Real} (689/100) and \textit{LOL-v2 Synthetic} (900/100; split 850/50 \textit{val50}) have \textbf{0/100} overlap.

\textit{Code-Exact Controlled Recipes.} All 15 \textbf{\textit{L\_RST}} runs train 30 epochs @ $128{\times}128$ (bs=$4{\times}2$, AdamW lr=$3{\times}10^{-4}$, cosine$\to 10^{-6}$, 2ep warmup, FP16, seeds $\{42,123,456\}$) using \textbf{L1 (1.0) + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$}, sharing $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$, with gate weights $w_{\mathrm{gdiv}}{=}0.00$ (\textit{IsupOnly}), $0.05$ (\textit{Unbounded}), and $0.08$ ($\mathcal{L}_{\mathrm{btgd}}$ 0.55, 0.80, and $\mathcal{L}_{\mathrm{btgd,px}}$ 0.55). \textbf{HybridMIRNet 32.56M} (Config~D) uses the exact same loss weights for 20 epochs @ $128{\times}128$ (bs=$2{\times}4$, grad-ckpt, lr=$2{\times}10^{-4}$, s42).

\textit{Uniform Final-Epoch Selection.} All 15 \textit{L\_RST} runs are evaluated at their exact final \textbf{Epoch~30} ($ep{=}29$), and all 3 HybridMIRNet runs at final \textbf{Epoch~20} (identical to best checkpoint), eliminating mixed selection rules.

\textit{LOL-v2 Synthetic Supporting Lineage (3 seeds).} Pretrained on \textit{LOL\_split/train} (450 pairs, $128{\to}256^2$ 180+120ep, Charb+SSIM, $w_{\mathrm{color}}{=}0$, $w_{\mathrm{gdiv}}{=}0.005$) $\to$ \textit{LOL-v2 Syn} 850/50 ($256^2$ 250+10ep@$2{\times}10^{-5}$) $\to$ $384^2$ DDP (lr=$5{\times}10^{-5}$, EMA=0.995, $w_{\mathrm{isup}}{=}0.1$, $w_{\mathrm{iaux}}{=}0.05$, \textbf{$w_{\mathrm{gdiv}}{=}0.005$, NOT $\mathcal{L}_{\mathrm{btgd}}$}): s42 (109ep), s123 (65ep), s456 (65ep). Companion PDF \textit{Paper\_Focused\_IEEE\_supp.pdf} provides Supp.\ Tables~S1--S7 and Figs.~S1--S2.

\textit{Statistical Unit Note.} Pairwise comparisons use two-sided Wilcoxon signed-rank tests with family-wise Holm--Bonferroni correction ($p_H$) \textbf{across images} (after averaging the 3 training seeds per image). Because $n{=}3$ seeds is small, image-level $p_H$ values do not establish seed-level significance; cross-seed $\pm$std and per-seed noise values (Supp.\ Table~S1) are reported explicitly.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_lolv2syn_frontier.png}
  \caption{Zero-leakage LOL-v2 Synthetic context ($n{=}100$) separating (a) GT-mean PSNR against 2023--2025 literature and (b) standard $1\times$ PSNR vs.\ matched $256{\times}256$ GMACs (log scale), illustrating the $2.7$--$5.9\times$ compute gap vs.\ lighter backbones.}\label{fig:frontier}
\end{figure*}

\begin{table*}[t]\centering
\caption{Supporting 2022--2025 LOL-v2 Synthetic Benchmark (Standard \& GT-Mean Strictly Separated; $n{=}100$)}\label{tab:sota}\scriptsize
\begin{tabular}{lccccc}\toprule
Method (Venue / Source) & Params & GMACs@$256^2$ & Standard (P / S / L) & GT-Mean (P / S) & Protocol / Note\\\midrule
SNR-Net~\cite{xu2022snrnet} (CVPR'22, pub.) & 4.01M$^*$ & 26.35 & 24.14 / 0.928 / --- & --- & Published arch.\\
GSAD~\cite{hou2023gsad} (NeurIPS'23, pub.) & --- & --- & --- & 28.67 / 0.944 & GlobalDiff pub.\\
Retinexformer~\cite{cai2023retinexformer} (ICCV'23, $1{\times}$) & 1.61M & 15.57 & 25.67 / 0.929 / 0.059 & 29.03 / 0.938 & Verified $1{\times}$ eval\\
Retinexformer~\cite{cai2023retinexformer} ($8{\times}$ TTA) & 1.61M & $15.57{\times}8$ & """ + f"{rf8['standard']['psnr']:.2f} / {rf8['standard']['ssim']:.3f} / {rf8['standard']['lpips']:.3f} & {rf8['gt_mean']['psnr']:.2f} / {rf8['gt_mean']['ssim']:.3f}" + r""" & Verified $8{\times}$ TTA\\
LYT-Net~\cite{brateanu2025lytnet} (IEEE SPL'25, pub.) & --- & --- & --- & 29.38 / 0.939 & Published GT-mean\\
DarkIR-m~\cite{feijoo2025darkir} (CVPR'25, pub.) & 3.31M & 7.25 & 25.54 / 0.934 / --- & --- & Published std\\
HVI-CIDNet~\cite{yan2025hvicidnet} (CVPR'25, pub.) & 1.88M & 7.57 & 25.71 / 0.942 / --- & 29.56 / 0.950 & CIDNet-oP pub.\\
\textbf{\textit{L\_RST} EMA (3-seed mean, $1{\times}$)$^\dagger$} & \textbf{2.89M} & \textbf{42.75} & \textbf{""" + f"{ema_p:.2f} / {ema_s:.3f} / {ema_lp:.3f}" + r"""} & \textbf{""" + f"{ema_gp:.2f} / {ema_gs:.3f}" + r"""} & \textbf{$w_{\mathrm{gdiv}}{=}0.005$}\\
\textit{L\_RST} Soup (3s$\to$1 model, $1{\times}$)$^\dagger$ & 2.89M & 42.75 & """ + f"{se['soup_3seed_ema']['1x_std']['psnr']:.2f} / {se['soup_3seed_ema']['1x_std']['ssim']:.3f} / {se['soup_3seed_ema']['1x_std']['lpips']:.3f} & {se['soup_3seed_ema']['1x_gt']['psnr']:.2f} / {se['soup_3seed_ema']['1x_gt']['ssim']:.3f}" + r""" & val50 ckpt avg\\
\textbf{\textit{L\_RST} Soup (3s$\to$1 model, $8{\times}$)$^\dagger$} & \textbf{2.89M} & \textbf{$42.75{\times}8$} & \textbf{""" + f"{se['soup_3seed_ema']['8x_std']['psnr']:.2f} / {se['soup_3seed_ema']['8x_std']['ssim']:.3f} / {se['soup_3seed_ema']['8x_std']['lpips']:.3f}" + r"""} & \textbf{""" + f"{se['soup_3seed_ema']['8x_gt']['psnr']:.2f} / {se['soup_3seed_ema']['8x_gt']['ssim']:.3f}" + r"""} & \textbf{Single-net $8{\times}$}\\
\textbf{\textit{L\_RST} Ens3 (3-model RGB, $8{\times}$)$^\dagger$} & \textbf{$3{\times}$2.89M} & \textbf{$3{\times}42.75{\times}8$} & \textbf{""" + f"{se['ens3_ema_8x']['std']['psnr']:.2f} / {se['ens3_ema_8x']['std']['ssim']:.3f} / {se['ens3_ema_8x']['std']['lpips']:.3f}" + r"""} & \textbf{""" + f"{se['ens3_ema_8x']['gt']['psnr']:.2f} / {se['ens3_ema_8x']['gt']['ssim']:.3f}" + r"""} & \textbf{Ensemble context}\\
KAN-T~\cite{brateanu2024kant} (ISETC'24, pub.) & --- & --- & --- & 29.77 / 0.949 & Published GT-mean\\
GLARE~\cite{zhou2024glare} (ECCV'24, pub.) & --- & --- & --- & 29.84 / 0.958 & Codebook pub.\\
DPEC~\cite{wang2025dpec} (Neurocomp.'25, pub.) & --- & --- & --- & 29.95 / 0.950 & Published GT-mean\\\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} $^*$SNR-Net default \texttt{nframes=5} uses 39.12M params; paper reports 4.01M. \texttt{thop} @$256^2$ ($600{\times}400$: 156.6 \textit{L\_RST}). $^\dagger$Supporting context only: trained with unbounded $w_{\mathrm{gdiv}}{=}0.005$ (audited at $H{=}0.0059$--$0.0061$, $98.91$--$98.95\%$ sat; Table~\ref{tab:posthoc}), NOT $\mathcal{L}_{\mathrm{btgd}}$. CWNet~\cite{zhang2025cwnet} (ICCV'25) reports 27.39/0.901 (LOL-v1), 21.65/0.860 (LOL-v2 Real). HybridMIRNet~D (32.56M, 508.3 GMACs) scores 15.62/0.736 (LOL-v1$\to$Syn). 3-seed EMA $8{\times}$ mean (Kaggle T4): 26.10 / 0.943 / 0.046 $|$ GT 29.67 / 0.952.}
\end{tabular}\end{table*}

\section{Experimental Results}
\subsection{Supporting 2022--2025 Backbone Context (LOL-v2 Syn)}
Table~\ref{tab:sota} and Fig.~\ref{fig:frontier} separate \textit{Standard} and \textit{GT-Mean} evaluation across 2022--2025 methods on zero-leakage \textit{LOL-v2 Synthetic} ($n{=}100$). Under exact matched $1{\times}$ single-pass inference (3 seeds), \textit{L\_RST} EMA (""" + f"{ema_p:.2f}$\\pm${ema_ps:.2f}~dB / {ema_s:.4f} SSIM / {ema_lp:.4f} LPIPS; GT-mean {ema_gp:.2f} / {ema_gs:.4f}" + r""") beats official Retinexformer~\cite{cai2023retinexformer} on \textbf{4/6 Holm--Bonferroni tests}: SSIM (""" + f"{fp(ks['p_holm'])}, {ks['wins']}" + r"""), LPIPS (""" + f"{fp(kl['p_holm'])}, {kl['wins']}" + r"""), GT-PSNR (""" + f"{fp(kgp['p_holm'])}, {kgp['wins']}" + r"""), and GT-SSIM (""" + f"{fp(kgs['p_holm'])}, {kgs['wins']}" + r"""); standard PSNR (""" + f"+{kp['ours']-kp['ref']:.2f}~dB, $p_H{{=}}{fp(kp['p_holm'])}$" + r""") and $\Delta E_{76}$ (""" + f"$p_H{{=}}{fp(kde['p_holm'])}$" + r""") are non-significant.

On GT-mean PSNR, \textit{L\_RST} EMA $1{\times}$ (""" + f"{ema_gp:.2f}" + r"""), single-model 3-seed weight soup $8{\times}$ (""" + f"{se['soup_3seed_ema']['8x_gt']['psnr']:.2f} / {se['soup_3seed_ema']['8x_gt']['ssim']:.4f}" + r"""), and 3-model RGB ensemble $8{\times}$ (""" + f"{se['ens3_ema_8x']['gt']['psnr']:.2f} / {se['ens3_ema_8x']['gt']['ssim']:.4f}" + r""") exceed GSAD (28.67), Retinexformer (29.03), LYT-Net (29.38), and HVI-CIDNet (29.56), trailing KAN-T (29.77) by 0.02--0.13~dB, GLARE (29.84) by 0.09--0.20~dB, and DPEC (29.95) by 0.20--0.31~dB. On standard $1{\times}$ PSNR, \textit{L\_RST} (26.05; soup 26.11) leads SNR-Net (24.14), DarkIR-m (25.54), Retinexformer (25.67), and HVI-CIDNet (25.71), while requiring \textbf{2.7--5.9$\times$ more FLOPs} (42.75 GMACs vs.\ 7.25--15.57). All three seeds trained with $w_{\mathrm{gdiv}}{=}0.005$ (\texttt{train\_gate\_reg} $-1.039$ to $-1.040$; $98.9\%$ sat), so Table~\ref{tab:sota} serves solely as backbone context rather than evidence for $\mathcal{L}_{\mathrm{btgd}}$.

\begin{table}[t]\centering
\caption{Stage-by-Stage Model Breakdown \& MD5 Split Audit}\label{tab:breakdown}\scriptsize
\begin{tabular}{lccc}\toprule
Component / Split & HybridMIRNet (D) & \textit{L\_RST} & Ratio / Audit\\\midrule
Stage 1 (Illum.\ + 8 curves) & 74,317 & 44,417 & $1.67\times$ smaller\\
Stage 2 (Denoising backbone) & 32,212,944 & 2,692,484 & $11.96\times$ smaller\\
Stage 3 (AFF + SNR fusion) & 198,723 & 112,563 & $1.77\times$ smaller\\
Stage 4 (Refinement head) & 75,715 & 42,963 & $1.76\times$ smaller\\
\textbf{Total Parameters} & \textbf{32,561,699} & \textbf{2,892,427} & \textbf{$11.26\times$ smaller}\\
Compute @$256^2$ (GMACs) & --- & 42.75 & $2.7$--$5.9\times$ vs.\ SOTA\\
Compute @$600{\times}400$ (GMACs) & 508.3 & 156.6 & $3.25\times$ lower\\
LOL-v1 (\textit{our485} / \textit{eval15}) & 450 tr / 35 val & 15 test & 0/15 MD5 overlap\\
\textbf{LOL-v2 Real vs.\ \textit{our485}} & \textbf{86/100 overlap} & \textbf{\textit{strict-14}} & \textbf{14 zero-overlap}\\
LOL-v2 Real (internal) & 689 train & 100 test & 0/100 MD5 overlap\\
LOL-v2 Syn (internal) & 850 tr / 50 val & 100 test & 0/100 MD5 overlap\\\bottomrule
\end{tabular}\end{table}

\textit{Weight Soup vs.\ Ensemble \& Recipe Distinction.} Averaging weights across the three independently trained EMA checkpoints (\textit{L\_RST Soup}, single 2.89M network) raises \textit{LOL-v2 Syn} $1{\times}$ PSNR from $26.05{\pm}0.03$ to $26.11$~dB (GT-mean 29.69) and $8{\times}$ TTA to $26.16$~dB (GT-mean 29.71) with zero inference overhead. Separately, averaging RGB predictions across all three networks (\textit{Ens3}, $3\times$ compute) reaches 26.15 ($1{\times}$) and 26.20~dB / 29.75 GT-mean ($8{\times}$), still trailing DPEC~\cite{wang2025dpec} by 0.20~dB GT-mean. Note that the Table~\ref{tab:sota} lineage used Charbonnier+SSIM ($w_{\mathrm{color}}{=}0$, $w_{\mathrm{gdiv}}{=}0.005$) rather than the controlled L1+0.25(1$-$SSIM) recipe of Section~IV; matched $\mathcal{L}_{\mathrm{btgd}}$ retraining on \textit{LOL-v2 Syn} and overlap-free \textit{LOL-v2 Real} (689 pairs) are active follow-ups.

\textit{Why Separate Standard \& GT-Mean?} GT-mean rescales prediction luminance per image to match ground-truth mean intensity, masking global exposure bias ($+3.55$ to $+3.64$~dB shift on \textit{LOL-v2 Syn}). Reporting both columns prevents inflating exposure-shifted models against standard pixel-fidelity baselines like DarkIR-m~\cite{feijoo2025darkir} and SNR-Net~\cite{xu2022snrnet}.

\begin{table*}[t]\centering
\caption{Uniform Final-Epoch (Epoch~30) Three-Seed Gate-Entropy Control on \textit{L\_RST} ($128{\times}128$, LOL-split/train)}\label{tab:btgd}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 3 seeds; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ [range] & $H_\mu$ & $\max{>}0.95$ & $ws$ std\\\midrule
""" + "\n".join(t3_rows) + r"""\bottomrule
\multicolumn{7}{p{0.96\textwidth}}{\textit{Notes:} ALL 15 runs evaluated at exact final Epoch~30 ($ep{=}29$; zero mixed checkpoint selection). Shared loss: L1 + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$, $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$ ($L_{\mathrm{std}}$ $0.0004{\to}0.065$). Full per-seed breakdown in companion Supp.\ Table~S1.}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{phase2_diag_btgd.png}
  \caption{(a) Illumination map $L(x)$ distribution (40ep baseline vs.\ Retinex supervision: per-image spatial std $0.0098{\to}0.0468$, $4.8\times$). (b) \textit{L\_RST} spatial gate weight maps (R=Raw, G=Backbone, B=Illum, \textit{eval15} \#780) and \textit{val35} pixel-entropy histograms (s42; peak-\textit{val35} $H_t{=}0.80$ shows 0.796 vs.\ Ep30 0.795).}\label{fig:diag}
\end{figure*}

\subsection{Gate-Collapse Diagnosis \& Uniform Epoch-30 Control}
Table~\ref{tab:btgd} and Figs.~\ref{fig:diag}--\ref{fig:htcurve} test Proposition~1 at uniform final Epoch~30. Illumination supervision cures flat $L$ maps (40ep HybridMIRNet: $0.0098{\to}0.0468$, $4.8\times$, Fig.~\ref{fig:diag}(a); 20ep \textit{L\_RST} single-term ablations in Table~\ref{tab:bins}(b): $\mathcal{L}_{\mathrm{isup}}{+}\mathcal{L}_{\mathrm{iaux}}$ accounts for $0.0004{\to}0.0681$ vs.\ $0.0006$ with SNR+attention alone and $0.0005$ with $\mathcal{L}_{\mathrm{gdiv}}$ alone).

Every single seed of unbounded $\mathcal{L}_{\mathrm{gdiv}}$ ($w_{\mathrm{gdiv}}{=}0.05$) collapses to binary switching (\textbf{$H{=}$""" + hr("Unbounded") + r"""}, $\max{>}0.95{=}$""" + sr("Unbounded") + r"""), lowering mean SSIM ($-0.0067$ \textit{val35}, $-0.0058$ \textit{eval15}) and raising LPIPS ($+0.0090/+0.0070$) vs.\ \textit{IsupOnly}. Conversely, \textit{IsupOnly} remains flat on every seed (\textbf{$H{=}$""" + hr("IsupOnly") + r"""}, $0.00\%$ sat, $ws$ std $0.016$).

Bounded $\mathcal{L}_{\mathrm{btgd}}$ tracks $H_t$ accurately across all seeds (Mean~0.55: \textbf{""" + hr("Bounded055") + r"""}; Mean~0.80: \textbf{""" + hr("Bounded080") + r"""}, $H_\mu{=}1.098$). At $H_t{=}0.55$ (${<}\ln 2$), empirical \textit{val35} Ep30 entropy bins (8.4M px/seed, Table~\ref{tab:bins}(a)) show $16.6\%$ at $H{<}0.05$, \textbf{$24.2\%$ below $H{=}0.23$} (matching $\max{>}0.95{=}24.17\%$, vs.\ idealized $20.7\%$), $57.7\%$ in $[0.55,0.80)$, and $4.9\%$ ${\ge}1.00$. Raising $H_t{=}0.80$ (${>}\ln 2$) eliminates near-one-hot pixels (\textbf{0.00\%}, """ + sr("Bounded080") + r""") with smooth three-branch variance ($ws$ std $0.215$); per-pixel $\mathcal{L}_{\mathrm{btgd,px}}$ 0.55 yields \textbf{0.03\%} saturation (""" + sr("PerPixel055") + r""") at a $-0.11$~dB clean \textit{val35} trade-off.

\begin{table}[t]\centering
\caption{(a) Ep30 \textit{val35} Entropy Bins \& (b) 20ep Single-Term Ablations}\label{tab:bins}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 8.4M px/s) & $H{<}.05$ & $H{<}.23$ & $[.23,.55)$ & $[.55,.80)$ & $[.80,1)$ & ${\ge}1.0$\\\midrule
""" + "\n".join(t4a_rows) + r"""\bottomrule
\end{tabular}\\[3pt]
\begin{tabular}{lcccc}\toprule
20ep \textit{L\_RST} Single-Term Arm & \textit{val35} P / S / L & $L_{\mathrm{std}}$ & $H$ (nats) & $\max{>}0.95$\\\midrule
""" + "\n".join(t4b_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} $^*$Earlier 20ep single-seed s42 probe used a milder $\mathcal{L}_{\mathrm{gdiv}}$ weight ($H{=}0.85/1.095$ vs.\ Table~\ref{tab:btgd} $w_{\mathrm{gdiv}}{=}0.05{\to}H{=}0.034$). CF-1 alone expands $L_{\mathrm{std}}$ $170\times$ ($0.0004{\to}0.0681$), whereas SNR attention (0.0006) and $\mathcal{L}_{\mathrm{gdiv}}$ (0.0005) leave $L$ collapsed.}
\end{table}

\textit{Idealized $\{0,\ln 2\}$ Check vs.\ Empirical Distribution.} Proposition~1(iii) predicts $20.7\%$ exact one-hot pixels at $H_t{=}0.55$ under a pure $\{0,\ln 2\}$ mixture. Table~\ref{tab:bins}(a) confirms continuous softmax optimization yields $16.6\%$ near-exact one-hot ($H{<}0.05$) plus $7.6\%$ slightly softened pixels in $[0.05,0.23)$, summing to $24.2\%$ (matching $\max{>}0.95{=}24.17\%$). By contrast, \textit{Per-Px~0.55} concentrates $98.0\%$ of pixels cleanly inside $[0.23,0.80)$ with $0.00\%$ at $H{<}0.05$, directly confirming that penalizing pixel entropy individually suppresses bimodal splitting.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{btgd_ht_curve_clean.png}
  \caption{Uniform Epoch-30 target-entropy control on \textit{L\_RST} (3 seeds: 42/123/456). Unbounded $\mathcal{L}_{\mathrm{gdiv}}$ and \textit{IsupOnly} (no target $H_t$) appear as horizontal reference lines.}\label{fig:htcurve}
\end{figure*}

\begin{table*}[t]\centering
\caption{\textit{L\_RST} (Epoch~30) Multi-Sigma Gaussian Noise Holm--Bonferroni Wilcoxon --- Untouched \textit{eval15} ($n{=}15$) \& Pooled $n{=}50$}\label{tab:noise}\scriptsize
\begin{tabular}{lccccc}\toprule
$\sigma$ / Ref. & e15 B080 (P/S) & e15 $\Delta P$ ($p_H$) & e15 $\Delta S$ ($p_H$) & n50 $\Delta P$ (wins, $p_H$) & n50 $\Delta S$ (wins, $p_H$)\\\midrule
""" + "\n".join(t5_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Image-level paired tests (3-seed mean per image; NOT $n{=}3$ seed-level tests). At $\sigma{=}0.05$, B080 seed std is $\pm 0.21$~dB (e15) / $\pm 0.23$ (n50) vs.\ \textit{IsupOnly} $\pm 0.36/\pm 0.38$ and \textit{Unbnd} $\pm 0.38/\pm 0.49$. Negative $\Delta$ at $\sigma{=}0.01$ (and n50 $\sigma{=}0.02$) SSIM favors \textit{IsupOnly}. Full 20-test table in companion Supp.\ Table~S2.}
\end{tabular}\end{table*}

\subsection{Sensor-Noise Robustness: Untouched \textit{eval15} \& $n{=}50$}
Because pooled $n{=}50$ includes \textit{val35} (which monitored validation), Table~\ref{tab:noise} and Fig.~\ref{fig:multinoise} report \textbf{untouched \textit{eval15} ($n{=}15$)} separately alongside $n{=}50$ at uniform Epoch~30 across $\sigma{\in}\{0.01,0.02,0.03,0.05,0.08\}$. On untouched \textit{eval15}, """ + f"{eb+er}" + r"""/20 image-level Holm--Bonferroni tests survive: \textbf{""" + f"{eb}" + r""" favor $\mathcal{L}_{\mathrm{btgd}}$~0.80} (all $\sigma{=}0.05/0.08$ PSNR/SSIM plus $\sigma{=}0.01$--$0.03$ SSIM vs.\ \textit{Unbounded}; e.g., $\sigma{=}0.05$: $+0.491$~dB vs.\ \textit{Unbounded}, $p_H{=}3.05{\times}10^{-3}$; $+0.251$~dB vs.\ \textit{IsupOnly}, $p_H{=}0.048$, 14/15; SSIM 15/15, $p_H{=}1.22{\times}10^{-3}$), while \textbf{""" + f"{er}" + r""" favors \textit{IsupOnly}} ($\sigma{=}0.01$ SSIM: $-0.0074$, 0/15, $p_H{=}1.22{\times}10^{-3}$). On pooled $n{=}50$, """ + f"{nb+nr}" + r"""/20 survive: \textbf{""" + f"{nb}" + r""" favor $\mathcal{L}_{\mathrm{btgd}}$~0.80} and \textbf{""" + f"{nr}" + r""" favor \textit{IsupOnly}} ($\sigma{=}0.01$ \& $0.02$ SSIM).

\textit{Cross-seed caveat.} Mean~0.80 attains the lowest seed std at $\sigma{=}0.05$ ($\pm 0.21$~dB \textit{eval15}, $\pm 0.23$~dB $n{=}50$), yet its $+0.25/+0.30$~dB gain over \textit{IsupOnly} stays smaller than \textit{IsupOnly}'s seed std ($\pm 0.36/\pm 0.38$~dB; overlapping \textit{eval15} seed intervals: [13.92--14.33] vs.\ [13.46--14.13]~dB, Supp.\ Table~S1). Gains are thus consistent \textit{across images} at $\sigma{\ge}0.05$ but modest relative to training-seed variance.

\begin{table}[t]\centering
\caption{All-5-Arm Heavy-Noise Snapshot at $\sigma{=}0.05$ (\textit{L\_RST} Ep30, 3 Seeds)}\label{tab:s05}\scriptsize
\begin{tabular}{lcccc}\toprule
Arm (Ep30; sat\%) & e15 P$\pm$std & e15 S/L/$\Delta E$ & n50 P$\pm$std & n50 S/L\\\midrule
""" + "\n".join(t6_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Per-seed eval15 $\sigma{=}0.05$ PSNR [s42,s123,s456]:} IsupOnly [13.46,14.13,14.03]; Unbnd [14.07,13.41,13.41]; Mean 0.55 [13.97,14.74,13.74]; Mean 0.80 [14.33,14.11,13.92]; Per-Px 0.55 [13.78,13.34,14.29].}
\end{table}

\textit{Why All Five Arms Matter.} Comparing only \textit{Mean~0.80} against \textit{Unbounded} would hide two nuanced trade-offs visible in Table~\ref{tab:s05}: (1)~\textbf{Mean~0.55} slightly edges Mean~0.80 on mean PSNR/LPIPS at $\sigma{=}0.05$ (14.15 vs.\ 14.12~dB \textit{eval15}; 13.842 vs.\ 13.836~dB $n{=}50$) while retaining $24.2\%$ saturation and $2.5\times$ larger seed variance ($\pm 0.53$ vs.\ $\pm 0.21$~dB \textit{eval15}; $\pm 0.59$ vs.\ $\pm 0.23$~dB $n{=}50$); (2)~\textbf{Per-Px~0.55} eliminates saturation ($0.03\%$) but drops $-0.32$~dB below Mean~0.80 at $\sigma{=}0.05$ (13.80 vs.\ 14.12~dB), matching \textit{IsupOnly}. Thus, Mean~0.80 offers the most consistent stability-vs.-saturation Pareto point across $\sigma{=}0.05$--$0.08$ among the tested targets, though not the highest single-seed peak (14.74~dB, Mean~0.55 s123).

\textit{Mild-Noise Trade-Off.} At $\sigma{=}0.01$ (near-clean input), \textit{IsupOnly}'s uniform averaging slightly smooths weak noise, beating Mean~0.80 on SSIM ($-0.0074$ \textit{eval15}, 0/15, $p_H{=}1.22{\times}10^{-3}$). This mirrors the clean HybridMIRNet SSIM/LPIPS pattern in Section~V-D.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_multinoise_n50.png}
  \caption{\textit{L\_RST} (uniform Epoch~30, 3-seed mean; shaded $\pm 1$ seed std for Mean~0.80 vs.\ Unbounded) across $\sigma{\in}\{0.01..0.08\}$ on untouched \textit{eval15} ($n{=}15$) and pooled $n{=}50$. Blue stars: B080$>$IsupOnly; grey stars: IsupOnly$>$B080 ($\sigma{=}0.01/0.02$ SSIM).}\label{fig:multinoise}
\end{figure*}

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M Clean Splits \& Internal Gate Statistics (Uniform Epoch~20, s42; \textit{val35} $L_{\mathrm{std}}{=}0.064$)}\label{tab:hmirclean}\scriptsize
\begin{tabular}{lcccccc}\toprule
HybridMIRNet 32.56M (Ep20, s42; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ (/1.099) & $H_\mu$ & $\max{>}0.95$ (v/e) & $ws$ std\\\midrule
""" + "\n".join(t7_rows) + r"""\bottomrule\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M Dedicated Multi-Sigma Noise Evaluation ($n{=}50$ \& Untouched \textit{eval15} $n{=}15$; 24-Test Holm--Bonferroni)}\label{tab:hmirnoise}\scriptsize
\begin{tabular}{lccccc}\toprule
Noise $\sigma$ / Split & IsupOnly (P / S / L) & Unbounded (P / S / L) & $\mathcal{L}_{\mathrm{btgd}}$ 0.80 (P / S / L) & B080 vs.\ Unbnd.\ ($p_H$) & B080 vs.\ Isup.\ ($p_H$)\\\midrule
""" + "\n".join(t8_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Dedicated noise table (image-level Wilcoxon). Heavy-noise reversal: \textit{HMIR\_Unbounded} beats B080 at $\sigma{=}0.03/0.05$ (U$>$B$^*$). Full 24-test results in companion Supp.\ Table~S3.}
\end{tabular}\end{table*}

\subsection{Cross-Architecture Replication on 32.56M HybridMIRNet}
Tables~\ref{tab:hmirclean}--\ref{tab:hmirnoise} and Fig.~\ref{fig:crossarch} replicate all three arms on 32.56M HybridMIRNet CNN (Epoch~20, s42; identical $w_{\mathrm{gdiv}}{=}0/0.05/0.08$). \textit{HMIR\_Unbounded} collapses \textbf{87.31\% (\textit{val35}) / 88.59\% (\textit{eval15})} of pixels ($H{=}0.071$, $-0.0180$ \textit{val35} SSIM, $+0.0283$ LPIPS). \textit{HMIR\_Bounded080} cuts saturation $380\times/1,266\times$ (\textbf{0.23\% / 0.07\%}, $H{=}0.904$, $ws$ std $0.180$), achieves best clean \textit{val35} PSNR (21.63) and $\Delta E_{76}$ (11.86), and edges \textit{IsupOnly} on clean \textit{eval15} (19.74/0.7947/0.2260 vs.\ 19.45/0.7946/0.2280).

\textbf{Mixed outcomes vs.\ \textit{IsupOnly}.} \textit{HMIR\_IsupOnly} beats \textit{HMIR\_Bounded080} on \textbf{clean \textit{val35} SSIM (0.8464 vs.\ 0.8448), \textit{val35} LPIPS (0.2095 vs.\ 0.2168), and $\sigma{=}0.01$ SSIM/LPIPS} ($n{=}50$ SSIM 0.737 vs.\ 0.733, $p_H{=}0.254$ ns; $n{=}50$ LPIPS 0.342 vs.\ 0.351, $p_H{=}1.60{\times}10^{-3}$* favoring \textit{IsupOnly}; \textit{eval15} SSIM 0.721 vs.\ 0.717, ns). Conversely, \textit{HMIR\_Bounded080} leads $\sigma{=}0.03$--$0.05$ SSIM/LPIPS vs.\ \textit{IsupOnly} (15/15 \textit{eval15} \& 50/50 $n{=}50$ at $\sigma{=}0.05$, $p_H{\le}1.46{\times}10^{-3}$).

\begin{table}[t]\centering
\caption{Clean$\to$Heavy-Noise Branch-Mass Routing (\textit{val35}, 8.4M px; R=Raw, B=Backbone, I=Illum)}\label{tab:routing}\scriptsize
\begin{tabular}{lcccc}\toprule
Model / Arm & $\sigma{=}0.00$ (R/B/I) & $\sigma{=}0.05$ (R/B/I) & $\Delta$B (mass) & sat\% ($0{\to}.05$)\\\midrule
""" + "\n".join(t9_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} Mean softmax branch weights ($\sum{=}1$). $\sigma{=}0.00$ \textit{L\_RST} uses uniform Ep30 3-seed \textit{val35} means (matching Table~\ref{tab:btgd}); $\sigma{=}0.05$ \& HMIR measured on s42. Fig.~\ref{fig:shift} visualizes $\Delta$B and the $1.79\times$ CNN denoiser ratio.}
\end{table}

\textit{Why CNN Differs from Restormer Under Heavy Noise.} When $\sigma{=}0.05$ degrades the raw branch, \textit{HMIR\_Unbounded} (free to saturate hard) routes \textbf{+0.082} extra mass to its 32.21M CNN denoiser ($0.390{\to}\mathbf{0.471}$), whereas both \textit{HMIR\_Bounded080} ($0.359{\to}0.264$) and \textit{HMIR\_IsupOnly} ($0.347{\to}0.264$) are pushed toward raw/illumination streams---giving \textit{HMIR\_Unbounded} \textbf{1.79$\times$ higher denoiser routing}. On compact \textit{L\_RST} (2.69M Stage~2), Stage-2 mass barely shifts (0.29--0.33), so avoiding hard one-hot mistakes yields net gains instead. These measurements are single-seed on HybridMIRNet (s42); multi-seed CNN replication remains future work.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_cross_arch_comparison.png}
  \caption{Cross-architecture comparison on \textit{LOL\_split/train}: \textit{L\_RST} (2.89M Restormer, Ep30 3-seed) vs.\ HybridMIRNet (32.56M CNN, Ep20 s42).}\label{fig:crossarch}
\end{figure*}
\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_hmir_noise_shift.png}
  \caption{Measured gate-routing shift (\textit{val35}, 8.4M px) from clean ($\sigma{=}0.00$) to heavy noise ($\sigma{=}0.05$): (a) $\Delta$ mean gate weight per branch; (b) Stage-2 backbone mass showing \textit{HMIR\_Unbounded} surges $0.39{\to}0.47$ ($1.79\times$ higher denoiser routing than B080/\textit{IsupOnly} at $0.26$).}\label{fig:shift}
\end{figure*}

\begin{table*}[t]\centering
\caption{Three-Seed LOL-v2 Synthetic Gate Audit \& Post-Hoc $\mathcal{L}_{\mathrm{btgd}}$ 10-Epoch A/B ($n{=}100$, $1{\times}$)}\label{tab:posthoc}\scriptsize
\begin{tabular}{lcccccc}\toprule
LOL-v2 Syn Model ($n{=}100$, $1{\times}$) & Clean P / S / L & Gauss $\sigma{=}0.05$ P / S & $H$ (/1.099) & $H_\mu$ & $\max{>}0.95$ & $L_{\mathrm{std}}$\\\midrule
s42 EMA ($384^2$, $w_{\mathrm{gdiv}}{=}0.005$) & """ + f"{s_l['s42_ema']['standard']['psnr']:.2f} / {s_l['s42_ema']['standard']['ssim']:.4f} / {s_l['s42_ema']['standard']['lpips']:.4f} & --- & {sa['s42_ema']['pixel_ent']:.4f} & {sa['s42_ema']['mean_branch_ent']:.4f} & {sa['s42_ema']['pct_max_gt_095']:.2f}\\% & {sa['s42_ema']['L_std']:.3f}" + r"""\\
s123 EMA ($384^2$, $w_{\mathrm{gdiv}}{=}0.005$) & """ + f"{s_l['s123_ema']['standard']['psnr']:.2f} / {s_l['s123_ema']['standard']['ssim']:.4f} / {s_l['s123_ema']['standard']['lpips']:.4f} & --- & {sa['s123_ema']['pixel_ent']:.4f} & {sa['s123_ema']['mean_branch_ent']:.4f} & {sa['s123_ema']['pct_max_gt_095']:.2f}\\% & {sa['s123_ema']['L_std']:.3f}" + r"""\\
s456 EMA ($384^2$, $w_{\mathrm{gdiv}}{=}0.005$) & """ + f"{s_l['s456_ema']['standard']['psnr']:.2f} / {s_l['s456_ema']['standard']['ssim']:.4f} / {s_l['s456_ema']['standard']['lpips']:.4f}" + r""" & --- & 0.0059 & 1.0958 & 98.95\% & 0.262\\
A/B Ctrl: $w_{\mathrm{gdiv}}{=}0.005$ (10ep, $256^2$) & """ + f"{sab['Ctrl_wgdiv_0005']['clean_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['ssim']:.4f} / {sab['Ctrl_wgdiv_0005']['clean_1x']['lpips']:.4f} & {sab['Ctrl_wgdiv_0005']['gauss005_1x']['psnr']:.2f} / {sab['Ctrl_wgdiv_0005']['gauss005_1x']['ssim']:.4f} & {sab['Ctrl_wgdiv_0005']['gate_audit']['pixel_ent']:.4f} & {sab['Ctrl_wgdiv_0005']['gate_audit']['mean_branch_ent']:.4f} & {sab['Ctrl_wgdiv_0005']['gate_audit']['pct_max_gt_095']:.2f}\\% & {sab['Ctrl_wgdiv_0005']['gate_audit']['L_std']:.3f}" + r"""\\
\textbf{A/B Treat: $\mathcal{L}_{\mathrm{btgd}}$ 0.80 (10ep, ep10)} & \textbf{""" + f"{sab['Treat_Lbtgd_080_ep10']['clean_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['ssim']:.4f} / {sab['Treat_Lbtgd_080_ep10']['clean_1x']['lpips']:.4f}" + r"""} & \textbf{""" + f"{sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['psnr']:.2f} / {sab['Treat_Lbtgd_080_ep10']['gauss005_1x']['ssim']:.4f}" + r"""} & \textbf{""" + f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pixel_ent']:.4f}" + r"""} & \textbf{""" + f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['mean_branch_ent']:.4f}" + r"""} & \textbf{""" + f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['pct_max_gt_095']:.2f}\\%" + r"""} & \textbf{""" + f"{sab['Treat_Lbtgd_080_ep10']['gate_audit']['L_std']:.3f}" + r"""}\\\bottomrule
\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-CF Baseline; Holm--Bonferroni)}\label{tab:archabl}\scriptsize
\begin{tabular}{lcccc}\toprule
Config (15ep @ 128, 3 seeds: 42/123/456) & \textit{val35} (P / S / L) & \textit{eval15} (P / S / L) & Seed Spread & vs.\ D (\textit{val35} LPIPS $p_H$)\\\midrule
B: MIRNet backbone only & 20.96 / 0.832 / 0.275 & 19.26 / 0.780 / 0.288 & --- & $8.15{\times}10^{-10}$* (34/35)\\
C: Sequential (no AFF) & 20.37 / 0.822 / 0.250 & 19.18 / 0.781 / 0.261 & 2.19 dB range & unstable baseline\\
\textbf{D: Full Hybrid (with AFF)} & \textbf{20.99 / 0.836 / 0.225} & \textbf{19.23 / 0.789 / 0.244} & --- & --- (reference)\\
E: Curve-free + AFF & 21.23 / 0.837 / 0.234 & 19.30 / 0.788 / 0.249 & $\pm 0.14$ dB std & $1.27{\times}10^{-3}$* (26/35)\\
F: Uniform 1/3 Avg.\ fusion & 20.16 / 0.829 / 0.230 & 18.60 / 0.784 / 0.251 & $\pm 0.56$ dB std & $1.64{\times}10^{-4}$* (29/35)\\
G: $1{\times}1$ Concat fusion & 19.95 / 0.826 / 0.237 & 18.70 / 0.783 / 0.255 & $\pm 0.64$ dB std & $1.15{\times}10^{-8}$* (34/35)\\\bottomrule
\multicolumn{5}{p{0.96\textwidth}}{\textit{Notes:} D vs.\ B PSNR $+0.04$~dB ($p_H{=}0.942$, ns); D beats F/G PSNR by $+0.83/+1.04$~dB (F: 27/35, $p_H{=}1.04{\times}10^{-4*}$; G: 31/35, $p_H{=}1.92{\times}10^{-6*}$). Fig.~S1 \& full recipes in companion Supp.}
\end{tabular}\end{table*}

\subsection{Reversal Mechanism, Post-Hoc Probe \& Controls}
\textbf{Heavy-noise CNN reversal (Fig.~\ref{fig:shift} \& Table~\ref{tab:routing}).} At $\sigma{=}0.03$--$0.05$ on both \textit{eval15} and $n{=}50$, \textit{HMIR\_Unbounded} beats \textit{HMIR\_Bounded080} ($\sigma{=}0.05$ \textit{eval15}: 16.88/0.311/0.769 vs.\ 16.39/0.288/0.850, 0/15, $p_H{=}1.46{\times}10^{-3}$). Even though \textit{HMIR\_Unbounded} remains $83.2\%$ saturated at $\sigma{=}0.05$ (Table~\ref{tab:routing}), hard switching onto the 32.21M denoiser avoids blending raw noise into restored features. By contrast, \textit{L\_RST}'s smaller 2.69M Stage-2 backbone keeps balanced 0.29--0.33 routing across arms.

\textit{Post-Hoc Probe (Table~\ref{tab:posthoc}) \& Controls (Table~\ref{tab:archabl}).} All three \textit{LOL-v2 Syn} checkpoints ($w_{\mathrm{gdiv}}{=}0.005$) collapsed identically ($98.91$--$98.95\%$ sat, $H{=}0.0059$--$0.0061$, $L_{\mathrm{std}}{=}0.262$--$0.263$). A single 10ep post-hoc $\mathcal{L}_{\mathrm{btgd}}$ fine-tune (lr=$2{\times}10^{-5}$) doubled $H$ ($0.0058{\to}0.0123$) and trimmed saturation modestly ($98.96\%{\to}97.80\%$), preserving clean PSNR ($+0.04$~dB) and $\sigma{=}0.05$ PSNR ($+0.05$~dB). This suggests gentle post-hoc schedules do not substantially reverse hardened gates; enabling $\mathcal{L}_{\mathrm{btgd}}$ from training start is preferable, though stronger/longer post-hoc schedules were not tested. Pre-CF 15ep controls (Table~\ref{tab:archabl}) confirm adaptive AFF beats uniform 1/3 and $1{\times}1$ concat ($+0.83/+1.04$~dB, $p_H{\le}1.04{\times}10^{-4}$) while tying backbone-only B PSNR ($p_H{=}0.942$).

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig05_qualitative_clean.png}
  \caption{Zoomed qualitative comparisons on LOL \textit{eval15} (\#146, \#780) and zero-overlap LOL-v2 \textit{strict-14} (\#00705): Raw Input, HybridMIRNet (32.56M), \textit{L\_RST} (2.89M), official Retinexformer (LOL-v1), and reference Ground Truth.}\label{fig:qual}
\end{figure*}

\section{Discussion and Limitations}
\textbf{Takeaway \& adaptive-$H_t$ hypothesis.} Illumination supervision fixes flat $L$ maps ($4.8\times$ std); unbounded negative-MI gating collapses both Transformers ($94.0$--$98.9\%$) and CNNs ($87.3$--$88.6\%$); bounded entropy $\mathcal{L}_{\mathrm{btgd}}$ ($H_t{=}0.80$) prevents saturation ($0.00$--$0.23\%$), lowers cross-seed variance, and improves moderate-to-high noise robustness on \textit{L\_RST}. Coupled with the CNN denoiser-routing reversal (Fig.~\ref{fig:shift}), these results motivate \textit{input-adaptive, noise-conditioned entropy targets} (high $H_t$ on clean/textured scenes; sharper denoiser routing at high $\sigma$) as a principled next step.

\textbf{Limitations.} (1)~\textit{Backbone \& noise dependence:} \textit{HMIR\_Unbounded} beats $\mathcal{L}_{\mathrm{btgd}}$ at $\sigma{=}0.03$--$0.05$ (Table~\ref{tab:hmirnoise}), and \textit{IsupOnly} wins $\sigma{=}0.01$--$0.02$ SSIM on \textit{L\_RST} and clean \textit{val35} SSIM/LPIPS on HybridMIRNet. (2)~\textit{Image- vs.\ seed-level power:} tests pair images across 3-seed means; $+0.25$~dB at $\sigma{=}0.05$ is smaller than \textit{IsupOnly} seed std ($\pm 0.36$~dB), and HybridMIRNet used one seed (s42). (3)~\textit{Post-hoc scope:} Table~\ref{tab:sota} used $w_{\mathrm{gdiv}}{=}0.005$; only one 10ep post-hoc schedule was tested. (4)~\textit{Small strict-14 ($n{=}14$):} full training on overlap-free \textit{LOL-v2 Real} (689 pairs) remains future work. (5)~\textit{Compute gap:} \textit{L\_RST} uses $2.7$--$5.9\times$ more GMACs than~\cite{cai2023retinexformer,yan2025hvicidnet,feijoo2025darkir}. (6)~\textit{Short-budget LOL-v1:} trails long-schedule Transformers and ICCV'25 CWNet~\cite{zhang2025cwnet}; \textit{LOL-v2 Syn} ensemble trails DPEC~\cite{wang2025dpec} by 0.20~dB GT-mean.

\section{Conclusion}
We diagnosed illumination-map collapse and fusion-gate saturation under uniform final-epoch protocols. Proposition~1 proves unbounded $\mathcal{L}_{\mathrm{gdiv}}$ places its unique optimum at balanced one-hot gates and establishes optimum-manifold existence for bounded entropy targets. $\mathcal{L}_{\mathrm{btgd}}$ ($H_t{=}0.80$) cuts saturation from $94.0\%{\to}0.00\%$ on \textit{L\_RST} (15 Ep30 runs) and $87.3\%{\to}0.23\%$ on HybridMIRNet CNN (Ep20), improving moderate-to-high noise robustness on \textit{L\_RST} (""" + f"{eb}" + r"""/20 untouched \textit{eval15}, """ + f"{nb}" + r"""/20 $n{=}50$) while transparently characterizing mild-noise \textit{IsupOnly} wins, seed-level variance, and the $1.79\times$ CNN denoiser-routing reversal.

\section*{Acknowledgment \& AI Tool Disclosure}
\ifblind
\textbf{Use of AI Tools.} \textit{Google Gemini / Antigravity} assisted with drafting/editing prose, PDF/\LaTeX{} formatting, and plotting/evaluation scripts. \textit{Anthropic Claude} provided simulated peer-review critique of earlier drafts. All designs, runs, math checks, and claims were verified by the authors.
\else
\textbf{Acknowledgment.} Compute was provided by CSE Dept., IIIT Sonepat, India. \textbf{Use of AI Tools.} \textit{Google Gemini / Antigravity} assisted with drafting/editing prose, PDF/\LaTeX{} formatting, and plotting/evaluation scripts. \textit{Anthropic Claude} provided simulated peer-review critique of earlier drafts. All designs, runs, math checks, and claims were verified by the authors.
\fi

\bibliographystyle{IEEEtran}
\bibliography{references}
\end{document}
"""

with open("paper/main_final.tex", "w", encoding="utf-8") as f:
    f.write(tex)

with open("paper/compile_notes_final.txt", "w", encoding="utf-8") as f:
    f.write("""Overleaf / IEEEtran Compilation Notes — Flagship 8-Page Paper_FINAL_IEEE
========================================================================
1. Upload to Overleaf (compiler: pdfLaTeX):
   - paper/main_final.tex
   - paper/references.bib  (all 22 cited entries verified in strict [1..22] order)
   - paper_figures/focused/fig01_arch_simple.png
   - paper_figures/focused/fig_lolv2syn_frontier.png
   - Results/phase2_diag_btgd.png
   - paper_figures/focused/btgd_ht_curve_clean.png
   - paper_figures/focused/fig_multinoise_n50.png
   - paper_figures/focused/fig_cross_arch_comparison.png
   - paper_figures/focused/fig_hmir_noise_shift.png
   - paper_figures/focused/fig05_qualitative_clean.png
2. Toggle line 5: \\blindtrue (double-blind review) / \\blindfalse (camera-ready).
3. Companion Supplementary PDFs (Tables S1-S7, Figs. S1-S2):
   - Paper_Focused_IEEE_supp.pdf / Paper_Focused_IEEE_supp_blind.pdf
4. Strict 6-page alternative (untouched):
   - Paper_Focused_IEEE.pdf / Paper_Focused_IEEE_blind.pdf / paper/main.tex
5. Pre-submission checklist:
   - Compile main_final.tex on Overleaf & confirm exact page limit of target IEEE venue.
   - Run iThenticate similarity check & faculty advisor review.
   - Optional: merge completed Kaggle 2xT4 runs (LOL-v2 Syn L_btgd & LOL-v2 Real 689).
""")
print("Synced paper/main_final.tex and paper/compile_notes_final.txt!")
