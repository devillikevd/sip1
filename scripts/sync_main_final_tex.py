"""Generate synced Overleaf-ready 8-page paper/main_final.tex (v3 — Reframed Major Revision).

Mirrors Paper_FINAL_IEEE.pdf dynamically from verified JSONs:
- Title: Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement:
  When Bounded Entropy Helps—and When It Does Not
- 8 figures (Fig. 1-8), 11 tables (I-XI), 22 verified BibTeX citations in strict [1..22] order.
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
gb = load_j("Results/gate_bimodal_entropy_bins.json")
cf = load_j("Results/cf_ablation_and_saturation.json")["cf_single_term_ablation_lrst_20ep"]
cpg = load_j("Results/causal_gate_and_pg_noise.json")
ss = load_j("Results/phase4_samesplit_sota.json")
rf_off = load_j("Results/phase4_official_retinexformer.json")["Retinexformer_LOLv1_Official"]["eval15"]["standard"]
syn = load_j("Results/lolv2syn_multiseed_1x_audit.json")

cl, e15n, n50n, hme15 = ep["lrst_ep30_clean"], ep["lrst_ep30_eval15_noise"], ep["lrst_ep30_n50_noise"], ep["hmir_eval15_noise"]
hr = lambda a: f"{min(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}--{max(r['val35']['pixel_ent'] for r in cl[a]['per_seed']):.3f}"
sr = lambda a: f"{min(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}--{max(r['val35']['pct_max_gt_095'] for r in cl[a]['per_seed']):.2f}\\%"
fp = lambda p: f"${f'{p:.2e}'.split('e')[0]}\\times 10^{{{int(f'{p:.2e}'.split('e')[1])}}}$" if p < 1e-2 else f"{p:.3f}"

eb = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
er = sum(1 for t in e15n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)
nb = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] > 0)
nr = sum(1 for t in n50n["wilcoxon_holm_20"] if t["sig_005"] and t["diff"] < 0)

std_ratio = e15n["summary"]["Bounded055"]["0.05"]["psnr"]["std"] / e15n["summary"]["Bounded080"]["0.05"]["psnr"]["std"]
var_ratio = std_ratio ** 2
ema_p = float(np.mean([syn["models_1x"][k]["standard"]["psnr"] for k in syn["seeds"]]))
ema_gp = float(np.mean([syn["models_1x"][k]["gt_mean"]["psnr"] for k in syn["seeds"]]))

rf40, sn40 = ss["retinexformer_SameSplit_40ep"], ss["snrnet_SameSplit_40ep"]
rh_isup, rh_b80, hm_b80 = cl["IsupOnly"], cl["Bounded080"], hmir["HMIR_Bounded080"]

t3_rows = []
for ak, al in [("IsupOnly", "No gate loss (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "Mean 0.55 (0.08)"), ("Bounded080", "\\textbf{Mean 0.80 (0.08)}"), ("PerPixel055", "\\textbf{Per-Px 0.55 (0.08)}")]:
    mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
    t3_rows.append(f"{al} & {mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f} & {me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f} & {mv['pixel_ent']:.3f} [{hr(ak)}] & {mv['mean_branch_ent']:.3f} & {mv['pct_max_gt_095']:.2f}\\% & {mv['ws_std_mean']:.3f} \\\\")

ep30b = gb["lrst_val35_3seed_ep30"]
t4a_rows = [f"{bl} & {ep30b[bk]['pct_H_lt_005']:.1f}\\% & {ep30b[bk]['pct_H_lt_023']:.1f}\\% & {ep30b[bk]['pct_H_023_055']:.1f}\\% & {ep30b[bk]['pct_H_055_080']:.1f}\\% & {ep30b[bk]['pct_H_080_100']:.1f}\\% & {ep30b[bk]['pct_H_ge_100']:.1f}\\% \\\\"
            for bk, bl in [("IsupOnly", "No gate loss"), ("Unbounded", "Unbounded"), ("Mean055", "Mean 0.55"), ("Mean080", "Mean 0.80"), ("PerPixel055", "Per-Px 0.55")]]
t4b_rows = [f"{cl_lbl} & {cf[ck]['psnr']:.2f} / {cf[ck]['ssim']:.4f} / {cf[ck]['lpips']:.4f} & {cf[ck]['L_std']:.4f} & {cf[ck]['pixel_ent']:.3f} & {cf[ck]['pct_max_gt_095']:.1f}\\% \\\\"
            for ck, cl_lbl in [("CF_0_Base", "0: Base (no extra terms)"), ("CF_1_IsupOnly", "1: +Illum.\\ sup."), ("CF_2_SNR_AttnOnly", "2: +SNR attn.\\ only"), ("CF_3_GDivOnly", "3: +Unbounded $\\mathcal{L}_{\\mathrm{gdiv}}^*$"), ("CF_4_Full", "4: All terms combined$^*$")]]

wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
wt50 = {t["test"]: t for t in n50n["wilcoxon_holm_20"]}
t5_rows = []
for ref, rl in (("Unbounded", "Unbnd."), ("IsupOnly", "No-loss")):
    for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
        ep_, es_ = wt15[f"B080 vs {ref} s={sv} PSNR"], wt15[f"B080 vs {ref} s={sv} SSIM"]
        np_, ns_ = wt50[f"B080 vs {ref} s={sv} PSNR"], wt50[f"B080 vs {ref} s={sv} SSIM"]
        bm_p, bm_s = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"], e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
        fl = lambda x: "*" if x["sig_005"] else " ns"
        t5_rows.append(f"$\\sigma{{=}}{sv}$ {rl} & {bm_p:.2f} / {bm_s:.3f} & {ep_['diff']:+.3f} ({fp(ep_['p_holm'])}{fl(ep_)}) & {es_['diff']:+.4f} ({fp(es_['p_holm'])}{fl(es_)}) & {np_['diff']:+.3f} ({np_['wins']}, {fp(np_['p_holm'])}{fl(np_)}) & {ns_['diff']:+.4f} ({ns_['wins']}, {fp(ns_['p_holm'])}{fl(ns_)}) \\\\")

t6_rows = [f"{al} & {e15n['summary'][ak]['0.05']['psnr']['mean']:.2f}$\\pm${e15n['summary'][ak]['0.05']['psnr']['std']:.2f} & {e15n['summary'][ak]['0.05']['ssim']['mean']:.4f}/{e15n['summary'][ak]['0.05']['lpips']['mean']:.3f}/{e15n['summary'][ak]['0.05']['de76']['mean']:.2f} & {n50n['summary'][ak]['0.05']['psnr']['mean']:.2f}$\\pm${n50n['summary'][ak]['0.05']['psnr']['std']:.2f} & {n50n['summary'][ak]['0.05']['ssim']['mean']:.4f}/{n50n['summary'][ak]['0.05']['lpips']['mean']:.3f} \\\\"
           for ak, al in [("IsupOnly", "No-loss (0.0\\%)"), ("Unbounded", "Unbnd. (94.0\\%)"), ("Bounded055", "Mean 0.55 (24.2\\%)"), ("Bounded080", "\\textbf{Mean 0.80 (0.0\\%)}"), ("PerPixel055", "Per-Px 0.55 (0.03\\%)")]]

t7_rows = [f"{al} & {hmir[ak]['val35']['psnr']:.2f} / {hmir[ak]['val35']['ssim']:.4f} / {hmir[ak]['val35']['lpips']:.4f} / {hmir[ak]['val35']['de76']:.2f} & {hmir[ak]['eval15']['psnr']:.2f} / {hmir[ak]['eval15']['ssim']:.4f} / {hmir[ak]['eval15']['lpips']:.4f} / {hmir[ak]['eval15']['de76']:.2f} & {hmir[ak]['val35']['pixel_ent']:.3f} & {hmir[ak]['val35']['mean_branch_ent']:.3f} & {hmir[ak]['val35']['pct_max_gt_095']:.2f}\\% / {hmir[ak]['eval15']['pct_max_gt_095']:.2f}\\% & {float(np.mean(hmir[ak]['val35']['ws_std'])):.3f} \\\\"
           for ak, al in [("HMIR_IsupOnly", "No gate loss (0.00)"), ("HMIR_Unbounded", "Unbounded (0.05)"), ("HMIR_Bounded080", "\\textbf{Bounded 0.80 (0.08)}")]]

ht50 = {t["test"]: t for t in hm_n50["wilcoxon_holm"]}
ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
t8_rows = []
for sp_lbl, sm, hd in [("n=50", hm_n50["summary"], ht50), ("e15", hme15["summary"], ht15)]:
    for sv in ("0.0", "0.01", "0.03", "0.05"):
        fm = lambda a: f"{sm[a][sv]['psnr']:.2f} / {sm[a][sv]['ssim']:.3f} / {sm[a][sv]['lpips']:.3f}"
        tu = hd[f"B080 vs HMIR_Unbounded s={sv} SSIM"]
        ti = hd[f"B080 vs HMIR_IsupOnly s={sv} " + ("PSNR" if sv in ("0.0", "0.01") else "SSIM")]
        t8_rows.append(f"$\\sigma{{=}}{sv}$ ({sp_lbl}) & {fm('HMIR_IsupOnly')} & {fm('HMIR_Unbounded')} & {fm('HMIR_Bounded080')} & {'B$>$U' if tu['diff']>0 else 'U$>$B'} S ({fp(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'}) & {'B$>$N' if ti['diff']>0 else 'N$>$B'} {'P' if sv in ('0.0','0.01') else 'S'} ({fp(ti['p_holm'])}{'*' if ti['sig_005'] else ' ns'}) \\\\")

lpg, hpg = cpg["lrst_ep30_pg_eval15"]["summary"], cpg["hmir_ep20_pg_eval15"]["summary"]
lpt = {t["test"]: t for t in cpg["lrst_ep30_pg_eval15"]["wilcoxon_holm_18"]}
hpt = {t["test"]: t for t in cpg["hmir_ep20_pg_eval15"]["wilcoxon_holm_18"]}
t9_rows = []
for rk, rl in [("PG_low", "Low"), ("PG_med", "Med"), ("PG_high", "High")]:
    tu = lpt[f"B080 vs Unbounded {rk} SSIM"]
    t9_rows.append(f"RH-2.9M {rl} & {lpg['IsupOnly'][rk]['psnr']:.2f}/{lpg['IsupOnly'][rk]['ssim']:.3f} & {lpg['Unbounded'][rk]['psnr']:.2f}/{lpg['Unbounded'][rk]['ssim']:.3f} & {lpg['Bounded080'][rk]['psnr']:.2f}/{lpg['Bounded080'][rk]['ssim']:.3f} & B$>$U S ({fp(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'}) \\\\")
for rk, rl in [("PG_low", "Low"), ("PG_med", "Med"), ("PG_high", "High")]:
    tu = hpt[f"B080 vs HMIR_Unbounded {rk} SSIM"]
    t9_rows.append(f"HMIR-33M {rl} & {hpg['HMIR_IsupOnly'][rk]['psnr']:.2f}/{hpg['HMIR_IsupOnly'][rk]['ssim']:.3f} & {hpg['HMIR_Unbounded'][rk]['psnr']:.2f}/{hpg['HMIR_Unbounded'][rk]['ssim']:.3f} & {hpg['HMIR_Bounded080'][rk]['psnr']:.2f}/{hpg['HMIR_Bounded080'][rk]['ssim']:.3f} & {'B$>$U' if tu['diff']>0 else 'U$>$B'} S ({fp(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'}) \\\\")

intv = cpg["intervention_eval15"]
t10_rows = []
for lbl, src, ak in [
    ("HMIR-33M No gate loss", intv["hmir_ep20_s42"], "HMIR_IsupOnly"),
    ("HMIR-33M Bounded 0.80", intv["hmir_ep20_s42"], "HMIR_Bounded080"),
    ("\\textbf{HMIR-33M Unbounded}", intv["hmir_ep20_s42"], "HMIR_Unbounded"),
    ("RH-2.9M No gate loss (s42)", intv["lrst_ep30_s42"], "IsupOnly"),
    ("RH-2.9M Bounded 0.80 (s42)", intv["lrst_ep30_s42"], "Bounded080"),
    ("\\textbf{RH-2.9M Unbounded (s42)}", intv["lrst_ep30_s42"], "Unbounded"),
]:
    g = src[ak]["gauss_0.05"]
    s_ = [g["force_raw"]["psnr"], g["force_backbone"]["psnr"], g["force_illum"]["psnr"]]
    t10_rows.append(f"{lbl} & {g['natural']['psnr']:.2f} & {g['force_uniform']['psnr']:.2f} & {s_[0]:.2f} & {s_[1]:.2f} & {s_[2]:.2f} & {max(s_)-min(s_):.2f} dB \\\\")

tex = r"""% Flagship 8-Page IEEE Conference Manuscript (v3 — Reframed Major Revision, Overleaf-ready)
% Mirrors Paper_FINAL_IEEE.pdf (8 figures, Tables I-XI, 22 verified citations in strict [1..22] order).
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

\begin{document}
\title{Diagnosing Gate Collapse in Multi-Stream Low-Light Enhancement:\\When Bounded Entropy Helps---and When It Does Not}
\ifblind
\author{\IEEEauthorblockN{Anonymous Authors}\IEEEauthorblockA{Double-blind review submission}}
\else
\author{\IEEEauthorblockN{Vyom Dubey, Vijendra, and Gautam}
\IEEEauthorblockA{\textit{Department of Computer Science and Engineering}, IIIT Sonepat, Haryana, India\\
dubeyvyom26@gmail.com \quad | \quad Code: \url{https://github.com/devillikevd/sip1}}}
\fi
\maketitle

\begin{abstract}
Multi-stream low-light enhancement networks combine Retinex conditioning with deep restoration backbones via learned spatial fusion gates. When regularized with negative mutual information---an objective well known from clustering and mixture-of-experts routing to favor confident, balanced assignments---these gates collapse into near-binary switches, while unsupervised illumination maps flatten to scalars. We evaluate bounded target-entropy regularization against unbounded and unregularized baselines under uniform final-epoch rules across 15 three-seed Restormer-hybrid runs (2.89M params, Epoch~30) and a 32.56M CNN (Epoch~20), adding realistic Poisson-Gaussian noise and causal gate-intervention tests. Target entropy $H_t{=}0.80$ drops near-one-hot saturation from $94.0\%{\to}0.00\%$ and $87.3\%{\to}0.23\%$, winning """ + f"{nb}" + r"""/20 tests on $n{=}50$ and """ + f"{eb}" + r"""/20 on held-out \textit{eval15} across all five Gaussian noise levels (and cutting heavy Poisson-Gaussian seed std to $\pm 0.03$~dB on the Transformer hybrid). However, clean PSNR varies by ${\le}0.1$~dB, mild noise favors unregularized gates, and on the 32.56M CNN unbounded hard gating outperforms bounded entropy under heavy Gaussian and Poisson-Gaussian noise ($+0.49$ to $+0.52$~dB). Causal forced-gate interventions show hard gating induces training-time branch independence rather than pure denoiser routing, clarifying when gate saturation actually hurts versus helps.
\end{abstract}

\begin{IEEEkeywords}
Low-light enhancement, gate collapse, mutual information, entropy regularization, causal intervention.
\end{IEEEkeywords}

\section{Introduction}
Multi-stream low-light image enhancement (LLIE) architectures combine physical Retinex priors~\cite{land1977retinex,guo2017lime} with deep restoration backbones~\cite{zamir2020mirnet,zamir2022restormer} to lift exposure while suppressing noise. Because auxiliary streams are typically supervised only indirectly via final reconstruction loss, two internal pathologies remain hidden behind competitive benchmark PSNR: auxiliary illumination maps flatten to nearly constant scalars, and adaptive fusion gates either stay nearly uniform or saturate into hard binary switches.

Our initial gate diversity loss penalized negative mutual information between pixel location and branch selection. Consistent with prior results in discriminative clustering~\cite{krause2010rim,hu2017imsat} and mixture-of-experts (MoE) routing~\cite{shazeer2017moe,fedus2022switch}, maximizing mutual information biases assignments toward confident, balanced one-hot switching. Even a small penalty weight (0.005) saturates $98.9\%$ of pixels after prolonged training. This paper asks a focused empirical question: \textit{when does preventing gate saturation actually improve restoration, and when does it hurt?}

Rather than overclaiming universal gains from a new loss, we present a diagnostic study grounded in uniform final-epoch evaluation, MD5 leakage audits, realistic shot-and-read noise, and causal interventions. Our contributions are threefold:
\begin{itemize}
  \item \textbf{Prior-art-grounded collapse analysis:} Connecting negative mutual-information gating to RIM~\cite{krause2010rim}, IMSAT~\cite{hu2017imsat}, and MoE balancing~\cite{shazeer2017moe,fedus2022switch}, we characterize its unique balanced one-hot optimum and verify optimum-manifold existence for bounded target-entropy objectives.
  \item \textbf{Controlled cross-architecture \& realistic-noise study:} Across 15 uniform-Epoch-30 runs on a 2.89M Restormer-hybrid, 3 Epoch-20 runs on a 32.56M CNN, Gaussian noise ($\sigma{=}0.01$--$0.08$), and Poisson-Gaussian shot+read noise, we show bounded entropy cuts saturation ($94.0\%{\to}0.00\%$, $87.3\%{\to}0.23\%$) and stabilizes the compact Transformer hybrid under heavy noise while yielding mixed or reversed outcomes on clean/mild-noise inputs and the larger CNN.
  \item \textbf{Causal gate-intervention evidence:} Overriding spatial gate logits at inference refutes our initial correlational denoiser-routing explanation: hard gating keeps every individual branch standalone-robust (0.78~dB spread on the CNN vs.\ $-5.95$~dB single-branch collapse without gate loss), indicating a training-time branch-independence effect.
\end{itemize}

\section{Related Work}
\textit{Retinex \& Multi-Stream LLIE.} Retinex theory~\cite{land1977retinex} and LIME~\cite{guo2017lime} estimate illumination analytically, while RetinexNet~\cite{wei2018retinexnet}, KinD~\cite{zhang2019kind}, and URetinex-Net~\cite{wu2022uretinex} learn decomposition or unfolding networks. Zero-DCE~\cite{guo2020zerodce} and Zero-DCE++~\cite{li2022zerodcepp} regress lightweight quadratic curves without multi-scale denoising. Modern backbones include MIRNet~\cite{zamir2020mirnet}, MIRNet-v2~\cite{zamir2023mirnetv2}, Restormer~\cite{zamir2022restormer}, SNR-Net~\cite{xu2022snrnet}, Retinexformer~\cite{cai2023retinexformer}, RetinexMamba~\cite{bai2024retinexmamba}, HVI-CIDNet~\cite{yan2025hvicidnet}, DarkIR~\cite{feijoo2025darkir}, and CWNet~\cite{zhang2025cwnet}; generative baselines~\cite{jiang2021enlightengan,hou2023gsad} address unpaired enhancement.

\textit{Information-Theoretic \& Routing Regularizers.} Maximizing mutual information between inputs and discrete assignments---via marginal entropy minus conditional entropy---is classical in discriminative clustering (RIM~\cite{krause2010rim}, IMSAT~\cite{hu2017imsat}), where confident, balanced clusterings are desirable. Similarly, sparsely-gated MoE~\cite{shazeer2017moe} and Switch Transformers~\cite{fedus2022switch} combine hard top-$k$ routing with load-balancing penalties to prevent expert collapse. For continuous \textit{image fusion}, however, confident one-hot switching can discard complementary features---yet, as our causal test reveals, it can also act as implicit branch-independence regularization.

\section{Method and Collapse Analysis}
\subsection{Dual Multi-Stream Architectures}
Both networks share four-stage Retinex conditioning and three-branch adaptive feature fusion (AFF, Fig.~\ref{fig:arch}): \textbf{HMIR-33M} (32,561,699 params; 32.21M Stage-2 MIRNet CNN~\cite{zamir2020mirnet}, 74.3K Stage~1) and \textbf{RH-2.9M} (2,892,427 params, $11.3\times$ smaller; 2.69M Stage-2 three-scale Restormer U-Net~\cite{zamir2022restormer}, 44.4K Stage~1, $\mathrm{dim}{=}48$, blocks $(2,3,4)$, heads $(2,4,8)$). Given $I{\in}[0,1]^{3\times H\times W}$, Stage~1 emits illumination $L$ and eight quadratic curves, producing conditioned image $I_{il}$ and 64-ch features $F_{il}$; Stage~2 restores $I_{il}$ to $(I_m,F_m)$; Stage~3 merges $(F_o,F_m,F_{il})$ via AFF softmax weights $W_s{\in}[0,1]^{3\times H\times W}$ ($\sum_b W_{s,b}{=}1$); Stage~4 adds residual $\Delta I$ to $I_m$.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig01_arch_simple.png}
  \caption{Four-stage multi-stream architecture shared by HybridMIRNet (HMIR-33M: 32.56M total, 32.21M Stage-2 CNN) and Restormer-hybrid (RH-2.9M: 2.89M total, 2.69M Stage-2 Restormer U-Net): Stage~1 estimates $L$ and 8 curves; Stage~2 restores $I_{il}$; Stage~3 fuses raw, backbone, and illumination streams via SNR-guided adaptive feature fusion (AFF); Stage~4 predicts residual $\Delta I$.}\label{fig:arch}
\end{figure*}

\subsection{Illumination Supervision and SNR Gate Prior}
Without explicit supervision, Stage~1 collapses $L$ toward a near-constant scalar (\textit{val35} std $0.0098$). We add Retinex illumination supervision and an auxiliary curve anchor:
\begin{align}
  \mathcal{L}_{\mathrm{isup}} &= \bigl\| L - \operatorname{clamp}\!\bigl(B_9(\max_c I)/(B_9(\max_c I_{\mathrm{gt}})+0.05),\,0.02,\,1\bigr) \bigr\|_1,\\
  \mathcal{L}_{\mathrm{iaux}} &= \| I_{il} - I_{\mathrm{gt}} \|_1, \qquad M_{\mathrm{snr}} = \frac{s}{s+1},
\end{align}
where $B_9$ is a $9{\times}9$ reflect box blur (target detached) and $s{=}B_5(Y)/(|Y{-}B_5(Y)|{+}10^{-3})$ supplies a local SNR prior to AFF.

\subsection{Negative-MI Gating and Bounded Entropy Objectives}
Our initial diversity loss $\mathcal{L}_{\mathrm{gdiv}}{=}\mathbb{E}_p[H(W_s|p)]{-}H(\mu_W)$ is the negative mutual information of RIM~\cite{krause2010rim}/IMSAT~\cite{hu2017imsat}, where $\mu_W$ is the spatial-batch mean branch vector and $H$ is Shannon entropy in nats ($W_s$ clamped to $[10^{-6},1]$). We compare it with bounded target-entropy $\mathcal{L}_{\mathrm{btgd}}$ and per-pixel $\mathcal{L}_{\mathrm{btgd,px}}$:
\begin{align}
  \mathcal{L}_{\mathrm{btgd}} &= \bigl(\mathbb{E}_p[H(W_s|p)] - H_t\bigr)^2 - H(\mu_W),\\
  \mathcal{L}_{\mathrm{btgd,px}} &= \mathbb{E}_p\bigl[(H(W_s|p) - H_t)^2\bigr] - H(\mu_W).
\end{align}

\noindent\fbox{\parbox{0.96\columnwidth}{\footnotesize
\textbf{Analysis 1 (Collapse Mechanism \& Optimum Manifold).} For $K{=}3$ softmax branches, recalling the classical negative-MI property~\cite{krause2010rim,hu2017imsat}: (i)~\textit{Unbounded optimum:} Since $H(W_s|p){\ge}0$ (eq.\ iff one-hot) and $H(\mu_W){\le}\ln 3$ (eq.\ iff $\mu_W{=}1/3$ by Gibbs' inequality), $\mathcal{L}_{\mathrm{gdiv}}$ attains its unique global minimum $-\ln 3{\approx}-1.099$ strictly at $1/3$-balanced one-hot gates (below 2-way 50/50 at $-0.406$ and uniform at $0.000$), biasing optimization toward hard switching. (ii)~\textit{Bounded optimum \& existence:} For any target $H_t{\in}[0,\ln 3]$, both $(\mathbb{E}_p[H]{-}H_t)^2{\ge}0$ and $-H(\mu_W){\ge}-\ln 3$ minimize at $\mathbb{E}_p[H]{=}H_t$, $\mu_W{=}1/3$, raising one-hot gates above the optimum ($-0.796$ at $H_t{=}0.55$; $-0.459$ at $0.80$). By the Intermediate Value Theorem, there exists $p^*{=}(a,b,b)$ with $a{+}2b{=}1$ and $H(p^*){=}H_t$; cyclically permuting $(a,b,b),(b,a,b),(b,b,a)$ over 3 equal pixel subsets achieves $H(W_s|p){=}H_t$ $\forall p$ and $\mu_W{=}1/3$, so $-\ln 3$ is genuinely attained for both $\mathcal{L}_{\mathrm{btgd}}$ and $\mathcal{L}_{\mathrm{btgd,px}}$. \textit{Note:} Unlike mean-entropy $\mathcal{L}_{\mathrm{btgd}}$, per-pixel $\mathcal{L}_{\mathrm{btgd,px}}$ penalizes every pixel directly. We make no distributional assumption (e.g., bimodal mixtures) and report empirical pixel-entropy histograms directly in Table~\ref{tab:bins}.}}

\section{Experimental Setup and Protocols}
\textit{Datasets \& MD5 Audit.} On \textbf{LOL-v1}, we split \textit{our485} into 450 train / 35 validation (\textit{val35}) and hold out \textit{eval15}. MD5 auditing finds 86/100 \textit{LOL-v2 Real} test pairs share exact files with \textit{our485}, leaving \textbf{14 zero-overlap pairs (\textit{strict-14})}. Internally, \textit{LOL-v2 Real} (689/100) and \textit{LOL-v2 Synthetic} (900/100) have 0/100 overlap.

\textit{Controlled Recipes \& Weight Confound Disclosure.} All 15 \textbf{RH-2.9M} runs train 30 epochs @ $128{\times}128$ (bs=$4{\times}2$, AdamW lr=$3{\times}10^{-4}$, cosine$\to 10^{-6}$, 2ep warmup, FP16, seeds $\{42,123,456\}$) using \textbf{L1 (1.0) + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$}, sharing $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$, with gate weights \textbf{$w_{\mathrm{gdiv}}{=}0.00$ (No gate loss), $0.05$ (Unbounded), and $0.08$ (Bounded 0.55, 0.80, and Per-Pixel 0.55)}. \textbf{HMIR-33M} uses identical loss weights for 20 epochs @ $128{\times}128$ (bs=$2{\times}4$, grad-ckpt, lr=$2{\times}10^{-4}$, s42). \textit{Important caveat:} the gate weight differs between Unbounded (0.05) and Bounded (0.08), so a matched weight sweep remains open (Section~VI).

\textit{Uniform Final-Epoch \& Statistical Unit.} All 15 RH-2.9M runs are evaluated at final \textbf{Epoch~30}, and all 3 HMIR-33M runs at final \textbf{Epoch~20} (identical to best). Pairwise comparisons use two-sided Wilcoxon signed-rank tests with family-wise Holm--Bonferroni correction ($p_H$) \textbf{across images} (3-seed mean per image). Because $n{=}3$ seeds is small, image-level $p_H$ values do \textit{not} imply seed-level significance; cross-seed $\pm$std and per-seed numbers are reported explicitly.

\textit{Companion Supplement.} Per-seed breakdowns, full 20-/24-test tables, and the prolonged-training \textit{LOL-v2 Synthetic} context (excluded here because its $w_{\mathrm{gdiv}}{=}0.005$ checkpoints are $98.9\%$ saturated) appear in \textit{Paper\_Focused\_IEEE\_supp.pdf} (Tables~S1--S7, Figs.~S1--S2).

\begin{table*}[t]\centering
\caption{Direct LOL-v1 Comparison --- Short-Budget Controlled Split (450/35/15) vs.\ Full-485 Published Baselines}\label{tab:lolv1}\scriptsize
\begin{tabular}{lccccc}\toprule
Method (Source / Schedule) & Params & GMACs@$256^2$ & \textit{val35} (P / S / L) & LOL-v1 \textit{eval15} (P / S / L) & Protocol / Split\\\midrule
SNR-Net~\cite{xu2022snrnet} (40ep, local run) & 4.01M$^*$ & 26.35 & """ + f"{sn40['val35']['standard']['psnr']:.2f} / {sn40['val35']['standard']['ssim']:.4f} / {sn40['val35']['standard']['lpips']:.4f} & {sn40['eval15']['standard']['psnr']:.2f} / {sn40['eval15']['standard']['ssim']:.4f} / {sn40['eval15']['standard']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
Retinexformer~\cite{cai2023retinexformer} (40ep, local) & 1.61M & 15.57 & """ + f"{rf40['val35']['standard']['psnr']:.2f} / {rf40['val35']['standard']['ssim']:.4f} / {rf40['val35']['standard']['lpips']:.4f} & {rf40['eval15']['standard']['psnr']:.2f} / {rf40['eval15']['standard']['ssim']:.4f} / {rf40['eval15']['standard']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
HMIR-33M Bounded 0.80 (20ep, s42) & 32.56M & ---$^\dagger$ & """ + f"{hm_b80['val35']['psnr']:.2f} / {hm_b80['val35']['ssim']:.4f} / {hm_b80['val35']['lpips']:.4f} & {hm_b80['eval15']['psnr']:.2f} / {hm_b80['eval15']['ssim']:.4f} / {hm_b80['eval15']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
RH-2.9M No gate loss (30ep, 3s) & 2.89M & 42.75 & """ + f"{rh_isup['val35_mean']['psnr']:.2f} / {rh_isup['val35_mean']['ssim']:.4f} / {rh_isup['val35_mean']['lpips']:.4f} & {rh_isup['eval15_mean']['psnr']:.2f} / {rh_isup['eval15_mean']['ssim']:.4f} / {rh_isup['eval15_mean']['lpips']:.4f}" + r""" & Same 450/35/15 split\\
\textbf{RH-2.9M Bounded 0.80 (30ep, 3s)} & \textbf{2.89M} & \textbf{42.75} & \textbf{""" + f"{rh_b80['val35_mean']['psnr']:.2f} / {rh_b80['val35_mean']['ssim']:.4f} / {rh_b80['val35_mean']['lpips']:.4f}" + r"""} & \textbf{""" + f"{rh_b80['eval15_mean']['psnr']:.2f} / {rh_b80['eval15_mean']['ssim']:.4f} / {rh_b80['eval15_mean']['lpips']:.4f}" + r"""} & \textbf{Same 450/35/15 split}\\
CWNet~\cite{zhang2025cwnet} (ICCV'25, pub.) & --- & --- & --- & 23.60 / 0.850 / --- & Full-485 published$^\ddagger$\\
\textbf{Retinexformer~\cite{cai2023retinexformer} (official ckpt)} & \textbf{1.61M} & \textbf{15.57} & \textbf{---} & \textbf{""" + f"{rf_off['psnr']:.2f} / {rf_off['ssim']:.4f} / {rf_off['lpips']:.4f}" + r"""} & \textbf{Full-485 long sched.}\\\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} $^*$Default \texttt{nframes=5} SNR-Net uses 39.12M params; paper reports 4.01M. $^\dagger$HMIR-33M uses 508.3 GMACs @$600{\times}400$ (RH-2.9M: 156.6). $^\ddagger$CWNet~\cite{zhang2025cwnet} reports 23.60/0.850 on LOL-v1 (rounded from 0.8496); its official repository updates LOL-v2-Real to 21.65/0.8604 (LPIPS 0.0651), replacing the paper's earlier 27.39/0.901 entry. RH-2.9M beats 40ep baselines on the matched short split while trailing full-485 long schedules by 3.08--4.63~dB.}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_cross_arch_comparison.png}
  \caption{Cross-architecture overview on the controlled LOL-v1 450/35/15 split: RH-2.9M (30ep, 3 seeds) vs.\ HMIR-33M (20ep, s42). Unbounded negative-MI gating collapses both backbones ($94.0\%/87.3\%$ near-one-hot); bounded entropy ($H_t{=}0.80$) removes saturation ($0.00\%/0.23\%$) while clean PSNR changes stay within 0.1--0.3~dB.}\label{fig:crossarch}
\end{figure*}

\section{Experimental Results}
\subsection{LOL-v1 Benchmark Context \& Architecture Budget}
Table~\ref{tab:lolv1} places our short-budget models directly alongside both same-split baselines and full-485 published leaders---with no omitted comparisons. On the matched 450/35/15 split, RH-2.9M (30ep, 3-seed mean: """ + f"{rh_b80['eval15_mean']['psnr']:.2f}~dB / {rh_b80['eval15_mean']['ssim']:.4f} SSIM / {rh_b80['eval15_mean']['lpips']:.4f} LPIPS) outperforms 40ep Retinexformer~\\cite{{cai2023retinexformer}} ({rf40['eval15']['standard']['psnr']:.2f} / {rf40['eval15']['standard']['ssim']:.4f} / {rf40['eval15']['standard']['lpips']:.4f}) and 40ep SNR-Net~\\cite{{xu2022snrnet}} ({sn40['eval15']['standard']['psnr']:.2f} / {sn40['eval15']['standard']['ssim']:.4f} / {sn40['eval15']['standard']['lpips']:.4f}) on all three metrics, while requiring $2.7\\times$ more GMACs than Retinexformer (42.75 vs.\\ 15.57 @$256^2$). Against full-485 long-schedule models, RH-2.9M trails official Retinexformer ({rf_off['psnr']:.2f} / {rf_off['ssim']:.4f}) by 4.63~dB and ICCV'25 CWNet~\\cite{{zhang2025cwnet}} (23.60 / 0.850) by 3.08~dB." + r"""

\textit{Why LOL-v2 Synthetic Is Moved to the Supplement.} Our strongest 3-seed \textit{LOL-v2 Synthetic} model (""" + f"{ema_p:.2f}~dB standard / {ema_gp:.2f}~dB GT-mean, $1\\times$) was trained with unbounded $w_{{\\mathrm{{gdiv}}}}{{=}}0.005$ and audited at \\textbf{{98.91--98.95\\% saturation}} ($H{{=}}0.0059$--$0.0061$). Presenting a saturated run as headline evidence would contradict a paper evaluating saturation fixes; we therefore report it solely in Supp.\\ Table~S4 (and note a 10ep post-hoc bounded fine-tune at lr=$2{{\\times}}10^{{-5}}$ moved $H$ only $0.0058{{\\to}}0.0123$ and saturation $98.96\\%{{\\to}}97.80\\%$, leaving early-stage training as the practical regime)." + r"""

\begin{table}[t]\centering
\caption{Stage-by-Stage Model Breakdown \& MD5 Split Audit}\label{tab:breakdown}\scriptsize
\begin{tabular}{lccc}\toprule
Component / Split & HMIR-33M & RH-2.9M & Ratio / Audit\\\midrule
Stage 1 (Illum.\ + 8 curves) & 74,317 & 44,417 & $1.67\times$ smaller\\
Stage 2 (Denoising backbone) & 32,212,944 & 2,692,484 & $11.96\times$ smaller\\
Stage 3 (AFF + SNR fusion) & 198,723 & 112,563 & $1.77\times$ smaller\\
Stage 4 (Refinement head) & 75,715 & 42,963 & $1.76\times$ smaller\\
\textbf{Total Parameters} & \textbf{32,561,699} & \textbf{2,892,427} & \textbf{$11.26\times$ smaller}\\
Compute @$256^2$ (GMACs) & --- & 42.75 & $2.7\times$ vs.\ Retinexf.\\
Compute @$600{\times}400$ (GMACs) & 508.3 & 156.6 & $3.25\times$ lower\\
LOL-v1 (\textit{our485} / \textit{eval15}) & 450 tr / 35 val & 15 test & 0/15 MD5 overlap\\
\textbf{LOL-v2 Real vs.\ \textit{our485}} & \textbf{86/100 overlap} & \textbf{\textit{strict-14}} & \textbf{14 zero-overlap}\\
LOL-v2 Real (internal) & 689 train & 100 test & 0/100 MD5 overlap\\
LOL-v2 Syn (internal) & 850 tr / 50 val & 100 test & 0/100 MD5 overlap\\\bottomrule
\end{tabular}\end{table}

\textit{Summary of the Diagnostic Tension (Fig.~\ref{fig:crossarch}).} Across both architectures, unbounded negative-MI gating produces severe saturation ($94.0\%$ on RH-2.9M, $87.3\%$ on HMIR-33M), whereas $H_t{=}0.80$ removes saturation ($0.00\%$, $0.23\%$). Yet clean accuracy barely shifts (\textit{val35} PSNR within 0.06~dB on RH-2.9M; 0.21~dB on HMIR-33M). The remaining sections test when eliminating saturation helps---and when it unexpectedly backfires.

\begin{table*}[t]\centering
\caption{Uniform Final-Epoch (Epoch~30) Three-Seed Gate-Entropy Control on RH-2.9M ($128{\times}128$, LOL 450/35/15)}\label{tab:btgd}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 3 seeds; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ [range] & $H_\mu$ & $\max{>}0.95$ & $ws$ std\\\midrule
""" + "\n".join(t3_rows) + r"""\bottomrule
\multicolumn{7}{p{0.96\textwidth}}{\textit{Notes:} ALL 15 runs evaluated at exact final Epoch~30 (zero mixed checkpoint selection). Shared loss: L1 + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$, $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$ ($L_{\mathrm{std}}$ $0.0004{\to}0.065$). Note $w_{\mathrm{gdiv}}{=}0.05$ (Unbounded) vs.\ $0.08$ (Bounded) is unmatched; see Section~VI. Per-seed details in Supp.\ Table~S1.}
\end{tabular}\end{table*}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{phase2_diag_btgd.png}
  \caption{(a) Illumination map $L(x)$ distribution (40ep baseline vs.\ Retinex supervision: per-image std $0.0098{\to}0.0468$, $4.8\times$). (b) RH-2.9M spatial gate maps (R=Raw, G=Backbone, B=Illum, \textit{eval15} \#780) and \textit{val35} entropy histograms (s42; peak-\textit{val35} $H_t{=}0.80$ shows 0.796 vs.\ Ep30 0.795).}\label{fig:diag}
\end{figure*}

\subsection{Gate-Collapse Diagnosis \& Uniform Epoch-30 Control}
Table~\ref{tab:btgd} and Figs.~\ref{fig:diag}--\ref{fig:htcurve} evaluate Analysis~1 at uniform final Epoch~30. Every seed of unbounded $\mathcal{L}_{\mathrm{gdiv}}$ ($w_{\mathrm{gdiv}}{=}0.05$) collapses to near-binary switching (\textbf{$H{=}$""" + hr("Unbounded") + r"""}, $\max{>}0.95{=}$""" + sr("Unbounded") + r"""), reducing mean SSIM ($-0.0067$ \textit{val35}, $-0.0058$ \textit{eval15}) and raising LPIPS ($+0.0090/+0.0070$) relative to no gate loss. Conversely, leaving gates unregularized stays nearly uniform on every seed (\textbf{$H{=}$""" + hr("IsupOnly") + r"""}, $0.00\%$ sat, $ws$ std $0.016$).

Bounded $\mathcal{L}_{\mathrm{btgd}}$ tracks $H_t$ accurately across seeds (Mean~0.55: \textbf{""" + hr("Bounded055") + r"""}; Mean~0.80: \textbf{""" + hr("Bounded080") + r"""}, $H_\mu{=}1.098$). Empirically (Table~\ref{tab:bins}(a)), Mean~0.55 places $16.6\%$ of pixels at $H{<}0.05$ and $24.2\%$ below $H{=}0.23$, whereas Mean~0.80 eliminates near-one-hot pixels ($0.00\%$) and Per-Pixel~0.55 concentrates $98.0\%$ inside $[0.23,0.80)$ at a $-0.11$~dB clean \textit{val35} trade-off. Clean PSNR across all five arms differs by at most $0.17$~dB (\textit{val35}) and $0.09$~dB (\textit{eval15}).

\textit{Illumination Supervision Caveat (Table~\ref{tab:bins}(b)).} Supervising $L$ against a non-flat target naturally raises $L_{\mathrm{std}}$ ($0.0004{\to}0.0681$); this does not by itself prove broad utility. In our single-seed 20ep probe (s42), adding illumination supervision improved PSNR ($+0.26$~dB) and LPIPS ($-0.0128$) while slightly lowering SSIM ($-0.0009$). Multi-seed verification of illumination supervision remains future work.

\begin{table}[t]\centering
\caption{(a) Ep30 \textit{val35} Entropy Bins \& (b) 20ep Single-Term Probe}\label{tab:bins}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 8.4M px/s) & $H{<}.05$ & $H{<}.23$ & $[.23,.55)$ & $[.55,.80)$ & $[.80,1)$ & ${\ge}1.0$\\\midrule
""" + "\n".join(t4a_rows) + r"""\bottomrule
\end{tabular}\\[3pt]
\begin{tabular}{lcccc}\toprule
20ep RH-2.9M Single-Term (s42) & \textit{val35} P / S / L & $L_{\mathrm{std}}$ & $H$ (nats) & $\max{>}.95$\\\midrule
""" + "\n".join(t4b_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} $^*$Single-seed s42 probe used a milder $\mathcal{L}_{\mathrm{gdiv}}$ weight than Table~\ref{tab:btgd} ($H{=}0.85/1.095$ vs.\ $0.034$ at $w_{\mathrm{gdiv}}{=}0.05$). Table~\ref{tab:bins}(a) reports observed pixel distributions without assuming a bimodal mixture.}
\end{table}

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{btgd_ht_curve_revised.png}
  \caption{Uniform Epoch-30 target-entropy control on RH-2.9M (3 seeds: 42/123/456). Unbounded and no-gate-loss runs (no target $H_t$) appear as horizontal reference lines.}\label{fig:htcurve}
\end{figure*}

\begin{table*}[t]\centering
\caption{RH-2.9M (Epoch~30) Multi-Sigma Gaussian Noise Holm--Bonferroni Wilcoxon --- Untouched \textit{eval15} ($n{=}15$) \& Pooled $n{=}50$}\label{tab:noise}\scriptsize
\begin{tabular}{lccccc}\toprule
$\sigma$ / Ref. & e15 B080 (P/S) & e15 $\Delta P$ ($p_H$) & e15 $\Delta S$ ($p_H$) & n50 $\Delta P$ (wins, $p_H$) & n50 $\Delta S$ (wins, $p_H$)\\\midrule
""" + "\n".join(t5_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Image-level paired tests across all five Gaussian $\sigma$ (3-seed mean per image; NOT $n{=}3$ seed-level tests). At $\sigma{=}0.05$, B080 seed std is $\pm 0.21$~dB (e15) / $\pm 0.23$ (n50) vs.\ No-loss $\pm 0.36/\pm 0.38$ and Unbnd $\pm 0.38/\pm 0.49$. Negative $\Delta$ at $\sigma{=}0.01$ (and n50 $\sigma{=}0.02$) SSIM favors No-loss. Full 20-test table in Supp.\ Table~S2.}
\end{tabular}\end{table*}

\subsection{Additive Gaussian Noise: \textit{eval15} \& $n{=}50$}
Because pooled $n{=}50$ contains \textit{val35}, Table~\ref{tab:noise} and Fig.~\ref{fig:multinoise} report \textbf{untouched \textit{eval15} ($n{=}15$)} separately across all five Gaussian levels $\sigma{\in}\{0.01,0.02,0.03,0.05,0.08\}$. Across all five $\sigma$ on \textit{eval15}, """ + f"{eb+er}" + r"""/20 image-level Holm--Bonferroni tests survive: \textbf{""" + f"{eb}" + r""" favor Bounded~0.80} (all $\sigma{=}0.05/0.08$ PSNR/SSIM plus $\sigma{=}0.01$--$0.03$ SSIM vs.\ Unbounded; e.g., $\sigma{=}0.05$: $+0.491$~dB vs.\ Unbounded, $p_H{=}3.05{\times}10^{-3}$; $+0.251$~dB vs.\ No-loss, $p_H{=}0.048$, 14/15; SSIM 15/15, $p_H{=}1.22{\times}10^{-3}$), while \textbf{""" + f"{er}" + r""" favors No-loss} ($\sigma{=}0.01$ SSIM: $-0.0074$, 0/15, $p_H{=}1.22{\times}10^{-3}$). On pooled $n{=}50$, """ + f"{nb+nr}" + r"""/20 survive: \textbf{""" + f"{nb}" + r""" favor Bounded~0.80} and \textbf{""" + f"{nr}" + r""" favor No-loss} ($\sigma{=}0.01$ \& $0.02$ SSIM).

\textit{Cross-seed caveat.} Although Bounded~0.80 achieves the lowest seed std at $\sigma{=}0.05$ ($\pm 0.21$~dB \textit{eval15}, $\pm 0.23$~dB $n{=}50$), its $+0.25/+0.30$~dB gain over No-loss remains smaller than No-loss's own seed std ($\pm 0.36/\pm 0.38$~dB; overlapping \textit{eval15} seeds [13.92--14.33] vs.\ [13.46--14.13]~dB). Gains are therefore consistent across \textit{images} at $\sigma{\ge}0.05$, but modest relative to training-seed noise.

\begin{table}[t]\centering
\caption{All-5-Arm Heavy-Noise Snapshot at $\sigma{=}0.05$ (RH-2.9M Ep30, 3 Seeds)}\label{tab:s05}\scriptsize
\begin{tabular}{lcccc}\toprule
Arm (Ep30, 3s; sat\%) & e15 P$\pm$std & e15 S/L/$\Delta E$ & n50 P$\pm$std & n50 S/L\\\midrule
""" + "\n".join(t6_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Per-seed eval15 $\sigma{=}0.05$ PSNR [s42,s123,s456]:} No-loss [13.46,14.13,14.03]; Unbnd [14.07,13.41,13.41]; Mean 0.55 [13.97,14.74,13.74]; Mean 0.80 [14.33,14.11,13.92]; Per-Px 0.55 [13.78,13.34,14.29].}
\end{table}

\textit{All-Five-Arm Trade-Offs.} Mean~0.55 slightly edges Mean~0.80 on mean PSNR at $\sigma{=}0.05$ (14.15 vs.\ 14.12~dB \textit{eval15}; 13.842 vs.\ 13.836~dB $n{=}50$) but keeps $24.2\%$ saturation, a \textbf{$""" + f"{std_ratio:.1f}\\times$" + r""" larger seed std} (\textbf{$""" + f"{var_ratio:.1f}\\times$" + r""" larger variance}: $\pm 0.53$ vs.\ $\pm 0.21$~dB \textit{eval15}). Per-Px~0.55 removes saturation ($0.03\%$) but drops $-0.32$~dB below Mean~0.80 (13.80 vs.\ 14.12~dB). Mean~0.80 thus balances low saturation with tight cross-seed stability---though not the highest single-seed peak (14.74~dB, Mean~0.55 s123).

\textit{Mild-Noise Pattern.} At $\sigma{=}0.01$, unregularized averaging slightly smooths weak noise, beating Mean~0.80 on SSIM ($-0.0074$ \textit{eval15}, 0/15, $p_H{=}1.22{\times}10^{-3}$).

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_multinoise_revised.png}
  \caption{RH-2.9M (Epoch~30, 3-seed mean; shaded $\pm 1$ seed std for Bounded~0.80 vs.\ Unbounded) across Gaussian $\sigma{\in}\{0.01..0.08\}$. Blue stars: Bounded~0.80$>$No-loss; grey stars: No-loss$>$Bounded~0.80 ($\sigma{=}0.01/0.02$ SSIM).}\label{fig:multinoise}
\end{figure*}

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M (HMIR-33M) Clean Splits \& Gate Statistics (Epoch~20, s42; \textit{val35} $L_{\mathrm{std}}{=}0.064$)}\label{tab:hmirclean}\scriptsize
\begin{tabular}{lcccccc}\toprule
HMIR-33M (Ep20, s42; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ (/1.099) & $H_\mu$ & $\max{>}0.95$ (v/e) & $ws$ std\\\midrule
""" + "\n".join(t7_rows) + r"""\bottomrule\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{HMIR-33M Multi-Sigma Gaussian Noise ($n{=}50$ \& Untouched \textit{eval15} $n{=}15$; 24-Test Holm--Bonferroni)}\label{tab:hmirnoise}\scriptsize
\begin{tabular}{lccccc}\toprule
Noise $\sigma$ / Split & No gate loss (P/S/L) & Unbounded (P/S/L) & Bounded 0.80 (P/S/L) & B080 vs.\ Unbnd.\ ($p_H$) & B080 vs.\ No-loss ($p_H$)\\\midrule
""" + "\n".join(t8_rows) + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Heavy-noise reversal: Unbounded beats Bounded~0.80 at $\sigma{=}0.03/0.05$ on both splits (U$>$B$^*$). Full 24-test table in Supp.\ Table~S3.}
\end{tabular}\end{table*}

\subsection{32.56M CNN \& Realistic Poisson-Gaussian Noise}
Tables~\ref{tab:hmirclean}--\ref{tab:hmirnoise} replicate three arms on 32.56M HMIR-33M CNN (Epoch~20, s42). Unbounded gating collapses \textbf{87.31\% (\textit{val35}) / 88.59\% (\textit{eval15})} of pixels ($H{=}0.071$); Bounded~0.80 cuts saturation to \textbf{0.23\% / 0.07\%} ($H{=}0.904$). Yet on clean \textit{val35}, No-gate-loss beats Bounded~0.80 on SSIM (0.8464 vs.\ 0.8448) and LPIPS (0.2095 vs.\ 0.2168), and on $\sigma{=}0.01$ LPIPS ($n{=}50$: 0.342 vs.\ 0.351, $p_H{=}1.60{\times}10^{-3*}$).

\textbf{Heavy-noise reversal replicates on realistic noise (Table~\ref{tab:pg} \& Fig.~\ref{fig:pg}).} Under additive Gaussian $\sigma{=}0.05$ (Table~\ref{tab:hmirnoise}), Unbounded beats Bounded~0.80 by $+0.49$~dB (\textit{eval15}: 16.88 vs.\ 16.39, 0/15 SSIM, $p_H{=}1.46{\times}10^{-3}$). Adding realistic heteroscedastic Poisson-Gaussian noise $y{=}\mathrm{clip}(\mathrm{Poisson}(x/a){\cdot}a{+}\mathcal{N}(0,b^2),0,1)$ confirms the exact same architecture split: on \textbf{RH-2.9M} (3 seeds), Bounded~0.80 beats Unbounded across all three regimes (PG-High: \textbf{15.07$\pm$0.03 vs.\ 14.66$\pm$0.30~dB}, 13/15, $p_H{=}0.014^*$; SSIM/LPIPS 15/15, $p_H{=}1.10{\times}10^{-3*}$), with $19\times$ tighter seed std than No-loss ($\pm 0.03$ vs.\ $\pm 0.56$~dB). On \textbf{HMIR-33M} (s42), Unbounded again \textit{reverses} to beat Bounded~0.80 at PG-Med and PG-High ($+0.52$~dB PSNR, 0/15 SSIM $p_H{=}1.10{\times}10^{-3*}$, 0/15 LPIPS $p_H{=}9.80{\times}10^{-3*}$).

\textit{Measured Stage-2 branch mass (\textit{val35}, clean$\to\sigma{=}0.05$).} On RH-2.9M, Stage-2 mass shifts $0.30{\to}0.35$ (No-loss), $0.31{\to}0.29$ (Unbounded), and $0.33{\to}0.33$ (Bounded~0.80). On HMIR-33M, Unbounded surges $0.390{\to}0.471$ ($+0.082$) while Bounded~0.80 ($0.359{\to}0.264$) and No-loss ($0.347{\to}0.264$) drop. While tempting to interpret as denoiser routing, Section~V-E tests this causally.

\begin{table}[t]\centering
\caption{Realistic Poisson-Gaussian Noise (\textit{eval15}; 18-Test Holm)}\label{tab:pg}\scriptsize
\begin{tabular}{lcccc}\toprule
Model / PG Regime & No-loss (P/S) & Unbnd.\ (P/S) & B080 (P/S) & B080 vs.\ Unbnd.\ ($p_H$)\\\midrule
""" + "\n".join(t9_rows) + r"""\bottomrule
\end{tabular}\\
{\tiny\textit{Note:} Low: $(a{=}.002,b{=}.008)$; Med: $(.008,.015)$; High: $(.020,.025)$. RH-2.9M PG-High seed std: No-loss $\pm 0.56$, Unbnd $\pm 0.30$, Mean 0.55 $\pm 0.42$ (15.28~dB), B080 $\pm 0.03$ (15.07~dB), Per-Px 0.55 $\pm 0.41$ (14.92~dB).}
\end{table}

\textit{Consistency Across Noise Physics.} Notice how the cross-backbone split holds identically under both synthetic Gaussian and heteroscedastic shot+read noise: bounded entropy stabilizes RH-2.9M (beating Unbounded on SSIM/LPIPS at all three PG levels, 15/15 images), whereas Unbounded dominates the 32.56M CNN under strong noise (PG-Med \& PG-High). Note that RH-2.9M Mean~0.55 again achieves a slightly higher PG-High mean (15.28~dB) with $14\times$ higher seed std ($\pm 0.42$ vs.\ $\pm 0.03$~dB).

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_pg_noise_eval15.png}
  \caption{Realistic Poisson-Gaussian (shot + read) sensor noise on untouched \textit{eval15}: (a) RH-2.9M (3-seed $\pm$ std) favors Bounded~0.80 over Unbounded across all regimes; (b) HMIR-33M (s42) replicates the reversal at PG-Med and PG-High ($+0.52$~dB).}\label{fig:pg}
\end{figure*}
\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig_causal_intervention.png}
  \caption{Causal forced-gate intervention on \textit{eval15} at $\sigma{=}0.05$ (forward hook overriding spatial gate logits). Hard-gated Unbounded keeps every individual branch strong (0.78~dB spread on HMIR-33M, 0.53~dB on RH-2.9M) and stays above Bounded/No-loss even under forced uniform gates, refuting the pure denoiser-routing hypothesis.}\label{fig:intv}
\end{figure*}

\begin{table*}[t]\centering
\caption{Causal Forced-Gate Intervention (\textit{eval15}, $\sigma{=}0.05$ PSNR [dB]; Spread = Unrounded Max $-$ Min Single-Branch)}\label{tab:intv}\scriptsize
\begin{tabular}{lcccccc}\toprule
Model / Arm (\textit{eval15}, $\sigma{=}0.05$) & Learned & Uniform & Raw (1,0,0) & Back.\ (0,1,0) & Illum.\ (0,0,1) & Spread\\\midrule
""" + "\n".join(t10_rows) + r"""\bottomrule\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{Controlled 15-Epoch Three-Seed Architectural Ablations (Pre-Fix Baseline; Holm--Bonferroni)}\label{tab:archabl}\scriptsize
\begin{tabular}{lcccc}\toprule
Architecture Control (15ep @ 128, 3 seeds) & \textit{val35} (P / S / L) & \textit{eval15} (P / S / L) & Seed Spread & vs.\ Full Hybrid (\textit{val35} LPIPS $p_H$)\\\midrule
Backbone only (single stream) & 20.96 / 0.832 / 0.275 & 19.26 / 0.780 / 0.288 & --- & $8.15{\times}10^{-10*}$ (34/35)\\
Sequential (no adaptive fusion) & 20.37 / 0.822 / 0.250 & 19.18 / 0.781 / 0.261 & 2.19 dB range & unstable baseline\\
\textbf{Full Hybrid (3-branch AFF)} & \textbf{20.99 / 0.836 / 0.225} & \textbf{19.23 / 0.789 / 0.244} & --- & --- (reference)\\
Curve-free + AFF & 21.23 / 0.837 / 0.234 & 19.30 / 0.788 / 0.249 & $\pm 0.14$ dB std & $1.27{\times}10^{-3*}$ (26/35)\\
Uniform 1/3 avg.\ fusion & 20.16 / 0.829 / 0.230 & 18.60 / 0.784 / 0.251 & $\pm 0.56$ dB std & $1.64{\times}10^{-4*}$ (29/35)\\
$1{\times}1$ concat fusion & 19.95 / 0.826 / 0.237 & 18.70 / 0.783 / 0.255 & $\pm 0.64$ dB std & $1.15{\times}10^{-8*}$ (34/35)\\\bottomrule
\multicolumn{5}{p{0.96\textwidth}}{\textit{Notes:} Full Hybrid vs.\ Backbone-only PSNR $+0.04$~dB ($p_H{=}0.942$, ns); beats Uniform 1/3 and $1{\times}1$ concat PSNR by $+0.83/+1.04$~dB ($p_H{\le}1.04{\times}10^{-4*}$). See Supp.\ Fig.~S1.}
\end{tabular}\end{table*}

\subsection{Causal Gate Intervention Refutes Denoiser-Routing Claim}
Because HMIR-33M Unbounded shifted Stage-2 mass from $0.39{\to}0.47$ under heavy noise, it was tempting to attribute its $+0.49$~dB lead purely to routing noisy pixels into the 32.21M denoiser. Table~\ref{tab:intv} and Fig.~\ref{fig:intv} test that claim causally by hooking the spatial-gate layer and forcing fixed weights at inference on \textit{eval15} ($\sigma{=}0.05$). \textbf{The routing hypothesis is refuted:} (1)~forcing HMIR-33M Unbounded to \textit{uniform} (1/3,1/3,1/3) weights yields \textbf{16.63~dB}---only $-0.25$~dB below its learned gate and still $+0.39$~dB above both Bounded~0.80 and No-gate-loss (16.24~dB); (2)~forcing \textit{pure backbone} (0,1,0) actually performs \textit{worse} than pure raw (16.49 vs.\ 16.88~dB).

\textit{Training-Time Branch Independence \& Architectural Controls.} Across \textit{both} backbones, the causal pattern is monotonic in gate sharpness: \textbf{single-branch spread} at $\sigma{=}0.05$ falls from \textbf{4.99~dB} (No-loss: 10.27--15.26, a $-5.95$~dB collapse on pure backbone!) $\to$ \textbf{3.70~dB} (Bounded~0.80) $\to$ \textbf{0.78~dB} (Unbounded) on HMIR-33M, and from \textbf{2.45~dB} $\to$ \textbf{1.13~dB} $\to$ \textbf{0.53~dB} on RH-2.9M. Hard one-hot gating forces each individual branch to become standalone-predictive during training, reducing fragile co-adaptation.

\textit{Why Multi-Stream Fusion If PSNR Ties Backbone-Only?} In Table~\ref{tab:archabl}, Full Hybrid ties single-stream backbone-only on PSNR ($+0.04$~dB, $p_H{=}0.942$, ns) but lowers LPIPS substantially ($0.275{\to}0.225$, 34/35, $p_H{=}8.15{\times}10^{-10*}$), raises \textit{eval15} SSIM ($0.780{\to}0.789$), and beats uniform 1/3 and $1{\times}1$ concat by $+0.83/+1.04$~dB. Its measured benefit is perceptual/structural quality rather than raw PSNR.

\begin{figure*}[t]\centering
  \includegraphics[width=0.96\textwidth]{fig05_qualitative_clean.png}
  \caption{Zoomed qualitative comparisons on LOL \textit{eval15} (\#146, \#780) and zero-overlap LOL-v2 \textit{strict-14} (\#00705): Raw Input, HMIR-33M, RH-2.9M, official Retinexformer (LOL-v1), and reference Ground Truth.}\label{fig:qual}
\end{figure*}

\section{Discussion and Limitations}
\textbf{Takeaway: When Fixing Gate Collapse Helps---and Hurts.} Our evidence does \textit{not} support the blanket rule that gate saturation is always harmful. On the compact Transformer hybrid (RH-2.9M), bounded entropy ($H_t{=}0.80$) eliminates saturation, lowers cross-seed variance sharply under heavy Gaussian ($\pm 0.21$ vs.\ $\pm 0.36$~dB) and Poisson-Gaussian ($\pm 0.03$ vs.\ $\pm 0.56$~dB) noise, and wins image-level tests over Unbounded across $\sigma{=}0.05$--$0.08$ and PG-Low/Med/High. On the 32.56M CNN (HMIR-33M), however, Unbounded hard gating wins heavy Gaussian ($+0.49$~dB) and PG-High ($+0.52$~dB) noise---not via inference-time denoiser routing, but via training-time branch independence (Fig.~\ref{fig:intv}). A natural follow-up is \textit{noise-aware or branch-dropout regularization} that retains standalone branch robustness without forcing near-binary switching on clean pixels.

\textbf{Limitations.} (1)~\textit{Unmatched gate weights:} Unbounded used $w_{\mathrm{gdiv}}{=}0.05$ while Bounded used $0.08$; a matched sweep across multiple weights and 3--4 $H_t$ values is needed to remove this confound. (2)~\textit{Single-seed CNN \& illumination probe:} HMIR-33M and the Table~\ref{tab:bins}(b) single-term probe used one seed (s42); multi-seed CNN replication is needed to confirm seed-level significance of the reversal. (3)~\textit{Modest effect sizes \& statistical unit:} Wilcoxon tests pair images (3-seed means), not seeds ($n{=}3$); clean PSNR shifts are ${\le}0.1$~dB, and RH-2.9M's $+0.25$~dB $\sigma{=}0.05$ gain is smaller than No-loss seed std ($\pm 0.36$~dB). (4)~\textit{No real-camera noisy test set:} Poisson-Gaussian improves realism over Gaussian but remains synthetic; real raw-noisy benchmarks (e.g., SID) are untested. (5)~\textit{Short-budget LOL-v1 \& compute:} RH-2.9M trails full-485 Retinexformer/CWNet (Table~\ref{tab:lolv1}) and uses $2.7\times$ more GMACs than Retinexformer. (6)~\textit{Prolonged-training saturation:} our \textit{LOL-v2 Synthetic} context (Supp.\ Table~S4) remains $98.9\%$ saturated; retraining overlap-free \textit{LOL-v2 Real} (689 pairs) and \textit{Synthetic} with bounded entropy is ongoing.

\section{Conclusion}
Connecting negative mutual-information gating to RIM, IMSAT, and MoE routing, we audited illumination and fusion-gate collapse under uniform final-epoch protocols, realistic Poisson-Gaussian noise, and causal forced-gate interventions. Bounded target-entropy regularization ($H_t{=}0.80$) removes saturation ($94.0\%{\to}0.00\%$ on RH-2.9M; $87.3\%{\to}0.23\%$ on HMIR-33M) and stabilizes the compact Transformer hybrid under heavy Gaussian and shot+read noise. Equally important, clean and mild-noise gains are absent or reversed, and unbounded hard gating outperforms bounded entropy on the 32.56M CNN under heavy noise because it acts as training-time branch-independence regularization---refuting our earlier denoiser-routing claim. Future work should separate branch-dropout robustness from gate-entropy control across matched weight sweeps and multi-seed CNN runs.

\section*{Acknowledgment \& AI Tool Disclosure}
\ifblind
\textbf{Use of AI Tools.} \textit{Google Gemini / Antigravity} assisted with prose editing, PDF/\LaTeX{} formatting, and evaluation/plotting scripts. \textit{Anthropic Claude} provided simulated peer-review critique of earlier drafts. All experiments, code, equations, and claims were verified by the authors.
\else
\textbf{Acknowledgment.} Compute was provided by CSE Dept., IIIT Sonepat, India. \textbf{Use of AI Tools.} \textit{Google Gemini / Antigravity} assisted with prose editing, PDF/\LaTeX{} formatting, and evaluation/plotting scripts. \textit{Anthropic Claude} provided simulated peer-review critique of earlier drafts. All experiments, code, equations, and claims were verified by the authors.
\fi

\bibliographystyle{IEEEtran}
\bibliography{references}
\end{document}
"""

with open("paper/main_final.tex", "w", encoding="utf-8") as f:
    f.write(tex)

with open("paper/compile_notes_final.txt", "w", encoding="utf-8") as f:
    f.write("""Overleaf / IEEEtran Compilation Notes — Revised 8-Page Paper_FINAL_IEEE (v3)
=============================================================================
1. Upload to Overleaf (compiler: pdfLaTeX):
   - paper/main_final.tex
   - paper/references.bib  (22 verified citations [1..22] incl. RIM/IMSAT/MoE/Switch)
   - paper_figures/focused/fig01_arch_simple.png
   - paper_figures/focused/fig_cross_arch_comparison.png
   - Results/phase2_diag_btgd.png
   - paper_figures/focused/btgd_ht_curve_revised.png
   - paper_figures/focused/fig_multinoise_revised.png
   - paper_figures/focused/fig_pg_noise_eval15.png
   - paper_figures/focused/fig_causal_intervention.png
   - paper_figures/focused/fig05_qualitative_clean.png
2. Toggle line 5: \\blindtrue (double-blind review) / \\blindfalse (camera-ready).
3. Companion Supplementary PDFs (Tables S1-S7, Figs. S1-S2):
   - Paper_Focused_IEEE_supp.pdf / Paper_Focused_IEEE_supp_blind.pdf
4. Make GitHub repo public (or replace URL with anonymous Zenodo archive) before camera-ready.
5. Note: remove/replace earlier PDFs on Overleaf with the 8 figures listed above.
""")
print("Synced v3 paper/main_final.tex and paper/compile_notes_final.txt!")
