"""Generate synced Overleaf-ready 6-page paper/main.tex & paper/compile_notes.txt from verified JSONs."""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

ep = json.load(open("Results/uniform_ep30_and_eval15_noise.json", encoding="utf-8"))
hmir = json.load(open("Results/hybridmirnet_32m_btgd.json", encoding="utf-8"))
hm_n50 = json.load(open("Results/hmir_32m_noise_n50_wilcoxon.json", encoding="utf-8"))
syn = json.load(open("Results/lolv2syn_multiseed_1x_audit.json", encoding="utf-8"))
mtta = json.load(open("Results/matched_tta_comparison.json", encoding="utf-8"))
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
tt = {t["test"]: t for t in syn["wilcoxon_holm_ema_vs_rf"]}
kp = next(v for k, v in tt.items() if "std psnr" in k)
ks = next(v for k, v in tt.items() if "std ssim" in k)
kl = next(v for k, v in tt.items() if "std lpips" in k)
kde = next(v for k, v in tt.items() if "std de76" in k)
kgp = next(v for k, v in tt.items() if "gt psnr" in k)
kgs = next(v for k, v in tt.items() if "gt ssim" in k)
rf8 = mtta["lolv2_syn"]["Retinexformer_LOLv2Syn_Off"]["8x"]
lr8 = mtta["lolv2_syn"]["L_RST_Syn384_Ep40_Raw"]["8x"]

t2_rows = []
for ak, al in [("IsupOnly", "IsupOnly (0.00)"), ("Unbounded", "Unbounded (0.05)"), ("Bounded055", "$\\mathcal{L}_{\\mathrm{btgd}}$ 0.55 (0.08)"), ("Bounded080", "\\textbf{$\\mathcal{L}_{\\mathrm{btgd}}$ 0.80 (0.08)}"), ("PerPixel055", "\\textbf{$\\mathcal{L}_{\\mathrm{btgd,px}}$ 0.55 (0.08)}")]:
    mv, me = cl[ak]["val35_mean"], cl[ak]["eval15_mean"]
    t2_rows.append(f"{al} & {mv['psnr']:.2f} / {mv['ssim']:.4f} / {mv['lpips']:.4f} / {mv['de76']:.2f} & {me['psnr']:.2f} / {me['ssim']:.4f} / {me['lpips']:.4f} / {me['de76']:.2f} & {mv['pixel_ent']:.3f} [{hr(ak)}] & {mv['mean_branch_ent']:.3f} & {mv['pct_max_gt_095']:.2f}\\% & {mv['ws_std_mean']:.3f} \\\\")

wt15 = {t["test"]: t for t in e15n["wilcoxon_holm_20"]}
wt50 = {t["test"]: t for t in n50n["wilcoxon_holm_20"]}
t3_rows = []
for ref, rl in (("Unbounded", "Unbnd."), ("IsupOnly", "Isup.")):
    for sv in ("0.01", "0.02", "0.03", "0.05", "0.08"):
        ep_, es_ = wt15[f"B080 vs {ref} s={sv} PSNR"], wt15[f"B080 vs {ref} s={sv} SSIM"]
        np_, ns_ = wt50[f"B080 vs {ref} s={sv} PSNR"], wt50[f"B080 vs {ref} s={sv} SSIM"]
        bm_p, bm_s = e15n["summary"]["Bounded080"][sv]["psnr"]["mean"], e15n["summary"]["Bounded080"][sv]["ssim"]["mean"]
        fl = lambda x: "*" if x["sig_005"] else " ns"
        t3_rows.append(f"$\\sigma{{=}}{sv}$ {rl} & {bm_p:.2f} / {bm_s:.3f} & {ep_['diff']:+.3f} ({fp(ep_['p_holm'])}{fl(ep_)}) & {es_['diff']:+.4f} ({fp(es_['p_holm'])}{fl(es_)}) & {np_['diff']:+.3f} ({np_['wins']}, {fp(np_['p_holm'])}{fl(np_)}) & {ns_['diff']:+.4f} ({ns_['wins']}, {fp(ns_['p_holm'])}{fl(ns_)}) \\\\")

t4_rows = []
for ak, al in [("HMIR_IsupOnly", "HMIR IsupOnly (0.00)"), ("HMIR_Unbounded", "HMIR Unbounded (0.05)"), ("HMIR_Bounded080", "\\textbf{HMIR $\\mathcal{L}_{\\mathrm{btgd}}$ 0.80 (0.08)}")]:
    rv, re_ = hmir[ak]["val35"], hmir[ak]["eval15"]
    t4_rows.append(f"{al} & {rv['psnr']:.2f} / {rv['ssim']:.4f} / {rv['lpips']:.4f} / {rv['de76']:.2f} & {re_['psnr']:.2f} / {re_['ssim']:.4f} / {re_['lpips']:.4f} / {re_['de76']:.2f} & {rv['pixel_ent']:.3f} & {rv['mean_branch_ent']:.3f} & {rv['pct_max_gt_095']:.2f}\\% / {re_['pct_max_gt_095']:.2f}\\% & {np.mean(rv['ws_std']):.3f} \\\\")

ht50 = {t["test"]: t for t in hm_n50["wilcoxon_holm"]}
ht15 = {t["test"]: t for t in hme15["wilcoxon_holm_24"]}
t5_rows = []
for sp_lbl, sm, hd in [("n=50", hm_n50["summary"], ht50), ("e15", hme15["summary"], ht15)]:
    for sv in ("0.0", "0.01", "0.03", "0.05"):
        fm = lambda a: f"{sm[a][sv]['psnr']:.2f} / {sm[a][sv]['ssim']:.3f} / {sm[a][sv]['lpips']:.3f}"
        tu = hd[f"B080 vs HMIR_Unbounded s={sv} SSIM"]
        ti = hd[f"B080 vs HMIR_IsupOnly s={sv} " + ("PSNR" if sv in ("0.0", "0.01") else "SSIM")]
        ul = f"{'B$>$U' if tu['diff'] > 0 else 'U$>$B'} S ({fp(tu['p_holm'])}{'*' if tu['sig_005'] else ' ns'})"
        il = f"{'B$>$I' if ti['diff'] > 0 else 'I$>$B'} {'P' if sv in ('0.0', '0.01') else 'S'} ({fp(ti['p_holm'])}{'*' if ti['sig_005'] else ' ns'})"
        t5_rows.append(f"$\\sigma{{=}}{sv}$ ({sp_lbl}) & {fm('HMIR_IsupOnly')} & {fm('HMIR_Unbounded')} & {fm('HMIR_Bounded080')} & {ul} & {il} \\\\")

tex = (
    r"""% Official IEEE Conference Manuscript (Overleaf-ready, 6-Page Main Study + 3-Page Supp.)
% Fits strict 6-page, 8-page, and 10-page IEEE conference limits.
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
Multi-stream Retinex enhancement networks exhibit two silent internal failure modes: illumination maps collapse to flat scalars, and adaptive fusion gates stay nearly uniform or saturate to near-binary switches under unbounded negative mutual-information diversity penalties. We prove that unbounded mutual-information gating places its unique global minimum at one-hot gates, biasing optimization toward saturation, and evaluate bounded target-entropy regularization ($\mathcal{L}_{\mathrm{btgd}}$) with Retinex illumination supervision across 15 matched uniform-Epoch-30 runs on Restormer-hybrid \textit{L\_RST} (2.89M) and 32.56M HybridMIRNet CNN (Epoch~20, s42). Illumination supervision expands spatial variance $4.8\times$, and $H_t{=}0.80$ drops saturation from $94.0\%{\to}0.00\%$ on \textit{L\_RST} and $87.3\%{\to}0.23\%$ on HybridMIRNet. At moderate-to-high noise levels ($\sigma{=}0.05$--$0.08$), $\mathcal{L}_{\mathrm{btgd}}$ improves over unbounded gating and \textit{IsupOnly} on \textit{L\_RST} under image-level Holm--Bonferroni tests (13/20 favoring $\mathcal{L}_{\mathrm{btgd}}$ on $n{=}50$, 11/20 on untouched \textit{eval15}; \textit{IsupOnly} wins mild-noise $\sigma{=}0.01$--$0.02$ SSIM). On 32.56M HybridMIRNet, \textit{IsupOnly} matches or edges clean SSIM/LPIPS and $\sigma{=}0.01$ SSIM, while unbounded gating reverses to outperform $\mathcal{L}_{\mathrm{btgd}}$ at $\sigma{=}0.03$--$0.05$.
\end{abstract}

\begin{IEEEkeywords}
Low-light enhancement, illumination supervision, gate regularization, entropy control, Retinex.
\end{IEEEkeywords}

\section{Introduction}
Multi-stream low-light image enhancement (LLIE) networks combine Retinex priors~\cite{land1977retinex,guo2017lime} with deep restoration backbones~\cite{zamir2020mirnet,zamir2022restormer} to lift exposure while suppressing noise. Because auxiliary branches are typically supervised only indirectly via final reconstruction loss, two internal failure modes remain hidden behind competitive PSNR.

First, illumination maps $L$ collapse to nearly constant scalars, depriving gating and curves of spatial structure. Second, our initial negative mutual-information gate diversity loss ($\mathcal{L}_{\mathrm{gdiv}}$) has its global minimum at balanced one-hot weights, biasing optimization toward hard switching; even $w_{\mathrm{gdiv}}{=}0.005$ drives $98.9\%$ saturation after prolonged training.

This diagnostic study isolates both pathologies under uniform final-epoch evaluation, leakage-free MD5 audits, and explicit reporting of negative and mixed outcomes. Our contributions are threefold:
\begin{itemize}
  \item \textbf{Proposition~1 (with proof):} We prove unbounded $\mathcal{L}_{\mathrm{gdiv}}$ attains its unique global minimum at $1/3$-balanced one-hot gates, and derive the idealized $\{0,\ln 2\}$ estimate $1{-}H_t/\ln 2$.
  \item \textbf{Cross-architecture $\mathcal{L}_{\mathrm{btgd}}$ evaluation:} Under uniform final-epoch rules (Epoch~30 across 15 three-seed \textit{L\_RST} runs; Epoch~20 on 32.56M HybridMIRNet CNN), $H_t{=}0.80$ drops saturation from $94.0\%{\to}0.00\%$ and $87.3\%{\to}0.23\%$ respectively.
  \item \textbf{Selection-free noise \& trade-off audit:} Separating untouched \textit{eval15} ($n{=}15$) from pooled $n{=}50$, splitting clean and noise tables, and measuring 8.4M-pixel entropy bins and $\sigma{=}0.05$ branch weights, we document moderate-noise gains alongside mild-noise \textit{IsupOnly} wins and a heavy-noise CNN reversal.
\end{itemize}

\section{Related Work}
\textit{Classical and Retinex Networks.} Retinex theory~\cite{land1977retinex} and LIME~\cite{guo2017lime} decompose illumination analytically, while RetinexNet~\cite{wei2018retinexnet}, KinD~\cite{zhang2019kind}, and URetinex-Net~\cite{wu2022uretinex} learn decomposition or unfolding. Zero-DCE~\cite{guo2020zerodce} and Zero-DCE++~\cite{li2022zerodcepp} predict quadratic curves efficiently without multi-scale spatial denoising.

\textit{Transformers, State-Space, and 2025 Backbones.} MIRNet~\cite{zamir2020mirnet} and MIRNet-v2~\cite{zamir2023mirnetv2} fuse multi-resolution context via dual attention; Restormer~\cite{zamir2022restormer} captures global channel dependencies. Domain models include SNR-Net~\cite{xu2022snrnet}, Retinexformer~\cite{cai2023retinexformer}, and RetinexMamba~\cite{bai2024retinexmamba}. Recent 2025 methods decouple color/intensity in HVI space (HVI-CIDNet~\cite{yan2025hvicidnet}), unify restoration efficiently (DarkIR~\cite{feijoo2025darkir}, 3.31M), or apply causal wavelets (CWNet~\cite{zhang2025cwnet}); generative baselines~\cite{jiang2021enlightengan,hou2023gsad} cover unpaired settings. Rarely do these works audit whether auxiliary illumination maps or fusion gates collapse internally---the gap targeted here.

\section{Method and Collapse Analysis}
\subsection{Dual Multi-Stream Architectures}
Both networks share identical four-stage Retinex conditioning and adaptive three-branch fusion (Fig.~\ref{fig:arch}): \textbf{HybridMIRNet} (32.56M, Config~D) uses a multi-scale residual CNN backbone~\cite{zamir2020mirnet}; \textbf{\textit{L\_RST}} (2,892,427 params, $11.3\times$ smaller) uses a three-scale Restormer U-Net~\cite{zamir2022restormer} ($\mathrm{dim}{=}48$, blocks $(2,3,4)$, heads $(2,4,8)$). Given $I{\in}[0,1]^{3\times H\times W}$, Stage~1 emits $L$, eight quadratic curves $\{A_k\}$, conditioned image $I_{il}$, and 64-ch features $F_{il}$; Stage~2 restores $I_{il}$ to $(I_m,F_m)$; Stage~3 fuses $(F_o,F_m,F_{il})$ via AFF softmax weights $W_s{\in}[0,1]^{3\times H\times W}$ ($\sum_b W_{s,b}{=}1$); Stage~4 adds bounded residual $\Delta I$ to $I_m$.

\begin{figure*}[t]\centering
  \includegraphics[width=0.95\textwidth]{fig01_arch_simple.png}
  \caption{Four-stage multi-stream architecture shared by HybridMIRNet (32.56M total; 32.21M Stage-2 CNN) and \textit{L\_RST} (2.89M total; 2.69M Stage-2 Restormer U-Net): Stage~1 estimates $L$ and 8 curves (D: 74.3K params, 12.15~GMACs @ $600{\times}400$; \textit{L\_RST}: 44.4K); Stage~2 restores $I_{il}$; Stage~3 fuses raw, backbone, and illumination streams via SNR-guided AFF; Stage~4 predicts residual $\Delta I$.}\label{fig:arch}
\end{figure*}

\subsection{Illumination Supervision and SNR Gate Prior}
Without explicit supervision, Stage~1 collapses $L$ toward a near-constant scalar (\textit{val35} std $0.0098$). We add self-consistent Retinex supervision and an auxiliary curve anchor:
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

\begin{proposition}[One-Hot Optimum \& Idealized Estimate]
For $K{=}3$ softmax branches: (i)~Unbounded $\mathcal{L}_{\mathrm{gdiv}}$ attains its unique global minimum $-\ln 3{\approx}-1.099$ strictly at $1/3$-balanced one-hot gates ($H{=}0$, $\mu_W{=}1/3$), below 2-way 50/50 ($-0.406$) and uniform ($0.000$), favoring binary switching. (ii)~Bounded $\mathcal{L}_{\mathrm{btgd}}$ attains $-\ln 3$ on $\mathbb{E}_p[H]{=}H_t$, $\mu_W{=}1/3$, raising one-hot above the optimum ($-0.796$ at $0.55$; $-0.459$ at $0.80$). (iii)~For an \textit{exact} $\{0,\ln 2\}$ bimodal mixture under mean-entropy $\mathcal{L}_{\mathrm{btgd}}$, $\alpha{=}1{-}H_t/\ln 2$ ($20.7\%$ at $0.55$). Continuous softmax pixels, $\max{>}0.95$ thresholds ($H{\le}0.23$~nats), and feasible $\{0,\ln 3\}$ mixtures can deviate slightly. Per-pixel $\mathcal{L}_{\mathrm{btgd,px}}$ penalizes every pixel directly.
\end{proposition}
\begin{proof}
(i)~$H(W_s|p){\ge}0$ (eq.\ iff one-hot) and $H(\mu_W){\le}\ln 3$ (eq.\ iff $\mu_W{=}1/3$ by Gibbs' inequality), so $\mathcal{L}_{\mathrm{gdiv}}{\ge}-\ln 3$ uniquely at balanced one-hot gates. (ii)~Both $(\mathbb{E}_p[H]{-}H_t)^2{\ge}0$ and $-H(\mu_W){\ge}-\ln 3$ minimize at $\mathbb{E}_p[H]{=}H_t$, $\mu_W{=}1/3$; one-hot yields $H_t^2{-}\ln 3{>}-\ln 3$ for $H_t{>}0$. \textit{Existence:} for any $H_t{\in}[0,\ln 3]$, by the Intermediate Value Theorem there exists $p^*{=}(a,b,b)$ with $a{+}2b{=}1$, $H(p^*){=}H_t$; cyclically permuting $(a,b,b),(b,a,b),(b,b,a)$ across three equal pixel subsets attains $H(W_s|p){=}H_t$ $\forall p$ and $\mu_W{=}1/3$, so $-\ln 3$ is genuinely attained for both $\mathcal{L}_{\mathrm{btgd}}$ and $\mathcal{L}_{\mathrm{btgd,px}}$. (iii)~Matching $(1{-}\alpha)\ln 2{=}H_t$ gives $\alpha{=}1{-}H_t/\ln 2$ ($\le 0$ for $H_t{>}\ln 2$); under $\mathcal{L}_{\mathrm{btgd,px}}$, both $0$ and $\ln 2$ incur positive penalties for $0{<}H_t{<}\ln 2$.
\end{proof}

\section{Experimental Setup and Protocols}
\textit{Datasets \& MD5 Audit.} On \textbf{LOL-v1}, we split \textit{our485} into 450 train / 35 \textit{val35} and hold out \textit{eval15}. MD5 auditing finds 86/100 \textit{LOL-v2 Real} test pairs overlap \textit{our485}, leaving \textbf{14 zero-overlap pairs (\textit{strict-14})}. Internally, \textit{LOL-v2 Real} (689/100) and \textit{LOL-v2 Synthetic} (900/100; split 850/50 \textit{val50}) have \textbf{0/100} overlap.

\textit{Controlled Recipes \& Explicit Loss Weights.} All 15 \textbf{\textit{L\_RST}} runs train 30 epochs @ $128{\times}128$ (bs=$4{\times}2$, AdamW lr=$3{\times}10^{-4}$, cosine$\to 10^{-6}$, 2ep warmup, FP16, seeds $\{42,123,456\}$) using \textbf{L1 (1.0) + 0.25(1$-$SSIM) + 0.10 $\mathcal{L}_{\mathrm{color}}$ + 0.05 $\mathcal{L}_{\mathrm{smooth}}$}, sharing \textbf{$w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$}, with gate weights \textbf{$w_{\mathrm{gdiv}}{=}0.00$ (\textit{IsupOnly}), $0.05$ (\textit{Unbounded}), and $0.08$ ($\mathcal{L}_{\mathrm{btgd}}$ 0.55, 0.80, and $\mathcal{L}_{\mathrm{btgd,px}}$ 0.55)}. \textbf{HybridMIRNet 32.56M} (Config~D) uses identical loss weights (0.5, 0.2; $w_{\mathrm{gdiv}}{=}0/0.05/0.08$) for 20 epochs @ $128{\times}128$ (bs=$2{\times}4$, grad-ckpt, lr=$2{\times}10^{-4}$, s42).

\textit{Uniform Final-Epoch Selection.} All 15 \textit{L\_RST} runs are evaluated at their exact final \textbf{Epoch~30} ($ep{=}29$), and all 3 HybridMIRNet runs at final \textbf{Epoch~20} (identical to their best checkpoint).

\textit{LOL-v2 Synthetic Supporting Lineage ("""
    + str(n_s)
    + r""" seeds).} Pretrained on \textit{LOL\_split/train} (450 pairs, $128{\to}256^2$ 180+120ep, $w_{\mathrm{gdiv}}{=}0.005$) $\to$ \textit{LOL-v2 Syn} 850/50 ($256^2$ 250+10ep@$2{\times}10^{-5}$) $\to$ $384^2$ DDP (lr=$5{\times}10^{-5}$, EMA=0.995, $w_{\mathrm{isup}}{=}0.1$, $w_{\mathrm{iaux}}{=}0.05$, \textbf{$w_{\mathrm{gdiv}}{=}0.005$, NOT $\mathcal{L}_{\mathrm{btgd}}$}): s42 (109ep), s123 (65ep), s456 (65ep). Full specs in Supp.\ Table~S6.

\textit{Statistical Unit Note.} Pairwise tests use two-sided Wilcoxon signed-rank tests with Holm--Bonferroni correction ($p_H$) \textbf{across images} (after averaging the 3 training seeds per image). Because $n{=}3$ seeds is small, image-level $p_H$ values do not establish seed-level significance; cross-seed $\pm$std and per-seed noise values (Supp.\ Table~S1) are reported explicitly.

\section{Experimental Results}
\begin{table*}[t]\centering
\caption{Supporting Multi-Stream Backbone Context (Matched $256{\times}256$ GMACs, Zero-Leakage LOL-v2 Synthetic)}\label{tab:sota}\scriptsize
\begin{tabular}{lccccc}\toprule
Method (Venue / Source) & Params & GMACs@$256^2$ & LOL-v2 Syn (P / S / L) & GT-P & Note\\\midrule
SNR-Net~\cite{xu2022snrnet} (CVPR'22, pub.) & 4.01M$^*$ & 26.35 & 24.14 / 0.928 / --- & --- & Published\\
Retinexformer~\cite{cai2023retinexformer} (ICCV'23, $1{\times}$) & 1.61M & 15.57 & 25.67 / 0.929 / 0.059 & 29.03 & Verified $1{\times}$\\
Retinexformer~\cite{cai2023retinexformer} ($8{\times}$ TTA) & 1.61M & $15.57{\times}8$ & """
    + f"{rf8['standard']['psnr']:.2f} / {rf8['standard']['ssim']:.3f} / {rf8['standard']['lpips']:.3f} & {rf8['gt_mean']['psnr']:.2f}"
    + r""" & Verified $8{\times}$\\
DarkIR-m~\cite{feijoo2025darkir} (CVPR'25, pub.) & 3.31M & 7.25 & 25.54 / 0.934 / --- & --- & Published\\
HVI-CIDNet~\cite{yan2025hvicidnet} (CVPR'25, pub.) & 1.88M & 7.57 & 25.71 / 0.942 / --- & 29.56 & CIDNet-oP\\
\textbf{\textit{L\_RST} EMA ("""
    + str(n_s)
    + r"""-seed, $1{\times}$)$^\dagger$} & \textbf{2.89M} & \textbf{42.75} & \textbf{"""
    + f"{ema_p:.2f} / {ema_s:.3f} / {ema_lp:.3f}"
    + r"""} & \textbf{"""
    + f"{ema_gp:.2f}"
    + r"""} & \textbf{$w_{\mathrm{gdiv}}{=}0.005$}\\
\textbf{\textit{L\_RST} EMA ("""
    + str(n_s)
    + r"""-seed, $8{\times}$ TTA)$^\dagger$} & \textbf{2.89M} & \textbf{$42.75{\times}8$} & \textbf{26.10 / 0.943 / 0.046} & \textbf{29.67} & \textbf{$w_{\mathrm{gdiv}}{=}0.005$}\\\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} $^*$Default \texttt{nframes=5} uses 39.12M params; paper reports 4.01M. \texttt{thop} @$256^2$ ($600{\times}400$: 156.6 \textit{L\_RST}). $^\dagger$Supporting context only ($w_{\mathrm{gdiv}}{=}0.005$, 98.9\% sat; Supp.\ Table~S4); $8{\times}$ TTA mean from Kaggle T4 reports (s42/s123/s456: 26.09/26.07/26.14). CWNet~\cite{zhang2025cwnet} reports 27.39/0.901 (LOL-v1), 21.65/0.860 (LOL-v2 Real). HybridMIRNet D (32.56M, 508.3 GMACs) scores 15.62/0.736 (LOL-v1$\to$Syn).}
\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{Uniform Final-Epoch (Epoch~30) Three-Seed Gate-Entropy Control on \textit{L\_RST} ($128{\times}128$, LOL-split/train)}\label{tab:btgd}\scriptsize
\begin{tabular}{lcccccc}\toprule
Arm (Ep30, 3 seeds; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ [range] & $H_\mu$ & $\max{>}0.95$ & $ws$ std\\\midrule
"""
    + "\n".join(t2_rows)
    + r"""\bottomrule
\multicolumn{7}{p{0.96\textwidth}}{\textit{Notes:} ALL 15 runs evaluated at exact final Epoch~30 ($ep{=}29$; zero mixed selection). Shared: $w_{\mathrm{isup}}{=}0.5$, $w_{\mathrm{iaux}}{=}0.2$ ($L_{\mathrm{std}}$ $0.0004{\to}0.065$). Full per-seed breakdown in Supp.\ Table~S1.}
\end{tabular}\end{table*}

\subsection{Supporting Multi-Stream Backbone Context (LOL-v2 Syn)}
Table~\ref{tab:sota} compares \textit{L\_RST} (2.89M) against official Retinexformer~\cite{cai2023retinexformer} and published 2025 baselines~\cite{yan2025hvicidnet,feijoo2025darkir} at matched $256{\times}256$ GMACs. \textit{L\_RST} uses $2.7$--$5.9\times$ more FLOPs (42.75 GMACs vs.\ 7.25--15.57). Under matched $1{\times}$ inference ($n{=}100$, \textbf{3 seeds}), \textit{L\_RST} EMA ("""
    + f"{ema_p:.2f}$\\pm${ema_ps:.2f}~dB / {ema_s:.4f} / {ema_lp:.4f}, GT {ema_gp:.2f}"
    + r""") beats Retinexformer on \textbf{4/6 Holm--Bonferroni tests}: SSIM ("""
    + f"{fp(ks['p_holm'])}, {ks['wins']}"
    + r"""), LPIPS ("""
    + f"{fp(kl['p_holm'])}, {kl['wins']}"
    + r"""), GT-PSNR ("""
    + f"{fp(kgp['p_holm'])}, {kgp['wins']}"
    + r"""), and GT-SSIM ("""
    + f"{fp(kgs['p_holm'])}, {kgs['wins']}"
    + r"""); PSNR ("""
    + f"+{kp['ours']-kp['ref']:.2f}~dB, $p_H{{=}}{fp(kp['p_holm'])}$"
    + r""") and $\Delta E_{76}$ ("""
    + f"$p_H{{=}}{fp(kde['p_holm'])}$"
    + r""") are non-significant. All three seeds used $w_{\mathrm{gdiv}}{=}0.005$ (\texttt{train\_gate\_reg} $-1.039$ to $-1.040$; $98.9\%$ sat).

\subsection{Gate-Collapse Diagnosis \& Uniform Epoch-30 Control}
Table~\ref{tab:btgd} and Figs.~\ref{fig:diag}--\ref{fig:htcurve} test Proposition~1 at uniform final Epoch~30. Illumination supervision cures flat $L$ maps (40ep HybridMIRNet: $0.0098{\to}0.0468$, $4.8\times$, Fig.~\ref{fig:diag}(a); 20ep \textit{L\_RST} single-term ablations: $\mathcal{L}_{\mathrm{isup}}{+}\mathcal{L}_{\mathrm{iaux}}$ yields $0.0004{\to}0.0681$ vs.\ $0.0006$ without illumination supervision). Every seed of unbounded $\mathcal{L}_{\mathrm{gdiv}}$ ($w_{\mathrm{gdiv}}{=}0.05$) collapses to binary switching (\textbf{$H{=}$"""
    + hr("Unbounded")
    + r"""}, $\max{>}0.95{=}$"""
    + sr("Unbounded")
    + r"""), lowering mean SSIM ($-0.0067$ \textit{val35}, $-0.0058$ \textit{eval15}) and raising LPIPS ($+0.0090/+0.0070$) vs.\ \textit{IsupOnly}. Conversely, \textit{IsupOnly} stays flat on every seed (\textbf{$H{=}$"""
    + hr("IsupOnly")
    + r"""}, $0.00\%$ sat, $ws$ std $0.016$). Bounded $\mathcal{L}_{\mathrm{btgd}}$ tracks $H_t$ accurately (Mean~0.55: \textbf{"""
    + hr("Bounded055")
    + r"""}; Mean~0.80: \textbf{"""
    + hr("Bounded080")
    + r"""}, $H_\mu{=}1.098$). At $H_t{=}0.55$, empirical \textit{val35} Ep30 bins (8.4M px/seed, Supp.\ Table~S7) show $16.6\%$ at $H{<}0.05$, \textbf{$24.2\%$ below $H{=}0.23$} (matching $\max{>}0.95{=}24.17\%$, vs.\ idealized $20.7\%$), $57.7\%$ in $[0.55,0.80)$, and $4.9\%$ ${\ge}1.00$ (vs.\ $100.0\%$ ${\ge}1.00$ \textit{IsupOnly}, $90.4\%$ ${<}0.05$ \textit{Unbounded}). Raising $H_t{=}0.80$ cuts $\max{>}0.95$ to \textbf{0.00\% ("""
    + sr("Bounded080")
    + r""")} ($ws$ std $0.215$); per-pixel $\mathcal{L}_{\mathrm{btgd,px}}$ 0.55 gives \textbf{0.03\%} ("""
    + sr("PerPixel055")
    + r""") at $-0.11$~dB clean \textit{val35} trade-off.

\begin{figure*}[t]\centering
  \includegraphics[width=0.95\textwidth]{phase2_diag_btgd.png}
  \caption{(a) Illumination map $L(x)$ distribution (40ep baseline vs.\ Retinex supervision: per-image std $0.0098{\to}0.0468$, $4.8\times$). (b) \textit{L\_RST} spatial gate maps (\textit{eval15} \#780) and \textit{val35} entropy histograms (s42; peak-\textit{val35} $H_t{=}0.80$ shows 0.796 vs.\ Ep30 0.795).}\label{fig:diag}
\end{figure*}
\begin{figure*}[t]\centering
  \includegraphics[width=0.95\textwidth]{btgd_ht_curve_clean.png}
  \caption{Uniform Epoch-30 target-entropy control on \textit{L\_RST} (3 seeds). Unbounded and \textit{IsupOnly} (no $H_t$) appear as horizontal reference lines.}\label{fig:htcurve}
\end{figure*}

\begin{table*}[t]\centering
\caption{\textit{L\_RST} (Epoch~30) Multi-Sigma Gaussian Noise Holm--Bonferroni Wilcoxon --- Untouched \textit{eval15} ($n{=}15$) \& Pooled $n{=}50$}\label{tab:noise}\scriptsize
\begin{tabular}{lccccc}\toprule
$\sigma$ / Ref. & e15 B080 (P/S) & e15 $\Delta P$ ($p_H$) & e15 $\Delta S$ ($p_H$) & n50 $\Delta P$ (wins, $p_H$) & n50 $\Delta S$ (wins, $p_H$)\\\midrule
"""
    + "\n".join(t3_rows)
    + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Image-level paired tests (3-seed mean per image; NOT $n{=}3$ seed-level tests). At $\sigma{=}0.05$, B080 seed std is $\pm 0.21$~dB (e15) / $\pm 0.23$ (n50) vs.\ \textit{IsupOnly} $\pm 0.36/\pm 0.38$ and \textit{Unbnd} $\pm 0.38/\pm 0.49$. Negative $\Delta$ at $\sigma{=}0.01$ (and n50 $\sigma{=}0.02$) SSIM favors \textit{IsupOnly}. Full 20-test table in Supp.\ Table~S2.}
\end{tabular}\end{table*}

\subsection{Sensor-Noise Robustness: Untouched \textit{eval15} \& $n{=}50$}
Because pooled $n{=}50$ includes \textit{val35} (which monitored validation), Table~\ref{tab:noise} and Fig.~\ref{fig:multinoise} report \textbf{untouched \textit{eval15} ($n{=}15$)} separately alongside $n{=}50$ at uniform Epoch~30 across $\sigma{\in}\{0.01,0.02,0.03,0.05,0.08\}$. On untouched \textit{eval15} ($n{=}15$), 12/20 tests survive: \textbf{11 favor $\mathcal{L}_{\mathrm{btgd}}$~0.80} (all $\sigma{=}0.05/0.08$ PSNR/SSIM plus $\sigma{=}0.01$--$0.03$ SSIM vs.\ \textit{Unbounded}; e.g., $\sigma{=}0.05$: $+0.491$~dB vs.\ \textit{Unbounded}, $p_H{=}3.05{\times}10^{-3}$; $+0.251$~dB vs.\ \textit{IsupOnly}, $p_H{=}0.048$, 14/15; SSIM 15/15, $p_H{=}1.22{\times}10^{-3}$), while \textbf{1 favors \textit{IsupOnly}} ($\sigma{=}0.01$ SSIM: $-0.0074$, 0/15, $p_H{=}1.22{\times}10^{-3}$). On pooled $n{=}50$, 15/20 survive: \textbf{13 favor $\mathcal{L}_{\mathrm{btgd}}$~0.80} and \textbf{2 favor \textit{IsupOnly}} ($\sigma{=}0.01/0.02$ SSIM).

\textit{All-arm $\sigma{=}0.05$ \& cross-seed caveat.} On untouched \textit{eval15} at $\sigma{=}0.05$, \textbf{Mean~0.55} slightly edges Mean~0.80 on mean PSNR/LPIPS ($14.15{\pm}0.53$~dB / 0.2039 / 1.0419 / 29.57 vs.\ \textbf{14.12$\pm$0.21} / \textbf{0.2045} / 1.0436 / \textbf{29.51}) but retains $24.17\%$ saturation and $2.5\times$ higher seed std; \textbf{Per-Px~0.55} scores $13.80{\pm}0.48$ / 0.1963 / 1.0557 / 30.37. Mean~0.80 attains the lowest seed std ($\pm 0.21$~dB \textit{eval15}, $\pm 0.23$~dB $n{=}50$), yet its $+0.25/+0.30$~dB gain over \textit{IsupOnly} remains smaller than \textit{IsupOnly}'s seed std ($\pm 0.36/\pm 0.38$~dB; overlapping \textit{eval15} seeds: [13.92--14.33] vs.\ [13.46--14.13], Supp.\ Table~S1).

\begin{figure*}[t]\centering
  \includegraphics[width=0.95\textwidth]{fig_cross_arch_comparison.png}
  \caption{Cross-architecture comparison on \textit{LOL\_split/train}: \textit{L\_RST} (2.89M Restormer, Ep30 3-seed) vs.\ HybridMIRNet (32.56M CNN, Ep20 s42). Unbounded $\mathcal{L}_{\mathrm{gdiv}}$ collapses both ($94.0\%/87.3\%$); $\mathcal{L}_{\mathrm{btgd}}$~0.80 drops saturation to $0.00\%/0.23\%$.}\label{fig:crossarch}
\end{figure*}

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M Clean Splits \& Internal Gate Statistics (Uniform Epoch~20, s42; $L_{\mathrm{std}}{=}0.064$)}\label{tab:hmirclean}\scriptsize
\begin{tabular}{lcccccc}\toprule
HybridMIRNet 32.56M (Ep20, s42; $w_{\mathrm{gdiv}}$) & \textit{val35} (P / S / L / $\Delta E$) & \textit{eval15} (P / S / L / $\Delta E$) & $H$ (/1.099) & $H_\mu$ & $\max{>}0.95$ (v/e) & $ws$ std\\\midrule
"""
    + "\n".join(t4_rows)
    + r"""\bottomrule\end{tabular}\end{table*}

\begin{table*}[t]\centering
\caption{HybridMIRNet 32.56M Dedicated Multi-Sigma Noise Evaluation ($n{=}50$ \& Untouched \textit{eval15} $n{=}15$; 24-Test Holm--Bonferroni)}\label{tab:hmirnoise}\scriptsize
\begin{tabular}{lccccc}\toprule
Noise $\sigma$ / Split & IsupOnly (P / S / L) & Unbounded (P / S / L) & $\mathcal{L}_{\mathrm{btgd}}$ 0.80 (P / S / L) & B080 vs.\ Unbnd.\ ($p_H$) & B080 vs.\ Isup.\ ($p_H$)\\\midrule
"""
    + "\n".join(t5_rows)
    + r"""\bottomrule
\multicolumn{6}{p{0.96\textwidth}}{\textit{Notes:} Properly separated noise table (image-level Wilcoxon). Heavy-noise reversal: \textit{HMIR\_Unbounded} beats B080 at $\sigma{=}0.03/0.05$ (U$>$B*). Full 24-test results in Supp.\ Table~S3.}
\end{tabular}\end{table*}

\subsection{Cross-Architecture Replication on 32.56M HybridMIRNet}
Tables~\ref{tab:hmirclean}--\ref{tab:hmirnoise} and Fig.~\ref{fig:crossarch} replicate all three arms on 32.56M HybridMIRNet CNN (Epoch~20, s42). \textit{HMIR\_Unbounded} hits \textbf{87.31\% (\textit{val35}) / 88.59\% (\textit{eval15})} saturation ($H{=}0.071$, $-0.0180$ \textit{val35} SSIM, $+0.0283$ LPIPS); \textit{HMIR\_Bounded080} cuts saturation $380\times/1,266\times$ (\textbf{0.23\% / 0.07\%}, $H{=}0.904$) and achieves best clean \textit{val35} PSNR (21.63) and \textit{eval15} (19.74/0.7947/0.2260).

\textbf{Mixed outcomes vs.\ \textit{IsupOnly}.} \textit{HMIR\_IsupOnly} beats \textit{HMIR\_Bounded080} on \textbf{clean \textit{val35} SSIM (0.8464 vs.\ 0.8448), \textit{val35} LPIPS (0.2095 vs.\ 0.2168), and $\sigma{=}0.01$ SSIM/LPIPS} ($n{=}50$ SSIM 0.737 vs.\ 0.733, $p_H{=}0.254$ ns; $n{=}50$ LPIPS 0.342 vs.\ 0.351, $p_H{=}1.60{\times}10^{-3}$* favoring \textit{IsupOnly}; \textit{eval15} SSIM 0.721 vs.\ 0.717, ns), while \textit{HMIR\_Bounded080} leads $\sigma{=}0.03$--$0.05$ SSIM/LPIPS (15/15 \textit{eval15} \& 50/50 $n{=}50$ at $\sigma{=}0.05$, $p_H{\le}1.46{\times}10^{-3}$).

\textbf{Heavy-noise CNN reversal \& mechanism.} At $\sigma{=}0.03/0.05$, \textit{HMIR\_Unbounded} significantly beats \textit{HMIR\_Bounded080} ($\sigma{=}0.05$ \textit{eval15}: 16.88/0.311/0.769 vs.\ 16.39/0.288/0.850, 0/15, $p_H{=}1.46{\times}10^{-3}$). Gate-mass measurements at $\sigma{=}0.05$ (\textit{val35}, 8.4M px, Supp.\ Table~S7) explain why: \textit{HMIR\_Unbounded} shifts mass onto the 32.2M CNN denoiser (backbone $ws_{\mathrm{mean}}$ $0.390{\to}\mathbf{0.471}$, raw $0.324{\to}0.240$), whereas \textit{HMIR\_Bounded080} ($0.359{\to}\mathbf{0.264}$) and \textit{HMIR\_IsupOnly} ($0.347{\to}0.264$) shed backbone mass ($1.79\times$ less denoiser routing).

\begin{figure*}[t]\centering
  \includegraphics[width=0.95\textwidth]{fig_multinoise_n50.png}
  \caption{\textit{L\_RST} (uniform Epoch~30, 3-seed mean; shaded $\pm 1$ seed std for Mean~0.80 vs.\ Unbounded) across $\sigma{\in}\{0.01..0.08\}$ on untouched \textit{eval15} ($n{=}15$) and pooled $n{=}50$. Blue stars: B080$>$IsupOnly; grey stars: IsupOnly$>$B080 ($\sigma{=}0.01/0.02$ SSIM).}\label{fig:multinoise}
\end{figure*}

\subsection{Post-Hoc Probe \& Architectural Controls (Supp.)}
Auditing Table~\ref{tab:sota}'s 3 \textit{LOL-v2 Syn} checkpoints ($w_{\mathrm{gdiv}}{=}0.005$) shows $98.91$--$98.95\%$ saturation ($H{=}0.0059$--$0.0061$, Supp.\ Table~S4). A single 10ep post-hoc $\mathcal{L}_{\mathrm{btgd}}$ fine-tune (lr=$2{\times}10^{-5}$) from a $98.96\%$-saturated checkpoint doubled $H$ ($0.0058{\to}0.0123$) and trimmed saturation modestly ($98.96\%{\to}97.80\%$), preserving PSNR (25.80 vs.\ 25.76~dB). This \textit{suggests} gentle post-hoc fine-tuning does not substantially reverse already-hardened gates; enabling $\mathcal{L}_{\mathrm{btgd}}$ early is preferable, though stronger/longer post-hoc schedules were not tested. Pre-CF 15ep architectural controls (B--G), branch knockout, and qualitative crops appear in Supp.\ Tables~S5--S7 and Figs.~S1--S2.

\section{Discussion and Limitations}
\textbf{Diagnostic takeaway \& next hypothesis.} Illumination supervision fixes flat $L$ maps ($4.8\times$ std); unbounded negative-MI gating collapses both Transformers ($94.0$--$98.9\%$) and CNNs ($87.3$--$88.6\%$); bounded entropy $\mathcal{L}_{\mathrm{btgd}}$ ($H_t{=}0.80$) prevents saturation ($0.00$--$0.23\%$), lowers cross-seed variance, and improves moderate-to-high noise robustness on \textit{L\_RST}. Together with the CNN heavy-noise reversal, these findings motivate \textit{input-adaptive, noise-conditioned entropy targets} (high $H_t$ on clean/textured scenes; sharper denoiser routing at high $\sigma$) as future work.

\textbf{Limitations.} (1)~\textit{Backbone \& noise dependence:} \textit{HMIR\_Unbounded} beats $\mathcal{L}_{\mathrm{btgd}}$ at $\sigma{=}0.03$--$0.05$, and \textit{IsupOnly} wins $\sigma{=}0.01$ SSIM on \textit{L\_RST} and clean \textit{val35} SSIM/LPIPS on HybridMIRNet. (2)~\textit{Image- vs.\ seed-level power:} tests pair images across 3-seed means; $+0.25$~dB at $\sigma{=}0.05$ is smaller than \textit{IsupOnly} seed std ($\pm 0.36$~dB), and HybridMIRNet used one seed (s42). (3)~\textit{Post-hoc scope:} Table~\ref{tab:sota} used $w_{\mathrm{gdiv}}{=}0.005$; only one 10ep post-hoc schedule was probed. (4)~\textit{Small strict-14 ($n{=}14$):} overlap-free \textit{LOL-v2 Real} (689 pairs) retraining remains future work. (5)~\textit{Compute gap:} \textit{L\_RST} uses $2.7$--$5.9\times$ more GMACs than~\cite{cai2023retinexformer,yan2025hvicidnet,feijoo2025darkir}. (6)~\textit{Short-budget scope:} clean LOL-v1 trails long-schedule Transformers and ICCV'25 CWNet~\cite{zhang2025cwnet}.

\section{Conclusion}
We diagnosed illumination-map collapse and fusion-gate saturation under uniform final-epoch protocols. Proposition~1 proves unbounded $\mathcal{L}_{\mathrm{gdiv}}$ places its unique optimum at balanced one-hot gates, biasing optimization toward binary switching. Bounded $\mathcal{L}_{\mathrm{btgd}}$ ($H_t{=}0.80$) cuts saturation from $94.0\%{\to}0.00\%$ on \textit{L\_RST} (15 Ep30 runs) and $87.3\%{\to}0.23\%$ on HybridMIRNet CNN (Ep20), improving moderate-to-high noise robustness on \textit{L\_RST} (11/20 untouched \textit{eval15}, 13/20 $n{=}50$) while revealing mild-noise \textit{IsupOnly} wins, modest seed-level margins, and a mechanistically explained heavy-noise CNN reversal.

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
)

with open("paper/main.tex", "w", encoding="utf-8") as f:
    f.write(tex)

with open("paper/compile_notes.txt", "w", encoding="utf-8") as f:
    f.write("""Overleaf / IEEEtran Compilation Notes (6-Page Main Study + 3-Page Supp.)
========================================================================
1. Upload to Overleaf (pdfLaTeX):
   - paper/main.tex
   - paper/references.bib
   - paper_figures/focused/fig01_arch_simple.png
   - Results/phase2_diag_btgd.png
   - paper_figures/focused/btgd_ht_curve_clean.png
   - paper_figures/focused/fig_cross_arch_comparison.png
   - paper_figures/focused/fig_multinoise_n50.png
2. Toggle line 5: \\blindtrue (double-blind) / \\blindfalse (camera-ready).
3. Companion Supplementary PDFs:
   - Paper_Focused_IEEE_supp.pdf / Paper_Focused_IEEE_supp_blind.pdf
   (Tables S1-S7, Figs. S1-S2, branch knockout, full Ep30 & eval15 stats).
4. Submit checklist: compile main.tex on Overleaf, run iThenticate, advisor review.
""")
print("Synced paper/main.tex and paper/compile_notes.txt!")

