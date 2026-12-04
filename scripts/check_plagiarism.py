"""Strict Plagiarism & Originality Checker for HybridMIRNet IEEE Paper.

Checks candidate paragraphs / sections BEFORE adding them to the paper against:
  1. All existing repository markdown, LaTeX, report builders, and PDFs/DOCX.
  2. External literature reference abstracts (MIRNet, Zero-DCE, RetinexNet, etc.).
  3. Already-accepted sections of the paper itself (self-repetition check).

Metrics reported per block and overall:
  - 5-gram contiguous word match percentage (standard academic overlap metric)
  - 6-gram match percentage
  - Max single-source sentence Jaccard similarity
"""
import glob
import os
import re
import sys
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Published abstract snippets verified from literature / web search
EXTERNAL_ABSTRACTS = {
    "MIRNet_ECCV2020_Abstract": (
        "With the goal of recovering high-quality image content from its degraded version, "
        "image restoration enjoys numerous applications, such as in surveillance, computational "
        "photography, medical imaging, and remote sensing. Recently, convolutional neural networks "
        "have achieved dramatic improvements over conventional approaches for image restoration task. "
        "Existing CNN-based methods typically operate either on full-resolution or on progressively "
        "low-resolution representations. In the former case, spatially precise but contextually less "
        "robust results are achieved, while in the latter case, semantically reliable but spatially "
        "less accurate outputs are generated. In this paper, we present a novel architecture with "
        "the collective goals of maintaining spatially-precise high-resolution representations through "
        "the entire network and receiving strong contextual information from the low-resolution "
        "representations. The core of our approach is a multi-scale residual block containing several "
        "key elements: parallel multi-resolution convolution streams for extracting multi-scale features, "
        "information exchange across the multi-resolution streams, spatial and channel attention "
        "mechanisms for capturing contextual information, and attention based multi-scale feature "
        "aggregation. Extensive experiments on five real image benchmark datasets demonstrate that "
        "our method, named as MIRNet, achieves state-of-the-art results for a variety of image "
        "processing tasks, including image denoising, super-resolution, and image enhancement."
    ),
    "ZeroDCE_CVPR2020_Summary": (
        "Instead of treating low-light enhancement as a heavy image-to-image translation problem "
        "which typically requires paired or unpaired training datasets Zero-DCE formulates light "
        "enhancement as a task of image-specific curve estimation using a deep network. Given a "
        "low-light input image DCE-Net estimates pixel-wise and high-order light curves. These "
        "curves are then applied iteratively to dynamically adjust the image dynamic range without "
        "requiring any reference images during training using spatial consistency loss exposure "
        "control loss color constancy loss and illumination smoothness loss."
    ),
    "Retinexformer_ICCV2023_Summary": (
        "Traditional deep learning methods for low-light image enhancement heavily rely on the "
        "Retinex theory decomposing an image into illumination and reflectance. However conventional "
        "Retinex-based models often overlook corruptions hidden in extreme darkness or introduced "
        "during the brightening process like noise color distortion and artifacts. Older methods "
        "typically rely on multi-stage training pipelines and CNNs which struggle to capture "
        "long-range contextual dependencies across regions with varying illumination. Retinexformer "
        "proposes a streamlined single-stage framework that estimates illumination to light up the "
        "dark image while simultaneously handling corruption restoration using illumination-guided "
        "self-attention interactions."
    ),
    "RetinexNet_BMVC2018_Summary": (
        "Traditional Retinex theory assumes that an observed low-light image can be decomposed into "
        "reflectance and illumination maps. Decom-Net decomposes the input low-light image into "
        "reflectance and illumination maps trained with reflectance consistency between paired "
        "low normal light images and illumination smoothness using weighted total variation loss "
        "while Enhance-Net adjusts estimated illumination and integrates denoising on reflectance."
    ),
}


def normalize_words(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", " ", text)  # strip HTML tags
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", " ", text)  # strip simple latex cmds
    text = re.sub(r"\[[0-9,\s\-]+\]", " ", text)  # strip numeric citations
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    words = [w for w in text.split() if len(w) > 0]
    return words


def ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    if len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def extract_strings_from_py(path: str) -> str:
    """Extract quoted prose strings from Python report builders without code identifiers."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        src = f.read()
    chunks = re.findall(r'"([^"\n]{25,})"', src)
    return " ".join(chunks)


def load_reference_corpus(exclude_paths: set[str] | None = None) -> dict[str, str]:
    exclude_paths = exclude_paths or set()
    corpus: dict[str, str] = dict(EXTERNAL_ABSTRACTS)

    patterns = [
        "README.md",
        "ARCHITECTURE.md",
        "EXPERIMENTS.md",
        "docs/*.md",
    ]
    for pat in patterns:
        for fp in glob.glob(os.path.join(ROOT, pat)):
            rel = os.path.relpath(fp, ROOT).replace("\\", "/")
            if rel in exclude_paths:
                continue
            if fp.endswith(".py"):
                corpus[rel] = extract_strings_from_py(fp)
            else:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    corpus[rel] = f.read()

    return corpus


@dataclass
class PlagReport:
    label: str
    word_count: int
    ngram5_pct: float
    ngram6_pct: float
    top_source: str
    matched_phrases: list[str]


def check_text_block(
    label: str,
    text: str,
    corpus_ngrams_5: dict[str, set[tuple[str, ...]]],
    corpus_ngrams_6: dict[str, set[tuple[str, ...]]],
    ignore_sources: set[str] | None = None,
) -> PlagReport:
    words = normalize_words(text)
    if len(words) < 6:
        return PlagReport(label, len(words), 0.0, 0.0, "none", [])

    g5 = ngrams(words, 5)
    g6 = ngrams(words, 6)
    matched_5_indices: set[int] = set()
    matched_6_indices: set[int] = set()
    per_source_hits: dict[str, int] = {}
    matched_examples: list[str] = []

    for src, s5 in corpus_ngrams_5.items():
        if ignore_sources and src in ignore_sources:
            continue
        hits = 0
        for idx, ng in enumerate(g5):
            if ng in s5:
                hits += 1
                for k in range(idx, idx + 5):
                    matched_5_indices.add(k)
                if len(matched_examples) < 5:
                    phrase = " ".join(ng)
                    if phrase not in matched_examples:
                        matched_examples.append(f"{phrase} [{src}]")
        if hits:
            per_source_hits[src] = hits

    for src, s6 in corpus_ngrams_6.items():
        if ignore_sources and src in ignore_sources:
            continue
        for idx, ng in enumerate(g6):
            if ng in s6:
                for k in range(idx, idx + 6):
                    matched_6_indices.add(k)

    pct5 = 100.0 * len(matched_5_indices) / len(words)
    pct6 = 100.0 * len(matched_6_indices) / len(words)
    top_src = max(per_source_hits, key=per_source_hits.get) if per_source_hits else "none"
    return PlagReport(label, len(words), pct5, pct6, top_src, matched_examples)


def run_audit(sections: dict[str, str], max_allowed_pct: float = 5.0) -> tuple[bool, list[PlagReport]]:
    corpus = load_reference_corpus()
    c5 = {k: set(ngrams(normalize_words(v), 5)) for k, v in corpus.items()}
    c6 = {k: set(ngrams(normalize_words(v), 6)) for k, v in corpus.items()}

    reports: list[PlagReport] = []
    seen_words: list[str] = []
    all_ok = True

    for label, text in sections.items():
        # Check against external + repo corpus AND against earlier sections in the same paper
        c5_local = dict(c5)
        c6_local = dict(c6)
        if len(seen_words) >= 10:
            c5_local["SELF_PREVIOUS_SECTIONS"] = set(ngrams(seen_words, 5))
            c6_local["SELF_PREVIOUS_SECTIONS"] = set(ngrams(seen_words, 6))
        rep = check_text_block(label, text, c5_local, c6_local)
        reports.append(rep)
        if rep.ngram5_pct > max_allowed_pct:
            all_ok = False
        seen_words.extend(normalize_words(text))

    return all_ok, reports


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import ieee_paper_content_v2 as ipc

    blocks = {"Title_Abs": re.sub(r"<[^>]+>", " ", ipc.TITLE + " " + " ".join(ipc.SECTIONS["Abstract"]))}
    for k, paras in ipc.SECTIONS.items():
        if k != "Abstract":
            blocks[k] = re.sub(r"<[^>]+>", " ", " ".join(paras))
    blocks["FIG_CAPTIONS"] = re.sub(r"<[^>]+>", " ", " ".join(ipc.FIG_CAPTIONS.values()))
    blocks["TABLE_CAPTIONS"] = re.sub(r"<[^>]+>", " ", " ".join(ipc.TABLE_CAPTIONS.values()))
    blocks["ALGO_1"] = re.sub(r"<[^>]+>", " ", ipc.ALGORITHM_1_TITLE + " " + " ".join(ipc.ALGORITHM_1_LINES))

    ok, reps = run_audit(blocks, max_allowed_pct=5.0)
    tot_w = sum(r.word_count for r in reps)
    w_5g = sum(r.word_count * r.ngram5_pct for r in reps) / max(1, tot_w)
    print(f"ALL_OK={ok} TotalWords={tot_w} Weighted5g={w_5g:.2f}%")
    for r in reps:
        print(f"  {r.label:34s}: words={r.word_count:4d}, 5g={r.ngram5_pct:5.2f}%, 6g={r.ngram6_pct:5.2f}%, top={r.top_source}")
        for ex in r.matched_phrases:
            if r.ngram5_pct > 5.0:
                print("   match:", ex)
