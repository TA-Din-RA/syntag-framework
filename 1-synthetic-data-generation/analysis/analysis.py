import json
import re
import hashlib
import random
import logging
from pathlib import Path
from collections import Counter
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from tqdm import tqdm

# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "synthetic_output" / "checkpoints"
OUTPUT_DIR = BASE_DIR / "analysis" / "analysis_output"
PLOTS_DIR = OUTPUT_DIR / "plots"

SELF_BLEU_SAMPLE = 1070   

DATA_TYPES = ["berita", "abstrak", "tweet"]
DISPLAY_NAMES = {
    "berita": "News",
    "abstrak": "Paper Abstract",
    "tweet": "Social Media"
}

# ─────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────

OUTPUT_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    """Tokenisasi sederhana: lowercase + split non-alfanumerik."""
    text = text.lower()
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def get_ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def find_input_file(data_type: str) -> Path | None:
    files = sorted(INPUT_DIR.glob(f"{data_type}_*.json"), reverse=True)
    return files[0] if files else None


def load_texts(data_type: str) -> list[str]:
    files = sorted(INPUT_DIR.glob(f"{data_type}_*.json"), reverse=True)

    if not files:
        log.warning(f"File tidak ditemukan untuk: {data_type}")
        return []

    file_path = files[0]

    with open(file_path, "r", encoding="utf-8") as fp:
        docs = json.load(fp)

    field_map = {"berita": "text", "abstrak": "text", "tweet": "text"}
    field = field_map.get(data_type, "text")

    texts = []
    for doc in docs:
        t = doc.get(field, doc.get("text", "")).strip()
        if t:
            texts.append(t)

    log.info(f"[{data_type}] {len(texts)} teks dimuat dari {file_path.name}")
    return texts

# ─────────────────────────────────────────────
# METRIK 1: STATISTIK PANJANG KATA
# ─────────────────────────────────────────────

def compute_word_stats(texts: list[str]) -> dict:
    counts = [len(tokenize(t)) for t in texts]
    return {
        "mean":   round(float(np.mean(counts)), 2),
        "median": round(float(np.median(counts)), 2),
        "min":    int(np.min(counts)),
        "max":    int(np.max(counts)),
        "counts": counts,
    }

def compute_duplicates(texts: list[str]) -> dict:
    # Exact duplicate via MD5 hash
    hashes = [hashlib.md5(t.strip().lower().encode()).hexdigest() for t in texts]
    hash_counts = Counter(hashes)
    exact_dupes = sum(v - 1 for v in hash_counts.values() if v > 1)

    def normalize(t):
        t = re.sub(r'\d+', '', t.lower())
        t = re.sub(r'[^\w\s]', '', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    norm_hashes   = [hashlib.md5(normalize(t).encode()).hexdigest() for t in texts]
    norm_counts   = Counter(norm_hashes)
    near_dupes    = sum(v - 1 for v in norm_counts.values() if v > 1)

    total = len(texts)
    return {
        "total":              total,
        "exact_duplicates":   exact_dupes,
        "near_duplicates":    near_dupes,
        "exact_dupe_pct":     round(exact_dupes / total * 100, 2),
        "near_dupe_pct":      round(near_dupes / total * 100, 2),
        "unique_exact":       total - exact_dupes,
        "unique_exact_pct":   round((total - exact_dupes) / total * 100, 2),
    }

# ─────────────────────────────────────────────
# METRIK 3: SELF-BLEU
# ─────────────────────────────────────────────

def compute_self_bleu(texts: list[str], sample_size: int = SELF_BLEU_SAMPLE) -> dict:
    if len(texts) > sample_size:
        sampled = random.sample(texts, sample_size)
    else:
        sampled = texts

    tokenized = [tokenize(t) for t in sampled]
    smoother  = SmoothingFunction().method1
    scores    = []

    log.info(f"  Menghitung Self-BLEU pada {len(sampled)} sampel...")
    for i, hyp in enumerate(tqdm(tokenized, desc="  Self-BLEU", ncols=70)):
        refs = [tokenized[j] for j in range(len(tokenized)) if j != i]
        refs_sample = random.sample(refs, min(50, len(refs)))
        score = sentence_bleu(refs_sample, hyp, smoothing_function=smoother)
        scores.append(score)

    return {
        "mean":   round(float(np.mean(scores)), 4),
        "median": round(float(np.median(scores)), 4),
        "sample_size": len(sampled),
        "scores": scores,
        "interpretation": (
            "very diverse"  if np.mean(scores) < 0.3 else
            "moderately diverse"   if np.mean(scores) < 0.5 else
            "low diversity"  if np.mean(scores) < 0.7 else
            "not diverse"
        )
    }

# ─────────────────────────────────────────────
# METRIK 4: TYPE-TOKEN RATIO (TTR)
# ─────────────────────────────────────────────

def compute_ttr(texts: list[str]) -> dict:
    ttrs = []
    for t in texts:
        tokens = tokenize(t)
        if not tokens:
            continue
        ttr = len(set(tokens)) / len(tokens)
        ttrs.append(ttr)

    return {
        "per_doc_mean":   round(float(np.mean(ttrs)), 4),
        "per_doc_median": round(float(np.median(ttrs)), 4),
        "per_doc_std":    round(float(np.std(ttrs)), 4),
        "ttrs":           ttrs,
    }


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────

COLORS = {
    "berita":  "#4A90D9",
    "abstrak": "#E67E3F",
    "tweet":   "#5AB98B",
}

def plot_word_count_dist(all_stats: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    fig.suptitle("Word Count Distribution", fontsize=14, fontweight="bold", y=1.02)

    for ax, dtype in zip(axes, DATA_TYPES):
        if dtype not in all_stats:
            continue
        counts = all_stats[dtype]["word_stats"]["counts"]
        color  = COLORS[dtype]
        ax.hist(counts, bins=30, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
        mean = all_stats[dtype]["word_stats"]["mean"]
        ax.axvline(mean, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean:.0f}")
        ax.set_title(DISPLAY_NAMES.get(dtype, dtype), fontweight="bold")
        ax.set_xlabel("Number of word")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "word_count_dist.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Plot disimpan: word_count_dist.png")


def plot_ttr(all_stats: dict):
    fig, ax = plt.subplots(figsize=(8, 5))

    labels = [DISPLAY_NAMES.get(d, d) for d in DATA_TYPES if d in all_stats]
    per_doc  = [all_stats[d]["ttr"]["per_doc_mean"]  for d in DATA_TYPES if d in all_stats]
    colors   = [COLORS[d] for d in DATA_TYPES if d in all_stats]

    x      = np.arange(len(labels))
    width  = 0.35

    bars1 = ax.bar(x, per_doc, width,
                   color=colors, alpha=0.85)

    ax.set_title("Average Type-Token Ratio (TTR)", fontsize=13, fontweight="bold")
    ax.set_ylabel("TTR (0-1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "ttr_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Plot disimpan: ttr_comparison.png")


def plot_self_bleu(all_stats: dict):
    fig, ax = plt.subplots(figsize=(8, 5))

    for dtype in DATA_TYPES:
        if dtype not in all_stats:
            continue
        scores = all_stats[dtype]["self_bleu"]["scores"]
        ax.hist(scores, bins=25, alpha=0.6, label=DISPLAY_NAMES.get(dtype, dtype),
                color=COLORS[dtype], edgecolor="white", linewidth=0.5)

    ax.set_title("Self-BLEU Score Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Self-BLEU Score")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "self_bleu.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("  Plot disimpan: self_bleu.png")

# ─────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────

def save_report(all_stats: dict):
    clean = {}
    for dtype, stats in all_stats.items():
        clean[dtype] = {
            "word_stats": {k: v for k, v in stats["word_stats"].items() if k != "counts"},
            "duplicates": stats["duplicates"],
            "self_bleu":  {k: v for k, v in stats["self_bleu"].items()  if k != "scores"},
            "ttr":        {k: v for k, v in stats["ttr"].items()         if k != "ttrs"},
        }

    with open(OUTPUT_DIR / "report.json", "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)

    # Summary teks
    lines = []
    lines.append("=" * 60)
    lines.append("STATISTICAL ANALYSIS — SYNTHETIC DATA")
    lines.append("=" * 60)

    for dtype, stats in clean.items():
        lines.append(f"\n{'─'*40}")
        lines.append(f"  {DISPLAY_NAMES.get(dtype, dtype)}")
        lines.append(f"{'─'*40}")

        ws = stats["word_stats"]
        lines.append(f"  Word Count     : mean={ws['mean']}, median={ws['median']}, "
                     f"min={ws['min']}, max={ws['max']}")

        dup = stats["duplicates"]
        lines.append(f"  Exact Duplicate  : {dup['exact_duplicates']} ({dup['exact_dupe_pct']}%)")
        lines.append(f"  Near Duplicate   : {dup['near_duplicates']} ({dup['near_dupe_pct']}%)")
        lines.append(f"  Unique Data      : {dup['unique_exact']} ({dup['unique_exact_pct']}%)")

        sb = stats["self_bleu"]
        lines.append(f"  Self-BLEU       : mean={sb['mean']}, median={sb['median']} "
                     f"→ {sb['interpretation']} (n={sb['sample_size']})")

        ttr = stats["ttr"]
        lines.append(f"  TTR      : mean={ttr['per_doc_mean']}, std={ttr['per_doc_std']}")

    lines.append("\n" + "=" * 60)

    summary_text = "\n".join(lines)
    with open(OUTPUT_DIR / "report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)

# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("STATISTICAL ANALYSIS — SYNTHETIC DATA")
    log.info(f"Input  : {INPUT_DIR.resolve()}")
    log.info(f"Output : {OUTPUT_DIR.resolve()}")
    log.info("=" * 60)

    all_stats = {}

    for dtype in DATA_TYPES:
        texts = load_texts(dtype)
        if not texts:
            continue

        log.info(f"\n[{dtype.upper()}] Menghitung metrik...")

        stats = {}

        log.info("  1/4 Statistik panjang kata...")
        stats["word_stats"] = compute_word_stats(texts)

        log.info("  2/4 Deteksi duplikat...")
        stats["duplicates"] = compute_duplicates(texts)

        log.info("  3/4 Self-BLEU...")
        stats["self_bleu"] = compute_self_bleu(texts)

        log.info("  4/4 Type-Token Ratio...")
        stats["ttr"] = compute_ttr(texts)

        all_stats[dtype] = stats

    if not all_stats:
        log.error("Tidak ada data yang bisa dianalisis. Pastikan folder synthetic_output berisi file JSON.")
        return

    log.info("\nMembuat visualisasi...")
    plot_word_count_dist(all_stats)
    plot_ttr(all_stats)
    plot_self_bleu(all_stats)

    log.info("\nMenyimpan laporan...")
    save_report(all_stats)

    log.info(f"\nSelesai. Output tersimpan di: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()