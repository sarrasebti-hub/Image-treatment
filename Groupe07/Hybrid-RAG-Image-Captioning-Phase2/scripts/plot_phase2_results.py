"""Generate 4 publication-grade Phase 2 analytical figures from verified JSON results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "evaluation" / "results_phase2"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.8,
})


def plot_retrieval():
    data = json.loads((RES_DIR / "retrieval_eval_noncircular.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    criteria = [
        ("coco_gt_jaccard_0.5", "COCO GT Objects (Jaccard ≥ 0.5)"),
        ("sbert_cosine_0.55", "SBERT Captions (Cosine ≥ 0.55)"),
    ]
    metrics = ["P@5", "P@10", "MRR@10"]
    methods = ["Dense", "Sparse", "Hybrid"]
    colors = ["#60a5fa", "#f59e0b", "#1d4ed8"]

    x = np.arange(len(metrics))
    w = 0.25
    for ax, (key, title) in zip(axes, criteria):
        d = data[key]
        for idx, (m, col) in enumerate(zip(methods, colors)):
            vals = [d[m][met] for met in metrics]
            bars = ax.bar(x + (idx - 1) * w, vals, w, label=m, color=col, edgecolor="#1f2937", linewidth=0.5)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}",
                        ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 0.88)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Score")
    axes[1].legend(loc="upper left", frameon=True)
    fig.suptitle("Non-Circular Retrieval Evaluation (Validation Set, n = 99)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "phase2_retrieval_noncircular.png", dpi=180, bbox_inches="tight")
    plt.close()


def plot_caption_quality():
    data = json.loads((RES_DIR / "phase2_final_gpu_eval.json").read_text(encoding="utf-8"))
    systems = data["systems"]
    labels = [
        "BLIP\n(test99)",
        "Hybrid v2\n(test99)",
        "Pure Small\n(test99)",
        "Pure Base\n(test99)",
        "Pure Base\n(val100)",
        "Pure Base\n(test1000)",
        "Oracle\n(test99)",
    ]
    cider = [s["caption_metrics"]["CIDEr"] for s in systems]
    meteor = [s["caption_metrics"]["METEOR"] for s in systems]
    rouge = [s["caption_metrics"]["ROUGE-L"] for s in systems]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    b1 = ax.bar(x - w, cider, w, label="CIDEr (Primary)", color="#1e40af", edgecolor="#111827", linewidth=0.5)
    b2 = ax.bar(x, meteor, w, label="METEOR", color="#0d9488", edgecolor="#111827", linewidth=0.5)
    b3 = ax.bar(x + w, rouge, w, label="ROUGE-L", color="#d97706", edgecolor="#111827", linewidth=0.5)

    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 3.05)
    ax.set_ylabel("Metric Score")
    ax.set_title("Caption Quality Across Baselines, Pure Hybrid RAG (100 vs. 1,000), and Oracle", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "phase2_caption_quality.png", dpi=180, bbox_inches="tight")
    plt.close()


def plot_hallucinations():
    gpu_eval = json.loads((RES_DIR / "phase2_final_gpu_eval.json").read_text(encoding="utf-8"))
    gr_eval = json.loads((RES_DIR / "test99_grounded_vs_unfiltered.json").read_text(encoding="utf-8"))
    sys_map = {s["name"]: s["hallucination_metrics"] for s in gpu_eval["systems"]}
    sys_map["Pure_Unfiltered_99"] = gr_eval["systems"][0]["hallucination_metrics"]

    ordered = [
        ("BLIP_Baseline_99", "BLIP\n(test99)"),
        ("Hybrid_RAG_v2_99", "Hybrid v2\n(test99)"),
        ("Pure_Unfiltered_99", "Pure Unfiltered\n(test99)"),
        ("Pure_Hybrid_small_99", "Pure Grounded\n(test99)"),
        ("Pure_Hybrid_base_99", "Pure Base\n(test99)"),
        ("Pure_Hybrid_base_1000", "Pure Base\n(test1000)"),
    ]
    x = np.arange(len(ordered))
    w = 0.2
    chair_s = [sys_map[k]["CHAIR_s"] * 100 for k, _ in ordered]
    chair_i = [sys_map[k]["CHAIR_i"] * 100 for k, _ in ordered]
    attr_h = [sys_map[k]["attribute_hallucination_rate"] * 100 for k, _ in ordered]
    rel_h = [sys_map[k]["relation_hallucination_rate"] * 100 for k, _ in ordered]

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.bar(x - 1.5 * w, chair_s, w, label="CHAIR_s (Sentence %)", color="#dc2626", edgecolor="#111827", linewidth=0.5)
    ax.bar(x - 0.5 * w, chair_i, w, label="CHAIR_i (Instance %)", color="#f97316", edgecolor="#111827", linewidth=0.5)
    ax.bar(x + 0.5 * w, attr_h, w, label="Attribute Halluc. (%)", color="#7c3aed", edgecolor="#111827", linewidth=0.5)
    ax.bar(x + 1.5 * w, rel_h, w, label="Relation Halluc. (%)", color="#2563eb", edgecolor="#111827", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in ordered])
    ax.set_ylabel("Hallucination Rate (%)")
    ax.set_ylim(0, 52)
    ax.set_title("Three-Category Hallucination Comparison (Lower is Better)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "phase2_hallucinations.png", dpi=180, bbox_inches="tight")
    plt.close()


def plot_calibration():
    gpu_eval = json.loads((RES_DIR / "phase2_final_gpu_eval.json").read_text(encoding="utf-8"))
    target = next(s for s in gpu_eval["systems"] if s["name"] == "Pure_Hybrid_base_1000")
    bins = target["uncertainty"]["ece"]["bins"]
    ece_val = target["uncertainty"]["ece"]["ECE"]

    confs = [b["avg_confidence"] for b in bins]
    quals = [b["avg_quality"] for b in bins]
    counts = [b["count"] for b in bins]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="#6b7280", label="Perfect Calibration")
    ax.plot(confs, quals, "o-", color="#1d4ed8", linewidth=2, markersize=6, label=f"FLAN-T5-base (test1000, ECE={ece_val:.4f})")
    for cx, qy, cnt in zip(confs, quals, counts):
        ax.annotate(f"n={cnt}", (cx, qy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Mean Sequence Log-Prob Confidence")
    ax.set_ylabel("Empirical High-Quality Rate (CIDEr ≥ 1.0)")
    ax.set_title("Uncertainty Reliability Diagram (test1000, n = 1,000)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "phase2_calibration_ece.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_retrieval()
    plot_caption_quality()
    plot_hallucinations()
    plot_calibration()
    print("Generated 4 Phase 2 figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
