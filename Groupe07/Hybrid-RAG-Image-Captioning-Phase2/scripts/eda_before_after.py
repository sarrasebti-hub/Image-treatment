"""Comprehensive Before vs. After Preprocessing EDA for MS-COCO splits.

Covers PDF Section 4.3 & instructor clarifications:
- Top-50 object class frequency (COCO GT + optional YOLO detections)
- Scene complexity (objects/image, spatial relationship distribution)
- Textual statistics (before vs. after cleaning: length, vocab size, POS)
- Diversity analysis (color/shape attributes, indoor/outdoor, day/night)
- Visualizations (histograms, bar charts, top-15 object co-occurrence matrix)
"""

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
SPLITS_PATH = BASE_DIR / "dataset" / "dataset_splits.json"
OUT_DIR = BASE_DIR / "dataset" / "visualizations" / "phase2_eda"
OUT_JSON = BASE_DIR / "dataset" / "eda_before_after.json"

COLORS = {
    "red", "blue", "green", "yellow", "black", "white", "brown",
    "gray", "grey", "orange", "pink", "purple", "silver", "gold",
}
SHAPES = {
    "round", "square", "rectangular", "circular", "oval", "tall",
    "short", "long", "small", "large", "big", "tiny", "huge",
}
INDOOR_KW = {
    "kitchen", "bathroom", "bedroom", "living", "room", "table", "desk",
    "couch", "sofa", "bed", "toilet", "sink", "refrigerator", "oven",
    "microwave", "indoor", "indoors", "office", "classroom",
}
OUTDOOR_KW = {
    "street", "road", "sidewalk", "park", "beach", "ocean", "sky",
    "tree", "trees", "grass", "mountain", "field", "outdoor", "outdoors",
    "snow", "water", "lake", "river", "bridge", "yard",
}
DAY_KW = {"day", "daylight", "sunny", "sunlight", "morning", "afternoon", "bright"}
NIGHT_KW = {"night", "nighttime", "dark", "evening", "lights", "illuminated"}


def clean_caption_text(text: str) -> str:
    """Apply documented retrieval cleaning: lowercase, strip punct, norm spaces."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ensure_nltk_pos():
    import nltk
    for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


def compute_pos_distribution(captions, max_samples=5000):
    import nltk
    ensure_nltk_pos()
    counts = Counter()
    sample = captions[:max_samples]
    for cap in sample:
        tokens = re.findall(r"\b[a-zA-Z]+\b", cap)
        try:
            tagged = nltk.pos_tag(tokens)
            for _, tag in tagged:
                if tag.startswith("NN"):
                    counts["Noun (NN*)"] += 1
                elif tag.startswith("VB"):
                    counts["Verb (VB*)"] += 1
                elif tag.startswith("JJ"):
                    counts["Adjective (JJ*)"] += 1
                elif tag.startswith("RB"):
                    counts["Adverb (RB*)"] += 1
                elif tag.startswith("IN"):
                    counts["Preposition (IN)"] += 1
                elif tag.startswith("DT"):
                    counts["Determiner (DT)"] += 1
                else:
                    counts["Other"] += 1
        except Exception:
            break
    return dict(counts)


def spatial_relation(b1, b2):
    """Classify pairwise spatial relation from [x, y, w, h] boxes."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0

    # IoU check for overlap
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = w1 * h1 + w2 * h2 - inter
    if union > 0 and (inter / union) > 0.15:
        return "overlapping"

    dx, dy = cx2 - cx1, cy2 - cy1
    if abs(dx) >= abs(dy):
        return "left_of" if dx > 0 else "right_of"
    return "above" if dy > 0 else "below"


def analyze_instances_multi(inst_path: Path, split_id_sets: dict[str, set]):
    with open(inst_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    all_wanted = set().union(*split_id_sets.values())
    by_img = defaultdict(list)
    for ann in data["annotations"]:
        iid = ann["image_id"]
        if iid in all_wanted:
            by_img[iid].append((cat_map[ann["category_id"]], ann["bbox"]))

    results = {}
    for split_name, selected_ids in split_id_sets.items():
        class_counts = Counter()
        objs_per_img = []
        co_occ = Counter()
        spatial_counts = Counter()

        for img_id in selected_ids:
            items = by_img.get(img_id, [])
            objs_per_img.append(len(items))
            unique_cats = sorted({cat for cat, _ in items})
            for cat, _ in items:
                class_counts[cat] += 1
            for a, b in combinations(unique_cats, 2):
                co_occ[(a, b)] += 1
            for (_, b1), (_, b2) in combinations(items[:6], 2):
                spatial_counts[spatial_relation(b1, b2)] += 1

        results[split_name] = {
            "total_images": len(selected_ids),
            "images_with_annotations": sum(1 for x in objs_per_img if x > 0),
            "empty_images": sum(1 for x in objs_per_img if x == 0),
            "total_objects": int(sum(objs_per_img)),
            "avg_objects_per_image": round(float(np.mean(objs_per_img)), 3),
            "median_objects_per_image": float(np.median(objs_per_img)),
            "max_objects_per_image": int(max(objs_per_img)) if objs_per_img else 0,
            "unique_categories": len(class_counts),
            "top_50_categories": dict(class_counts.most_common(50)),
            "spatial_relations": dict(spatial_counts),
            "objs_per_img_list": objs_per_img,
            "co_occ": co_occ,
            "class_counts": class_counts,
        }
    return results


def analyze_captions_before_after(cap_json: Path):
    with open(cap_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_caps = [a["caption"] for a in data["annotations"]]
    clean_caps = [clean_caption_text(c) for c in raw_caps]

    raw_lens = [len(c.split()) for c in raw_caps]
    clean_lens = [len(c.split()) for c in clean_caps]

    raw_vocab = set()
    for c in raw_caps:
        raw_vocab.update(c.split())
    clean_vocab = set()
    for c in clean_caps:
        clean_vocab.update(c.split())

    color_counts = Counter()
    shape_counts = Counter()
    context_counts = Counter()

    for c in clean_caps:
        words = set(c.split())
        for w in words & COLORS:
            color_counts[w] += 1
        for w in words & SHAPES:
            shape_counts[w] += 1
        if words & INDOOR_KW:
            context_counts["indoor"] += 1
        if words & OUTDOOR_KW:
            context_counts["outdoor"] += 1
        if words & DAY_KW:
            context_counts["day"] += 1
        if words & NIGHT_KW:
            context_counts["night"] += 1

    return {
        "num_captions": len(raw_caps),
        "before_preprocessing": {
            "avg_tokens": round(float(np.mean(raw_lens)), 3),
            "std_tokens": round(float(np.std(raw_lens)), 3),
            "min_tokens": int(min(raw_lens)),
            "max_tokens": int(max(raw_lens)),
            "vocab_size": len(raw_vocab),
        },
        "after_preprocessing": {
            "avg_tokens": round(float(np.mean(clean_lens)), 3),
            "std_tokens": round(float(np.std(clean_lens)), 3),
            "min_tokens": int(min(clean_lens)),
            "max_tokens": int(max(clean_lens)),
            "vocab_size": len(clean_vocab),
        },
        "pos_distribution_5k_sample": compute_pos_distribution(raw_caps),
        "top_colors": dict(color_counts.most_common(15)),
        "top_shapes": dict(shape_counts.most_common(15)),
        "context_mentions": dict(context_counts),
        "_raw_lens": raw_lens,
        "_clean_lens": clean_lens,
    }


def make_plots(inst_stats, cap_stats):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Top-50 COCO object classes
    top50 = list(inst_stats["top_50_categories"].items())
    labels = [k for k, _ in top50][::-1]
    vals = [v for _, v in top50][::-1]
    plt.figure(figsize=(11, 13))
    plt.barh(labels, vals, color="#2b6cb0")
    plt.title("Top 50 COCO Object Categories (Train KB, n=10,000)")
    plt.xlabel("Instance Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top50_coco_objects.png", dpi=150)
    plt.close()

    # 2. Before vs After caption length histogram
    plt.figure(figsize=(10, 5))
    bins = range(1, 35)
    plt.hist(cap_stats["_raw_lens"], bins=bins, alpha=0.55, label="Before (raw whitespace tokens)")
    plt.hist(cap_stats["_clean_lens"], bins=bins, alpha=0.55, label="After (cleaned & normalized)")
    plt.title("Caption Token Length: Before vs. After Preprocessing (Train KB)")
    plt.xlabel("Tokens per caption")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "before_after_caption_length.png", dpi=150)
    plt.close()

    # 3. Co-occurrence heatmap (Top 15 objects)
    top15 = [k for k, _ in inst_stats["class_counts"].most_common(15)]
    mat = np.zeros((15, 15), dtype=int)
    for i, a in enumerate(top15):
        for j, b in enumerate(top15):
            if i == j:
                mat[i, j] = inst_stats["class_counts"][a]
            else:
                key = tuple(sorted((a, b)))
                mat[i, j] = inst_stats["co_occ"].get(key, 0)
    plt.figure(figsize=(10, 8))
    plt.imshow(np.log1p(mat), cmap="YlGnBu")
    plt.xticks(range(15), top15, rotation=45, ha="right")
    plt.yticks(range(15), top15)
    plt.colorbar(label="log(1 + co-occurrence)")
    plt.title("Top-15 Object Co-occurrence Matrix (Train KB)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "object_cooccurrence_heatmap.png", dpi=150)
    plt.close()

    # 4. POS distribution
    pos = cap_stats["pos_distribution_5k_sample"]
    if pos:
        plt.figure(figsize=(9, 5))
        plt.bar(list(pos.keys()), list(pos.values()), color="#2f855a")
        plt.xticks(rotation=25, ha="right")
        plt.title("Part-of-Speech (POS) Distribution (5,000 Train Captions)")
        plt.ylabel("Token count")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "pos_distribution.png", dpi=150)
        plt.close()

    # 5. Diversity (Colors & Contexts)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = cap_stats["top_colors"]
    axes[0].barh(list(colors.keys())[::-1], list(colors.values())[::-1], color="#dd6b20")
    axes[0].set_title("Top Color Attributes in Captions")
    ctx = cap_stats["context_mentions"]
    axes[1].bar(list(ctx.keys()), list(ctx.values()), color="#805ad5")
    axes[1].set_title("Scene Context Mentions")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "diversity_attributes_context.png", dpi=150)
    plt.close()


def main():
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    print("Analyzing COCO instances (Train, Validation, Test)...", flush=True)
    tr_va_inst = analyze_instances_multi(
        ANNOTATIONS_DIR / "instances_train2017.json",
        {"train": set(splits["train"]), "validation": set(splits["validation"])},
    )
    train_inst = tr_va_inst["train"]
    val_inst = tr_va_inst["validation"]
    test_inst = analyze_instances_multi(
        ANNOTATIONS_DIR / "instances_val2017.json",
        {"test": set(splits["test"])},
    )["test"]

    print("Analyzing captions Before vs. After preprocessing...")
    train_cap = analyze_captions_before_after(PROCESSED_DIR / "train_captions.json")
    val_cap = analyze_captions_before_after(PROCESSED_DIR / "validation_captions.json")
    test_cap = analyze_captions_before_after(PROCESSED_DIR / "test_captions.json")

    print("Generating Phase 2 EDA visualizations...")
    make_plots(train_inst, train_cap)

    def strip_private(d):
        return {k: v for k, v in d.items() if not k.startswith("_") and k not in ("objs_per_img_list", "co_occ", "class_counts")}

    report = {
        "train": {"instances": strip_private(train_inst), "captions": strip_private(train_cap)},
        "validation": {"instances": strip_private(val_inst), "captions": strip_private(val_cap)},
        "test": {"instances": strip_private(test_inst), "captions": strip_private(test_cap)},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved EDA report: {OUT_JSON}")
    print(f"Saved plots in: {OUT_DIR}")


if __name__ == "__main__":
    main()
