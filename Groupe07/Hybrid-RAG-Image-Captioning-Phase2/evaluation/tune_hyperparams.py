"""10-Fold Cross-Validation Hyperparameter Tuning on Validation Set (PDF Sec. 9).

Tunes on the 100 validation images using 10-fold CV and selects values maximizing
average CIDEr:
- top_k: [1, 3, 5, 10]
- chunk_size (max context tokens): [128, 256, 512]
- temperature: [0.1, 0.5, 1.0]
- similarity_threshold: [0.5, 0.7, 0.9]
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from generation.pure_hybrid_rag import PureHybridRAGSystem

VAL_CAPTIONS_PATH = BASE_DIR / "dataset" / "processed" / "validation_captions.json"
VAL_IMAGES_DIR = BASE_DIR / "dataset" / "images_train"
OUT_DIR = BASE_DIR / "evaluation" / "results_phase2"


def load_val_dataset():
    with open(VAL_CAPTIONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    refs_by_id = defaultdict(list)
    for ann in data["annotations"]:
        refs_by_id[int(ann["image_id"])].append(ann["caption"].strip())

    items = []
    for img in sorted(data["images"], key=lambda x: x["id"]):
        iid = int(img["id"])
        p = VAL_IMAGES_DIR / f"{iid:012d}.jpg"
        if p.exists() and refs_by_id[iid]:
            items.append({"image_id": iid, "image_path": p, "references": refs_by_id[iid]})
    return items


def kfold_cider(per_id_cider: dict[int, float], ids: list[int], k_folds: int = 10) -> tuple[float, float]:
    folds = np.array_split(ids, k_folds)
    fold_means = [float(np.mean([per_id_cider[int(i)] for i in f])) for f in folds if len(f) > 0]
    return round(float(np.mean(fold_means)), 4), round(float(np.std(fold_means)), 4)


def eval_config(system: PureHybridRAGSystem, items: list[dict], **cfg) -> dict:
    gts, res = {}, {}
    ordered_ids = []
    for it in items:
        iid = it["image_id"]
        out = system.generate(
            it["image_path"],
            mode="hybrid",
            exclude_image_id=iid,
            **cfg,
        )
        gts[iid] = [{"caption": r} for r in it["references"]]
        res[iid] = [{"caption": out["generated_caption"] or "a scene"}]
        ordered_ids.append(iid)

    tok = PTBTokenizer()
    _, per_scores = Cider().compute_score(tok.tokenize(gts), tok.tokenize(res))
    per_id = {iid: float(sc) for iid, sc in zip(ordered_ids, per_scores)}
    mean_cv, std_cv = kfold_cider(per_id, ordered_ids, k_folds=10)
    return {"cv10_cider_mean": mean_cv, "cv10_cider_std": std_cv}


def main():
    parser = argparse.ArgumentParser(description="10-Fold CV Hyperparameter Tuning")
    parser.add_argument("--flan-model", default="google/flan-t5-small")
    parser.add_argument("--max-images", type=int, default=100)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = load_val_dataset()[: args.max_images]
    if not items:
        raise RuntimeError("No validation images found. Ensure download_images.py finished.")

    system = PureHybridRAGSystem(flan_model_name=args.flan_model)
    system.initialize()

    # Coordinate-descent sweep matching PDF Table in Sec. 9
    best = {"top_k": 5, "chunk_tokens": 256, "temperature": 0.1, "similarity_threshold": 0.0}
    sweeps = [
        ("top_k", [1, 3, 5, 10]),
        ("chunk_tokens", [128, 256, 512]),
        ("temperature", [0.1, 0.5, 1.0]),
        ("similarity_threshold", [0.5, 0.7, 0.9]),
    ]

    rows = []
    for param, values in sweeps:
        best_val = best[param]
        best_score = -1.0
        for val in values:
            cfg = dict(best)
            cfg[param] = val
            res = eval_config(system, items, **cfg)
            print(f"[Tune {param}={val}] 10-fold CV CIDEr = {res['cv10_cider_mean']:.4f} +/- {res['cv10_cider_std']:.4f}")
            rows.append({"parameter": param, "value": val, **res})
            if res["cv10_cider_mean"] > best_score:
                best_score = res["cv10_cider_mean"]
                best_val = val
        best[param] = best_val

    with open(OUT_DIR / "tuning_10fold_cv.json", "w", encoding="utf-8") as f:
        json.dump({"best_config": best, "trials": rows}, f, indent=2)

    with open(OUT_DIR / "tuning_10fold_cv.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["parameter", "value", "cv10_cider_mean", "cv10_cider_std"])
        w.writeheader()
        w.writerows(rows)

    print("\nBest configuration:", best)


if __name__ == "__main__":
    main()
