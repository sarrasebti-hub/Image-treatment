"""Qualitative Success & Failure Trace Generator (PDF Sec. 12).

Extracts top-5 best CIDEr successes and top-5 worst/hallucinated failures
with full trace: image_id, detected_objects, retrieved_image_ids, generated_caption,
reference_captions, confidence, and hallucinated objects.
"""

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.hallucination_eval import evaluate_hallucinations, load_gt_coco_objects
from evaluation.phase2_eval import compute_caption_metrics

ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"
OUT_DIR = BASE_DIR / "evaluation" / "results_phase2"


def main():
    parser = argparse.ArgumentParser(description="Generate qualitative success/failure traces")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSON")
    parser.add_argument("--n", type=int, default=5, help="Examples per category")
    parser.add_argument("--out-name", default="qualitative_traces.json")
    parser.add_argument("--val-only", action="store_true")
    args = parser.parse_args()

    with open(args.predictions, "r", encoding="utf-8") as f:
        preds = json.load(f)

    inst_files = [ANNOTATIONS_DIR / "instances_val2017.json"]
    if not args.val_only:
        inst_files.insert(0, ANNOTATIONS_DIR / "instances_train2017.json")
    gt_objects = load_gt_coco_objects(inst_files)
    _, per_img = compute_caption_metrics(preds, use_bertscore=False, use_spice=False)
    halluc = evaluate_hallucinations(preds, gt_objects)["per_image"]

    records = []
    for k, item in preds.items():
        if k not in per_img:
            continue
        records.append({
            "image_id": item.get("image_id", int(k)),
            "image_name": item.get("image_name", f"{int(k):012d}.jpg"),
            "detected_objects": item.get("detected_objects", []),
            "retrieved_image_ids": item.get("retrieved_image_ids", []),
            "generated_caption": item.get("generated_caption", ""),
            "references": item.get("references", []),
            "confidence": item.get("confidence"),
            "CIDEr": round(per_img[k].get("CIDEr", 0.0), 4),
            "ROUGE-L": round(per_img[k].get("ROUGE-L", 0.0), 4),
            "hallucinated_objects": halluc.get(k, {}).get("hallucinated_objects", []),
        })

    by_cider_desc = sorted(records, key=lambda x: x["CIDEr"], reverse=True)
    by_cider_asc = sorted(records, key=lambda x: x["CIDEr"])
    halluc_cases = [r for r in by_cider_asc if r["hallucinated_objects"]][: args.n]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "success_examples": by_cider_desc[: args.n],
                "failure_examples": by_cider_asc[: args.n],
                "hallucination_examples": halluc_cases,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved qualitative traces to {out_path}")


if __name__ == "__main__":
    main()
