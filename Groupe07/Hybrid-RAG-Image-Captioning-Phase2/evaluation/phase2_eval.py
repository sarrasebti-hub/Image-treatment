"""Unified Phase 2 Evaluation Suite (PDF Sec. 10.7, 11.1, 11.3, 11.4, 11.6).

Evaluates any predictions JSON file (image_id -> {generated_caption, references, ...}):
- Caption quality: BLEU-1, BLEU-4, METEOR, ROUGE-L, CIDEr, SPICE, BERTScore
- Hallucination: CHAIR_s, CHAIR_i, attribute hallucination, relation hallucination
- Uncertainty (when confidence present): ECE, Pearson/Spearman vs CIDEr
- Statistical comparisons across multiple prediction files
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.spice.spice import Spice
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.hallucination_eval import evaluate_hallucinations, load_gt_coco_objects
from evaluation.stats_and_uncertainty import (
    compute_ece,
    confidence_quality_correlation,
    paired_statistical_comparison,
)

ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"
RESULTS_DIR = BASE_DIR / "evaluation" / "results_phase2"


def compute_caption_metrics(
    predictions: dict,
    use_bertscore: bool = True,
    use_spice: bool = True,
    bertscore_model: str = "distilbert-base-uncased",
) -> tuple[dict, dict]:
    """Return (summary_metrics, per_image_scores)."""
    gts = {}
    res = {}
    ids = []
    for img_id_str, item in predictions.items():
        cap = item.get("generated_caption", "").strip()
        refs = item.get("references", [])
        if not cap or not refs:
            continue
        nid = int(img_id_str)
        ids.append(nid)
        gts[nid] = [{"caption": r} for r in refs]
        res[nid] = [{"caption": cap}]

    tokenizer = PTBTokenizer()
    gts_tok = tokenizer.tokenize(gts)
    res_tok = tokenizer.tokenize(res)

    summary = {"images_evaluated": len(ids)}
    per_image = {str(nid): {} for nid in ids}

    # BLEU-1..4
    bleu_scores, bleu_per = Bleu(4).compute_score(gts_tok, res_tok)
    summary["BLEU-1"] = round(float(bleu_scores[0]), 4)
    summary["BLEU-4"] = round(float(bleu_scores[3]), 4)
    for nid, b4 in zip(ids, bleu_per[3]):
        per_image[str(nid)]["BLEU-4"] = float(b4)

    # METEOR (pure-Python NLTK implementation to avoid Windows Java pipe deadlock)
    try:
        from nltk.translate.meteor_score import meteor_score
        m_vals = []
        for nid in ids:
            refs_tok = [r.lower().split() for r in predictions[str(nid)]["references"]]
            cand_tok = predictions[str(nid)]["generated_caption"].strip().lower().split()
            m_score = float(meteor_score(refs_tok, cand_tok))
            m_vals.append(m_score)
            per_image[str(nid)]["METEOR"] = m_score
        summary["METEOR"] = round(float(np.mean(m_vals)), 4) if m_vals else 0.0
    except Exception as exc:
        print(f"METEOR skipped ({exc})")
        summary["METEOR"] = None

    # ROUGE-L
    rouge_score, rouge_per = Rouge().compute_score(gts_tok, res_tok)
    summary["ROUGE-L"] = round(float(rouge_score), 4)
    for nid, r in zip(ids, rouge_per):
        per_image[str(nid)]["ROUGE-L"] = float(r)

    # CIDEr
    cider_score, cider_per = Cider().compute_score(gts_tok, res_tok)
    summary["CIDEr"] = round(float(cider_score), 4)
    for nid, c in zip(ids, cider_per):
        per_image[str(nid)]["CIDEr"] = float(c)

    # SPICE
    if use_spice:
        try:
            spice_score, spice_per = Spice().compute_score(gts_tok, res_tok)
            summary["SPICE"] = round(float(spice_score), 4)
            for nid, sp in zip(ids, spice_per):
                per_image[str(nid)]["SPICE"] = float(sp["All"]["f"])
        except Exception as exc:
            print(f"SPICE skipped ({exc})")
            summary["SPICE"] = None

    # BERTScore (F1 vs best reference)
    if use_bertscore:
        try:
            from bert_score import score as bert_score_fn
            cands = [predictions[str(nid)]["generated_caption"].strip() for nid in ids]
            refs_list = [predictions[str(nid)]["references"] for nid in ids]
            _, _, f1 = bert_score_fn(
                cands,
                refs_list,
                model_type=bertscore_model,
                lang="en",
                rescale_with_baseline=False,
                batch_size=32,
                verbose=False,
            )
            f1_vals = [float(x) for x in f1]
            summary["BERTScore_F1"] = round(float(np.mean(f1_vals)), 4)
            for nid, bs in zip(ids, f1_vals):
                per_image[str(nid)]["BERTScore_F1"] = bs
        except Exception as exc:
            print(f"BERTScore skipped ({exc})")
            summary["BERTScore_F1"] = None

    return summary, per_image


def evaluate_file(
    name: str,
    pred_path: Path,
    gt_objects: dict[int, set[str]],
    use_bertscore: bool = True,
    use_spice: bool = True,
    bertscore_model: str = "distilbert-base-uncased",
) -> dict:
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    # Filter invalid placeholder captions
    clean_preds = {
        k: v
        for k, v in preds.items()
        if v.get("generated_caption", "").strip()
        and v.get("generated_caption", "").strip().lower()
        != "use retrieved captions only as supporting context."
    }

    cap_summary, per_image = compute_caption_metrics(
        clean_preds,
        use_bertscore=use_bertscore,
        use_spice=use_spice,
        bertscore_model=bertscore_model,
    )
    halluc = evaluate_hallucinations(clean_preds, gt_objects)

    # Uncertainty if confidence scores exist
    confs = []
    cider_vals = []
    for k, v in clean_preds.items():
        if "confidence" in v and k in per_image and "CIDEr" in per_image[k]:
            confs.append(float(v["confidence"]))
            cider_vals.append(float(per_image[k]["CIDEr"]))

    uncertainty = None
    if confs:
        # Normalize CIDEr >= 1.0 as binary high-quality proxy for ECE
        correct = [1.0 if c >= 1.0 else 0.0 for c in cider_vals]
        uncertainty = {
            "ece": compute_ece(confs, correct),
            "correlation_with_CIDEr": confidence_quality_correlation(confs, cider_vals),
        }

    latencies = [
        v["latency_ms"]["total"]
        for v in clean_preds.values()
        if isinstance(v.get("latency_ms"), dict) and "total" in v["latency_ms"]
    ]

    return {
        "name": name,
        "caption_metrics": cap_summary,
        "hallucination_metrics": {k: v for k, v in halluc.items() if k != "per_image"},
        "uncertainty": uncertainty,
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
        "per_image": per_image,
        "per_image_rows": [
            {
                "image_id": int(k),
                "method": name,
                "generated_caption": clean_preds[k].get("generated_caption", "").strip(),
                "confidence": clean_preds[k].get("confidence"),
                "entropy": clean_preds[k].get("entropy"),
                "BLEU-4": round(per_image[k].get("BLEU-4", 0.0), 4),
                "METEOR": round(per_image[k].get("METEOR", 0.0), 4) if "METEOR" in per_image[k] else None,
                "ROUGE-L": round(per_image[k].get("ROUGE-L", 0.0), 4),
                "CIDEr": round(per_image[k].get("CIDEr", 0.0), 4),
                "SPICE": round(per_image[k].get("SPICE", 0.0), 4) if "SPICE" in per_image[k] else None,
                "BERTScore_F1": round(per_image[k].get("BERTScore_F1", 0.0), 4) if "BERTScore_F1" in per_image[k] else None,
                "object_hallucination": halluc["per_image"].get(k, {}).get("object_hallucination", False),
                "hallucinated_objects": "; ".join(halluc["per_image"].get(k, {}).get("hallucinated_objects", [])),
                "latency_ms": (
                    clean_preds[k]["latency_ms"]["total"]
                    if isinstance(clean_preds[k].get("latency_ms"), dict)
                    else None
                ),
            }
            for k in sorted(per_image.keys(), key=int)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Full Evaluation Suite")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Pairs of name=path_to_predictions.json",
    )
    parser.add_argument("--no-bertscore", action="store_true")
    parser.add_argument("--bertscore-model", default="distilbert-base-uncased")
    parser.add_argument("--no-spice", action="store_true")
    parser.add_argument("--val-only", action="store_true", help="Only load instances_val2017.json (fast)")
    parser.add_argument("--out-name", default="phase2_eval_report")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    inst_files = [ANNOTATIONS_DIR / "instances_val2017.json"]
    if not args.val_only:
        inst_files.insert(0, ANNOTATIONS_DIR / "instances_train2017.json")
    gt_objects = load_gt_coco_objects(inst_files)

    reports = []
    for item in args.inputs:
        name, path_str = item.split("=", 1)
        print(f"\n=== Evaluating {name} ({path_str}) ===")
        rep = evaluate_file(
            name,
            Path(path_str),
            gt_objects,
            use_bertscore=not args.no_bertscore,
            use_spice=not args.no_spice,
            bertscore_model=args.bertscore_model,
        )
        reports.append(rep)

    # Pairwise statistical tests on CIDEr across common image IDs
    stats_results = []
    if len(reports) >= 2:
        num_cmp = len(reports) * (len(reports) - 1) // 2
        for i in range(len(reports)):
            for j in range(i + 1, len(reports)):
                r_a, r_b = reports[i], reports[j]
                common = sorted(set(r_a["per_image"]) & set(r_b["per_image"]))
                if not common:
                    continue
                s_a = [r_a["per_image"][k]["CIDEr"] for k in common]
                s_b = [r_b["per_image"][k]["CIDEr"] for k in common]
                stats_results.append(
                    paired_statistical_comparison(
                        s_a, s_b, r_a["name"], r_b["name"], num_comparisons=num_cmp
                    )
                )

    out_json = RESULTS_DIR / f"{args.out_name}.json"
    summary_payload = {
        "systems": [
            {k: v for k, v in r.items() if k not in ("per_image", "per_image_rows")}
            for r in reports
        ],
        "statistical_comparisons_CIDEr": stats_results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    out_csv = RESULTS_DIR / f"{args.out_name}.csv"
    fieldnames = [
        "name", "images_evaluated", "BLEU-1", "BLEU-4", "METEOR", "ROUGE-L",
        "CIDEr", "SPICE", "BERTScore_F1", "CHAIR_s", "CHAIR_i",
        "attribute_hallucination_rate", "relation_hallucination_rate", "avg_latency_ms",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in summary_payload["systems"]:
            row = {"name": r["name"], "avg_latency_ms": r["avg_latency_ms"]}
            row.update(r["caption_metrics"])
            row.update(r["hallucination_metrics"])
            writer.writerow(row)

    print(f"\nSaved Phase 2 report:\n  JSON: {out_json}\n  CSV:  {out_csv}")

    # Export unified per-image dataset (PDF Sec. 13.3)
    per_img_rows = [row for r in reports for row in r.get("per_image_rows", [])]
    if per_img_rows:
        per_img_csv = RESULTS_DIR / f"{args.out_name}_per_image.csv"
        per_img_json = RESULTS_DIR / f"{args.out_name}_per_image.json"
        p_fields = [
            "image_id", "method", "generated_caption", "confidence", "entropy",
            "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE", "BERTScore_F1",
            "object_hallucination", "hallucinated_objects", "latency_ms",
        ]
        with open(per_img_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=p_fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(per_img_rows)
        with open(per_img_json, "w", encoding="utf-8") as f:
            json.dump(per_img_rows, f, indent=2, ensure_ascii=False)
        print(f"  Per-image CSV:  {per_img_csv}\n  Per-image JSON: {per_img_json}")


if __name__ == "__main__":
    main()
