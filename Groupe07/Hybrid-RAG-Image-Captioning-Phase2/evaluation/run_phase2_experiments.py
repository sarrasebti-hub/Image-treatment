"""Run Phase 2 Pure Hybrid RAG & Ablation Experiments (PDF Sec. 10 & Teacher Rules).

Generates checkpointed prediction JSONs compatible with evaluation/phase2_eval.py:
- Supports 'test1000' (full 1,000 val2017), 'test99' (exact legacy 99/100 subset for comparison),
  and 'val100' (100 validation images, with self-exclusion).
- Supports modes: hybrid, dense, sparse, objects_only (No-RAG control).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from generation.pure_hybrid_rag import PureHybridRAGSystem

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
LEGACY_99_PATH = BASE_DIR / "evaluation" / "results" / "hybrid_rag_v2_predictions.json"
OUT_DIR = BASE_DIR / "evaluation" / "results_phase2" / "predictions"


def load_split_items(split_name: str):
    if split_name == "val100":
        cap_file = PROCESSED_DIR / "validation_captions.json"
        img_dir = BASE_DIR / "dataset" / "images_train"
        exclude_self = True
        filter_ids = None
    elif split_name == "test1000":
        cap_file = PROCESSED_DIR / "test_captions.json"
        img_dir = BASE_DIR / "dataset" / "images_val"
        exclude_self = False
        filter_ids = None
    elif split_name == "test99":
        cap_file = PROCESSED_DIR / "test_captions.json"
        img_dir = BASE_DIR / "dataset" / "images_val"
        exclude_self = False
        with open(LEGACY_99_PATH, "r", encoding="utf-8") as f:
            filter_ids = {int(k) for k in json.load(f).keys()}
    else:
        raise ValueError(f"Unknown split: {split_name}")

    with open(cap_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    refs_by_id = defaultdict(list)
    for ann in data["annotations"]:
        refs_by_id[int(ann["image_id"])].append(ann["caption"].strip())

    items = []
    for img in sorted(data["images"], key=lambda x: x["id"]):
        iid = int(img["id"])
        if filter_ids is not None and iid not in filter_ids:
            continue
        p = img_dir / f"{iid:012d}.jpg"
        if p.exists() and refs_by_id[iid]:
            items.append({
                "image_id": iid,
                "image_name": f"{iid:012d}.jpg",
                "image_path": p,
                "references": refs_by_id[iid],
                "exclude_self": exclude_self,
            })
    return items


def main():
    parser = argparse.ArgumentParser(description="Run Pure Hybrid RAG experiments")
    parser.add_argument("--split", choices=["test99", "test1000", "val100"], default="test99")
    parser.add_argument("--mode", choices=["hybrid", "dense", "sparse", "objects_only", "oracle"], default="hybrid")
    parser.add_argument("--flan-model", default="google/flan-t5-small")
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--sim-threshold", type=float, default=0.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_short = args.flan_model.split("/")[-1]
    tag = args.tag or f"{args.split}_{args.mode}_{model_short}_k{args.top_k}"
    out_path = OUT_DIR / f"{tag}.json"

    preds = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            preds = json.load(f)
        print(f"Resuming {tag}: {len(preds)} already done.")

    items = load_split_items(args.split)
    print(f"Loaded {len(items)} images for split={args.split}, mode={args.mode}")

    system = PureHybridRAGSystem(
        flan_model_name=args.flan_model,
        clip_model_name=args.clip_model,
        clip_pretrained=args.clip_pretrained,
    )
    system.initialize()

    for idx, it in enumerate(tqdm(items, desc=tag), start=1):
        key = str(it["image_id"])
        if key in preds:
            continue
        res = system.generate(
            it["image_path"],
            mode=args.mode,
            top_k=args.top_k,
            chunk_tokens=args.chunk_tokens,
            temperature=args.temperature,
            similarity_threshold=args.sim_threshold,
            exclude_image_id=it["image_id"] if it["exclude_self"] else None,
            oracle_captions=it["references"] if args.mode == "oracle" else None,
        )
        preds[key] = {
            "image_id": it["image_id"],
            "image_name": it["image_name"],
            "generated_caption": res["generated_caption"],
            "references": it["references"],
            "mode": args.mode,
            "flan_model": args.flan_model,
            "top_k": args.top_k,
            "detected_objects": res["detected_objects"],
            "retrieved_image_ids": res["retrieved_image_ids"],
            "confidence": res["confidence"],
            "entropy": res["entropy"],
            "latency_ms": res["latency_ms"],
        }
        if idx % 20 == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(preds, f, indent=2, ensure_ascii=False)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(preds)} predictions to {out_path}")


if __name__ == "__main__":
    main()
