"""Non-circular Retrieval Evaluation: Dense vs Sparse vs Hybrid (PDF Sec. 11.2).

Evaluates retrieval using TWO non-circular ground-truth relevance criteria:
1. COCO GT instances_*.json Jaccard >= 0.5 (not circular with YOLO!)
2. SBERT caption semantic similarity >= 0.55

Reports Recall@1, Recall@5, Recall@10, Precision@5, Precision@10, MRR@10, and latency (ms).
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from retrieval.dense_retrieval import DenseRetriever
from retrieval.hybrid_retrieval import HybridRetriever
from retrieval.sparse_retrieval import SparseRetriever

ANNOTATIONS_DIR = BASE_DIR / "dataset" / "annotations"
FEAT_DIR = BASE_DIR / "hybrid_features"
SBERT_DIR = BASE_DIR / "feature_extraction" / "results"
OUT_DIR = BASE_DIR / "evaluation" / "results_phase2"


def load_gt_categories(inst_path: Path, target_ids: set[int]) -> dict[int, set[str]]:
    with open(inst_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    out = defaultdict(set)
    for ann in data["annotations"]:
        iid = int(ann["image_id"])
        if iid in target_ids:
            out[iid].add(cat_map[ann["category_id"]])
    return out


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_metrics(results: list[dict], rel_ids: set[int], k: int):
    ret = [int(r["image_id"]) for r in results[:k]]
    hits = sum(1 for x in ret if x in rel_ids)
    p = hits / k
    r = hits / len(rel_ids)
    mrr = 0.0
    for rank, x in enumerate(ret, start=1):
        if x in rel_ids:
            mrr = 1.0 / rank
            break
    return p, r, mrr


def evaluate_retriever(name: str, search_fn, rel_sets: list[set[int] | None]):
    sums = {"R@1": 0.0, "R@5": 0.0, "R@10": 0.0, "P@5": 0.0, "P@10": 0.0, "MRR@10": 0.0}
    latencies = []
    n = 0
    for idx, rel in enumerate(rel_sets):
        if not rel:
            continue
        t0 = time.perf_counter()
        res = search_fn(idx)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if not res:
            continue
        _, r1, _ = compute_metrics(res, rel, 1)
        p5, r5, _ = compute_metrics(res, rel, 5)
        p10, r10, mrr10 = compute_metrics(res, rel, 10)
        sums["R@1"] += r1
        sums["R@5"] += r5
        sums["R@10"] += r10
        sums["P@5"] += p5
        sums["P@10"] += p10
        sums["MRR@10"] += mrr10
        n += 1

    metrics = {k: round(v / n, 4) if n else 0.0 for k, v in sums.items()}
    metrics["avg_latency_ms"] = round(float(np.mean(latencies)), 2) if latencies else 0.0
    metrics["queries_evaluated"] = n
    return metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_feat = torch.load(FEAT_DIR / "train_hybrid_features.pt", map_location="cpu", weights_only=False)
    val_feat = torch.load(FEAT_DIR / "validation_hybrid_features.pt", map_location="cpu", weights_only=False)

    train_ids = [int(x) for x in train_feat["image_ids"].tolist()]
    val_ids = [int(x) for x in val_feat["image_ids"].tolist()]
    val_embs = val_feat["clip_embeddings"]
    val_texts = val_feat["object_texts"]

    print("Loading COCO GT instances for non-circular relevance...")
    gt_train = load_gt_categories(ANNOTATIONS_DIR / "instances_train2017.json", set(train_ids))
    gt_val = load_gt_categories(ANNOTATIONS_DIR / "instances_train2017.json", set(val_ids))

    coco_rel_sets = []
    for vid in val_ids:
        vq = gt_val.get(vid, set())
        if not vq:
            coco_rel_sets.append(None)
            continue
        rel = {tid for tid in train_ids if jaccard(vq, gt_train.get(tid, set())) >= 0.5}
        coco_rel_sets.append(rel if rel else None)

    # Optional SBERT semantic relevance if embeddings exist
    sbert_rel_sets = None
    sbert_tr_path = SBERT_DIR / "train_sbert_embeddings.pt"
    sbert_va_path = SBERT_DIR / "validation_sbert_embeddings.pt"
    if sbert_tr_path.exists() and sbert_va_path.exists():
        tr_sb = torch.load(sbert_tr_path, map_location="cpu", weights_only=False)
        va_sb = torch.load(sbert_va_path, map_location="cpu", weights_only=False)
        sim_mat = va_sb["embeddings"].numpy() @ tr_sb["embeddings"].numpy().T
        sb_train_ids = tr_sb["image_ids"].tolist()
        sbert_rel_sets = []
        for row in sim_mat:
            rel = {int(sb_train_ids[j]) for j in np.where(row >= 0.55)[0]}
            sbert_rel_sets.append(rel if rel else None)

    dense = DenseRetriever()
    dense.load_index()
    sparse = SparseRetriever()
    sparse.build_index()
    hybrid = HybridRetriever(rrf_k=60)
    hybrid.build_indexes()

    def dense_fn(i):
        return dense.search(val_embs[i].numpy(), top_k=10)

    def sparse_fn(i):
        txt = val_texts[i].strip()
        return sparse.search(txt, top_k=10) if txt else []

    def hybrid_fn(i):
        txt = val_texts[i].strip()
        if not txt:
            return dense.search(val_embs[i].numpy(), top_k=10)
        return hybrid.search(val_embs[i].numpy(), txt, top_k=10, candidate_k=100)

    methods = [("Dense", dense_fn), ("Sparse", sparse_fn), ("Hybrid", hybrid_fn)]
    report = {"coco_gt_jaccard_0.5": {}, "sbert_cosine_0.55": {}}

    for m_name, fn in methods:
        report["coco_gt_jaccard_0.5"][m_name] = evaluate_retriever(m_name, fn, coco_rel_sets)
        if sbert_rel_sets is not None:
            report["sbert_cosine_0.55"][m_name] = evaluate_retriever(m_name, fn, sbert_rel_sets)

    json_path = OUT_DIR / "retrieval_eval_noncircular.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    df = pd.DataFrame.from_dict(report["coco_gt_jaccard_0.5"], orient="index")
    df.to_csv(OUT_DIR / "retrieval_eval_coco_gt.csv")
    print("\n--- Non-Circular Retrieval (COCO GT Jaccard >= 0.5) ---")
    print(df.to_string())
    if report["sbert_cosine_0.55"]:
        df_sb = pd.DataFrame.from_dict(report["sbert_cosine_0.55"], orient="index")
        df_sb.to_csv(OUT_DIR / "retrieval_eval_sbert.csv")
        print("\n--- Semantic Retrieval (SBERT Cosine >= 0.55) ---")
        print(df_sb.to_string())


if __name__ == "__main__":
    main()
