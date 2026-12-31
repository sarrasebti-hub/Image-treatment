"""Extract Sentence-BERT text embeddings for KB captions and document KB metadata (PDF Sec. 7 & 8)."""

import json
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
CAPTIONS_DIR = BASE_DIR / "dataset" / "processed"
OUT_DIR = BASE_DIR / "feature_extraction" / "results"
INDEX_DIR = BASE_DIR / "retrieval" / "indexes"
KB_DOC_PATH = BASE_DIR / "dataset" / "kb_documentation.json"

MODEL_NAME = "all-MiniLM-L6-v2"


def encode_split(model: SentenceTransformer, split_name: str, captions_file: Path):
    with open(captions_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    caps_by_id = defaultdict(list)
    for ann in data["annotations"]:
        caps_by_id[int(ann["image_id"])].append(ann["caption"].strip())

    image_ids = sorted(caps_by_id.keys())
    # Concatenate up to 5 captions per image for a rich scene-level text representation
    texts = [" ".join(caps_by_id[iid]) for iid in image_ids]

    t0 = time.perf_counter()
    emb = model.encode(
        texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    elapsed = time.perf_counter() - t0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{split_name}_sbert_embeddings.pt"
    torch.save(
        {
            "image_ids": torch.tensor(image_ids, dtype=torch.int64),
            "embeddings": torch.from_numpy(emb),
            "embedding_dimension": emb.shape[1],
            "model": MODEL_NAME,
            "normalized": True,
            "split": split_name,
        },
        out_path,
    )
    print(f"{split_name}: {emb.shape} saved to {out_path} ({elapsed:.2f}s)")
    return image_ids, emb, elapsed


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Sentence-BERT ({MODEL_NAME}) on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)

    train_ids, train_emb, train_enc_s = encode_split(
        model, "train", CAPTIONS_DIR / "train_captions.json"
    )
    encode_split(model, "validation", CAPTIONS_DIR / "validation_captions.json")
    encode_split(model, "test", CAPTIONS_DIR / "test_captions.json")

    # Build FAISS index for text embeddings & document KB metadata
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    t_idx = time.perf_counter()
    text_index = faiss.IndexFlatIP(train_emb.shape[1])
    text_index.add(train_emb)
    idx_time = time.perf_counter() - t_idx

    text_idx_path = INDEX_DIR / "sbert_train.index"
    faiss.write_index(text_index, str(text_idx_path))

    clip_idx_path = INDEX_DIR / "clip_train.index"
    kb_doc = {
        "knowledge_base_images": len(train_ids),
        "text_encoder": {
            "model": MODEL_NAME,
            "embedding_dim": int(train_emb.shape[1]),
            "index_type": "FAISS IndexFlatIP",
            "similarity_metric": "Cosine (Inner Product on L2-normalized vectors)",
            "index_size_mb": round(text_idx_path.stat().st_size / (1024 * 1024), 2),
            "encoding_time_sec": round(train_enc_s, 2),
            "indexing_time_sec": round(idx_time, 4),
        },
        "image_encoder": {
            "model": "open_clip ViT-B-32 (openai)",
            "embedding_dim": 512,
            "index_type": "FAISS IndexFlatIP",
            "similarity_metric": "Cosine (Inner Product on L2-normalized vectors)",
            "index_size_mb": (
                round(clip_idx_path.stat().st_size / (1024 * 1024), 2)
                if clip_idx_path.exists()
                else None
            ),
        },
    }
    with open(KB_DOC_PATH, "w", encoding="utf-8") as f:
        json.dump(kb_doc, f, indent=2)
    print(f"Saved KB documentation: {KB_DOC_PATH}")


if __name__ == "__main__":
    main()
