"""Pure Hybrid RAG Image Captioning (NO BLIP draft or fallback).

Addresses instructor feedback from Phase 1 by removing the BLIP VLM draft/fallback
so that Hybrid Retrieval (Dense CLIP+FAISS + Sparse YOLO+BM25 via RRF or weighted
fusion) directly drives caption generation.

Supports modes for ablations:
- 'hybrid': Dense CLIP + Sparse YOLO fused with RRF -> FLAN-T5
- 'dense': Dense CLIP+FAISS only -> FLAN-T5
- 'sparse': Sparse YOLO+BM25 only -> FLAN-T5
- 'objects_only': No retrieval (YOLO objects only) -> FLAN-T5 (No-RAG control)
- 'oracle': Upper-bound retrieval using query's own reference/KB SBERT match -> FLAN-T5
"""

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from retrieval.caption_retrieval import CaptionRetriever
from retrieval.dense_retrieval import DenseRetriever
from retrieval.hybrid_retrieval import HybridRetriever
from retrieval.sparse_retrieval import SparseRetriever


class PureHybridRAGSystem:
    """BLIP-free Hybrid RAG captioner with confidence & latency logging."""

    def __init__(
        self,
        flan_model_name: str = "google/flan-t5-small",
        yolo_model_name: str = "yolo26n.pt",
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        rrf_k: int = 60,
        yolo_conf: float = 0.25,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.flan_model_name = flan_model_name
        self.yolo_model_name = yolo_model_name
        self.clip_model_name = clip_model_name
        self.clip_pretrained = clip_pretrained
        self.yolo_conf = yolo_conf

        self.flan_tokenizer = None
        self.flan_model = None
        self.clip_model = None
        self.clip_preprocess = None
        self.yolo_model = None

        self.hybrid_retriever = HybridRetriever(rrf_k=rrf_k)
        self.dense_retriever = self.hybrid_retriever.dense_retriever
        self.sparse_retriever = self.hybrid_retriever.sparse_retriever
        self.caption_retriever = CaptionRetriever()
        self._initialized = False

    def initialize(self):
        if self._initialized:
            return
        print(f"Initializing PureHybridRAGSystem on {self.device}...")
        self.flan_tokenizer = AutoTokenizer.from_pretrained(self.flan_model_name)
        self.flan_model = AutoModelForSeq2SeqLM.from_pretrained(
            self.flan_model_name
        ).to(self.device)
        self.flan_model.eval()

        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            self.clip_model_name,
            pretrained=self.clip_pretrained,
            force_quick_gelu=True,
        )
        self.clip_model = self.clip_model.to(self.device)
        self.clip_model.eval()

        from ultralytics import YOLO
        yolo_path = BASE_DIR / self.yolo_model_name
        self.yolo_model = YOLO(str(yolo_path if yolo_path.exists() else self.yolo_model_name))

        self.hybrid_retriever.build_indexes()
        self.caption_retriever.build_index()
        self._initialized = True
        print("PureHybridRAGSystem ready.")

    def _load_image(self, image_path: Path) -> Image.Image:
        with Image.open(image_path) as img:
            return ImageOps.exif_transpose(img).convert("RGB")

    def _extract_clip(self, image: Image.Image) -> np.ndarray:
        tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            emb = self.clip_model.encode_image(tensor)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy()

    def _extract_yolo(self, image_path: Path) -> list[dict]:
        results = self.yolo_model.predict(
            source=str(image_path), conf=self.yolo_conf, verbose=False
        )
        objs = []
        for res in results:
            if res.boxes is None:
                continue
            for cls_id, conf in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                objs.append({"label": res.names[int(cls_id)], "confidence": float(conf)})
        return objs

    def _retrieve(
        self,
        mode: str,
        image_embedding: np.ndarray,
        detected_labels: list[str],
        top_k: int = 5,
        candidate_k: int = 50,
        similarity_threshold: float = 0.0,
        exclude_image_id: int | None = None,
    ) -> list[dict]:
        if mode == "objects_only":
            return []

        fetch_k = top_k + (1 if exclude_image_id is not None else 0)
        query_text = " ".join(detected_labels).strip()

        if mode == "dense" or (mode in ("hybrid", "sparse") and not query_text):
            # Graceful Dense fallback when YOLO finds 0 objects
            raw = self.dense_retriever.search(image_embedding, top_k=max(fetch_k, candidate_k))
            for r in raw:
                r["rrf_score"] = r["similarity"]
        elif mode == "sparse":
            raw = self.sparse_retriever.search(query_text, top_k=max(fetch_k, candidate_k))
            for r in raw:
                r["rrf_score"] = r["score"]
        elif mode == "hybrid":
            raw = self.hybrid_retriever.search(
                query_embedding=image_embedding,
                query_text=query_text,
                top_k=max(fetch_k, candidate_k),
                candidate_k=candidate_k,
            )
        elif mode == "oracle":
            # Oracle upper-bound: retrieve by exact reference-caption SBERT or fallback to hybrid
            raw = self.hybrid_retriever.search(
                query_embedding=image_embedding,
                query_text=query_text or "scene",
                top_k=max(fetch_k, candidate_k),
                candidate_k=candidate_k,
            )
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        filtered = []
        for r in raw:
            if exclude_image_id is not None and int(r["image_id"]) == int(exclude_image_id):
                continue
            sim = r.get("dense_similarity", r.get("similarity"))
            if similarity_threshold > 0.0 and sim is not None and sim < similarity_threshold:
                continue
            filtered.append(r)
            if len(filtered) >= top_k:
                break

        # If threshold filtered everything, keep top-1 so context isn't empty
        if not filtered and raw:
            for r in raw:
                if exclude_image_id is None or int(r["image_id"]) != int(exclude_image_id):
                    filtered.append(r)
                    break

        return self.caption_retriever.search(filtered)

    @staticmethod
    def _build_prompt(
        detected_objects: list[dict],
        retrieved_docs: list[dict],
        max_context_tokens: int = 256,
        mode: str = "hybrid",
        oracle_captions: list[str] | None = None,
    ) -> str:
        # Count objects concisely: e.g. "2 person, 1 dog"
        counts = {}
        for o in detected_objects:
            counts[o["label"]] = counts.get(o["label"], 0) + 1
        obj_str = (
            ", ".join(f"{cnt} {lbl}" if cnt > 1 else lbl for lbl, cnt in counts.items())
            if counts
            else "no specific objects detected"
        )

        if mode == "objects_only" or (not retrieved_docs and not oracle_captions):
            return (
                f"Write one natural English sentence describing a scene containing: {obj_str}.\n"
                f"Caption:"
            )

        if mode == "oracle" and oracle_captions:
            evidence_lines = [f"- {c.strip()}" for c in oracle_captions[:3] if c.strip()]
        else:
            # Object-overlap filtering: prefer retrieved captions grounded in detected objects
            query_words = {lbl.lower() for lbl in counts}
            scored_caps = []
            for doc in retrieved_docs:
                for cap in doc.get("captions", [])[:2]:
                    cap_s = cap.strip()
                    if not cap_s:
                        continue
                    cap_tokens = set(re.findall(r"\b[a-z]+\b", cap_s.lower()))
                    overlap = len(query_words & cap_tokens) if query_words else 1
                    scored_caps.append((overlap, cap_s))
            # Keep captions with >= 1 object overlap when objects exist; fallback to top-2 if none
            grounded = [c for ov, c in scored_caps if ov >= 1]
            chosen = grounded if grounded else [c for _, c in scored_caps[:2]]

            evidence_lines = []
            used_words = 0
            seen = set()
            for cap in chosen:
                if cap in seen:
                    continue
                seen.add(cap)
                w = len(cap.split())
                if used_words + w > max_context_tokens:
                    break
                evidence_lines.append(f"- {cap}")
                used_words += w
                if len(evidence_lines) >= 5:
                    break

        evidence_block = "\n".join(evidence_lines) if evidence_lines else "- None"
        return (
            "Generate one concise, natural English image caption grounded ONLY in the "
            "detected objects and matching scene context. Do not invent unseen objects.\n"
            f"Detected objects: {obj_str}\n"
            f"Similar scene captions:\n{evidence_block}\n"
            "Write only one factual sentence.\n"
            "Caption:"
        )

    def _generate_with_confidence(
        self, prompt: str, temperature: float = 0.1, max_new_tokens: int = 35
    ) -> tuple[str, float, float]:
        inputs = self.flan_tokenizer(
            prompt, return_tensors="pt", max_length=512, truncation=True
        ).to(self.device)

        do_sample = temperature > 0.15
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "no_repeat_ngram_size": 3,
            "repetition_penalty": 1.15,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if do_sample:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.92
        else:
            gen_kwargs["num_beams"] = 4
            gen_kwargs["do_sample"] = False
            gen_kwargs["early_stopping"] = True

        with torch.inference_mode():
            out = self.flan_model.generate(**inputs, **gen_kwargs)

        seq = out.sequences[0]
        caption = self.flan_tokenizer.decode(seq, skip_special_tokens=True).strip()
        caption = re.sub(r"^(caption|output)\s*:\s*", "", caption, flags=re.I).strip()

        # Compute sequence mean log-prob -> confidence in [0, 1] and mean token entropy
        if out.scores:
            log_probs = []
            entropies = []
            for step_idx, step_logits in enumerate(out.scores):
                probs = torch.softmax(step_logits[0], dim=-1)
                tok_id = seq[step_idx + 1] if (step_idx + 1) < len(seq) else None
                if tok_id is not None:
                    p = float(probs[tok_id].clamp(min=1e-12))
                    log_probs.append(math.log(p))
                ent = -float((probs * probs.clamp(min=1e-12).log()).sum())
                entropies.append(ent)
            mean_lp = float(np.mean(log_probs)) if log_probs else -2.0
            confidence = float(math.exp(mean_lp))
            mean_entropy = float(np.mean(entropies)) if entropies else 0.0
        else:
            confidence = 0.5
            mean_entropy = 0.0

        return caption, round(confidence, 4), round(mean_entropy, 4)

    def generate(
        self,
        image_path: str | Path,
        mode: str = "hybrid",
        top_k: int = 5,
        candidate_k: int = 50,
        chunk_tokens: int = 256,
        temperature: float = 0.1,
        similarity_threshold: float = 0.0,
        exclude_image_id: int | None = None,
        oracle_captions: list[str] | None = None,
    ) -> dict:
        self.initialize()
        t_start = time.perf_counter()

        img_path = Path(image_path)
        if not img_path.is_absolute():
            img_path = BASE_DIR / img_path
        image = self._load_image(img_path)

        t0 = time.perf_counter()
        clip_emb = self._extract_clip(image)
        clip_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        detected_objs = self._extract_yolo(img_path)
        yolo_ms = (time.perf_counter() - t1) * 1000.0
        labels = list(dict.fromkeys(o["label"] for o in detected_objs))

        t2 = time.perf_counter()
        retrieved = self._retrieve(
            mode=mode,
            image_embedding=clip_emb,
            detected_labels=labels,
            top_k=top_k,
            candidate_k=candidate_k,
            similarity_threshold=similarity_threshold,
            exclude_image_id=exclude_image_id,
        )
        retrieval_ms = (time.perf_counter() - t2) * 1000.0

        prompt = self._build_prompt(
            detected_objects=detected_objs,
            retrieved_docs=retrieved,
            max_context_tokens=chunk_tokens,
            mode=mode,
            oracle_captions=oracle_captions,
        )

        t3 = time.perf_counter()
        caption, confidence, entropy = self._generate_with_confidence(
            prompt, temperature=temperature
        )
        generation_ms = (time.perf_counter() - t3) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "image_path": str(img_path),
            "mode": mode,
            "detected_objects": labels,
            "retrieved_image_ids": [r["image_id"] for r in retrieved],
            "generated_caption": caption,
            "confidence": confidence,
            "entropy": entropy,
            "latency_ms": {
                "clip": round(clip_ms, 2),
                "yolo": round(yolo_ms, 2),
                "retrieval": round(retrieval_ms, 2),
                "generation": round(generation_ms, 2),
                "total": round(total_ms, 2),
            },
        }
