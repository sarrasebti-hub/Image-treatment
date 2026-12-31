# A Comparative Study of Hybrid RAG Techniques for Generating Image Captions (Phase 2 Technical Report)

**Group:** Hybrid RAG (G7–G9)  
**Dataset:** MS-COCO 2017 Subset (`10,000` Train KB + `100` Validation + `1,000` Test)  
**Repository:** `Hybrid-RAG-Image-Captioning`

---

## 1. Introduction
Automatic image captioning sits at the intersection of Computer Vision (CV) and Natural Language Processing (NLP). While modern Vision-Language Models (VLMs) generate fluent descriptions, they frequently suffer from object omission, object/attribute/relational hallucination, and vague scene grounding. Retrieval-Augmented Generation (RAG) grounds caption generation in external visual and textual evidence retrieved from a curated knowledge base. This report presents our **Hybrid RAG** pipeline—combining dense visual similarity (CLIP + FAISS) with sparse lexical object matching (YOLO + BM25) via Reciprocal Rank Fusion (RRF)—and evaluates its impact on caption quality, hallucination reduction, uncertainty calibration, and statistical significance.

## 2. Problem Statement
Given an unseen input image $I$, generate a concise, factually grounded English caption $\hat{y}$ that accurately describes present objects, attributes, and relationships without hallucinating absent content. Specifically, we investigate:
1. How **Hybrid RAG** (Dense + Sparse RRF) compares against Dense-only, Sparse-only, and No-RAG control baselines.
2. Whether grounding generation in retrieved captions reduces **object (`CHAIR`), attribute, and relational hallucinations**.
3. How **BLIP-assisted** vs. **Pure Hybrid RAG (No BLIP)** architectures differ in true retrieval contribution, latency, and statistical significance.

## 3. State of the Art (RAG + Image Captioning)
*(Summarize Lewis et al. 2020 RAG, Karpukhin et al. 2020 DPR, Robertson et al. 1994 BM25, Abootorabi et al. 2025 Multimodal RAG survey, and Perez et al. 2025 Hybrid Retrieval from the project bibliography.)*

## 4. Assigned RAG Technique: Hybrid RAG (G7–G9)
Our assigned technique fuses two complementary retrieval signals using **Reciprocal Rank Fusion (RRF)**:
$$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{sparse}}(d)}, \quad k = 60$$
- **Dense Retriever:** `open_clip` `ViT-B-32` (`openai`, 512-d L2-normalized) indexed with `FAISS IndexFlatIP` (exact cosine similarity). Captures global scene semantics, lighting, and visual context.
- **Sparse Retriever:** `BM25Okapi` over `yolo26n.pt` (`conf = 0.25`) object detections. Captures explicit discrete object presence.
- **Graceful Empty-Object Fallback:** When YOLO detects 0 objects (`1.5%` of train, `4.0%` of val), the pipeline automatically falls back to Dense CLIP retrieval rather than failing.

## 5. System Architecture
1. **Image Preprocessing:** EXIF orientation correction (`ImageOps.exif_transpose`), RGB conversion, CLIP preprocessing.
2. **Visual & Object Analysis:** Parallel `YOLO (yolo26n.pt, conf=0.25)` + `CLIP (ViT-B-32)` (+ optional `BLIP-base` VLM control/hybrid arm).
3. **Hybrid Retrieval:** Top-$k$ candidate fusion (`candidate_k = 50/100`, `rrf_k = 60`) → caption lookup from the 50,024-caption KB.
4. **Caption Generation:** `FLAN-T5-small` / `FLAN-T5-base` with token log-probability confidence & entropy extraction.

## 6. Dataset and Knowledge Base
- **Splits (`random.seed(42)`, verified zero pairwise overlap):**
  - **Train (KB):** `10,000` `train2017` images (`50,024` captions, avg `10.49` words).
  - **Validation:** `100` disjoint `train2017` images (`500` captions, avg `10.68` words).
  - **Test:** `1,000` `val2017` images (`5,000` captions, avg `10.44` words), plus the legacy `99`-image comparison subset.
- **YOLO Object Extraction (`conf=0.25`):** `51,086` objects across `79` classes in Train (`5.11` avg/img, `0.5998` mean conf); `510` objects across `65` classes in Validation (`5.10` avg/img, `0.6022` mean conf).
- **Knowledge Base & Before/After EDA:** *(Insert `dataset/kb_documentation.json` & `dataset/eda_before_after.json` tables + plots from `dataset/visualizations/phase2_eda/`.)*

## 7. Experimental Protocol
- **Hyperparameter Tuning:** 10-fold cross-validation on the `100` validation images maximizing **CIDEr** (`top_k` $\in \{1,3,5,10\}$, `chunk_tokens` $\in \{128,256,512\}$, `temperature` $\in \{0.1,0.5,1.0\}$, `similarity_threshold` $\in \{0.5,0.7,0.9\}$). *(Insert `evaluation/results_phase2/tuning_10fold_cv.csv`.)*
- **Anti-Leakage:** Validation self-exclusion enforced (`exclude_image_id`); test `val2017` captions never indexed in KB.

## 8. Quantitative Results

### 8.1 Phase 1 Retrospective Comparison (`n = 99` Test Images)
| System | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CHAIR_s | CHAIR_i | Attr Halluc. | Rel Halluc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BLIP Baseline (No RAG)** | 0.7177 | **0.4063** | 0.4961 | 0.5854 | **1.4200** | **0.0202** | **0.0163** | 0.1313 | **0.1414** |
| **Hybrid RAG v1** | 0.5164 | 0.1859 | 0.3935 | 0.4238 | 0.7684 | 0.1313 | 0.1000 | 0.2626 | 0.2727 |
| **Hybrid RAG v2** *(14.1% BLIP fallback)* | **0.7646** | 0.3822 | **0.5258** | **0.5983** | 1.4186 | 0.0606 | 0.0486 | **0.1212** | 0.2424 |

### 8.2 Non-Circular Retrieval Evaluation (`validation`, `n = 99` / `96`)
| Criterion | Method | R@1 | R@5 | R@10 | P@5 | P@10 | MRR@10 | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **COCO GT Jaccard ≥ 0.5** | Dense (CLIP) | 0.0041 | 0.0219 | 0.0395 | 0.4747 | 0.4495 | 0.6067 | **6.70** |
| **COCO GT Jaccard ≥ 0.5** | Sparse (BM25) | 0.0062 | 0.0336 | **0.0647** | **0.6271** | 0.6052 | **0.7218** | 26.97 |
| **COCO GT Jaccard ≥ 0.5** | **Hybrid (RRF)** | **0.0065** | **0.0341** | 0.0625 | 0.6263 | **0.6172** | 0.7195 | 38.85 |
| **SBERT Cosine ≥ 0.55** | Dense (CLIP) | 0.0085 | 0.0397 | 0.0737 | 0.5798 | 0.5525 | 0.7006 | **6.06** |
| **SBERT Cosine ≥ 0.55** | Sparse (BM25) | 0.0087 | 0.0345 | 0.0561 | 0.4316 | 0.4021 | 0.5601 | 25.41 |
| **SBERT Cosine ≥ 0.55** | **Hybrid (RRF)** | **0.0106** | **0.0473** | **0.0820** | **0.6121** | **0.5798** | **0.7106** | 67.41 |

### 8.3 Phase 2 Full 6-System Ablation (`test99`, `n = 99`)
| System | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CHAIR_s | CHAIR_i | Attr Halluc. | Rel Halluc. | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BLIP Baseline (No RAG)** | 0.7177 | **0.4063** | 0.4961 | 0.5854 | **1.4200** | **0.0202** | **0.0163** | 0.1313 | **0.1414** | — |
| **Hybrid RAG v2** *(BLIP+RAG)* | **0.7646** | 0.3822 | **0.5258** | **0.5983** | 1.4186 | 0.0606 | 0.0486 | 0.1212 | 0.2424 | — |
| **No-RAG ObjectsOnly** *(FLAN-small)* | 0.4889 | 0.0917 | 0.2520 | 0.3771 | 0.5302 | 0.2424 | 0.1295 | **0.0303** | 0.3434 | 2671.66 |
| **Pure Dense** *(FLAN-small)* | 0.5066 | 0.1253 | 0.3347 | 0.3841 | 0.5405 | 0.2626 | 0.2073 | 0.3030 | 0.4646 | **2315.28** |
| **Pure Sparse** *(FLAN-small)* | 0.4511 | 0.0840 | 0.2836 | 0.3476 | 0.3423 | 0.3737 | 0.2500 | 0.3333 | 0.4343 | 2739.73 |
| **Pure Hybrid** *(FLAN-small)* | 0.4886 | 0.0988 | 0.3428 | 0.3872 | 0.4824 | 0.2828 | 0.1977 | 0.3434 | 0.4545 | 2372.33 |

*(Run `colab/Phase2_Colab_GPU.ipynb` on T4 GPU to append `flan-t5-base`, `BERTScore`, `SPICE`, `10-fold CV tuning`, and `test1000` rows.)*

## 9. Statistical Tests
On `n = 99` test images (Shapiro–Wilk rejected normality with $p \le 0.0127$, selecting **Wilcoxon signed-rank**, Bonferroni $\alpha = 0.003333$ across 15 pairwise comparisons):
- **Hybrid RAG v2 vs. Hybrid RAG v1:** $\Delta\text{CIDEr} = +0.6502$, $p < 10^{-6}$, **significant**, **Rosenthal's $r = 0.6705$** (large effect), 95% CI $[0.4563, 0.8442]$, power $= 1.000$.
- **Hybrid RAG v2 vs. BLIP Baseline:** $\Delta\text{CIDEr} = -0.0014$, $p = 0.3525$, **not significant**, $r = 0.0934$, 95% CI $[-0.0965, 0.0937]$.
- **Pure Hybrid (`FLAN-small`) vs. Pure Sparse (`FLAN-small`):** $\Delta\text{CIDEr} = +0.1401$, $p = 0.00285$, **significant** ($p < 0.00333$), **Rosenthal's $r = 0.2998$**, 95% CI $[0.0328, 0.2473]$.
- **Pure Hybrid (`FLAN-small`) vs. Hybrid RAG v2:** $\Delta\text{CIDEr} = -0.9362$, $p < 10^{-6}$, **significant**, **Rosenthal's $r = 0.7592$**, 95% CI $[-1.1386, -0.7339]$.

## 10. Ablation Analysis
*(Compare No-RAG `objects_only`, `dense`, `sparse`, `hybrid`, `top_k` sweep, `flan-t5-small` vs `flan-t5-base`, and `BLIP-assisted` vs `No-BLIP`.)*

## 11. Analysis of Hallucinations & Uncertainty
- **Object (`CHAIR_s`, `CHAIR_i`), Attribute, and Relation hallucination** across `100` validation + `100`/`1,000` test images.
- **Uncertainty Calibration:** Sequence log-prob confidence, ECE (10-bin), and Pearson/Spearman correlation with CIDEr.

## 12. Qualitative Analysis
*(Insert success & failure/hallucination traces from `evaluation/results_phase2/qualitative_traces.json`.)*

## 13. Discussion
*(Discuss circular YOLO-Jaccard vs. non-circular COCO-GT/SBERT retrieval metrics, BLIP-assisted vs. Pure RAG trade-offs, and `100` vs. `1,000` test stability.)*

## 14. Limitations
- Small seq2seq generator (`FLAN-T5-small` / `base`) without direct image patch cross-attention relies heavily on object detector recall and retrieved caption quality.
- `yolo26n.pt` (`conf=0.25`) is limited to 80 COCO classes and misses fine-grained attributes/relations.

## 15. Conclusion
*(Summarize main quantitative findings, statistical conclusions, and future work with stronger VLMs/rerankers.)*
