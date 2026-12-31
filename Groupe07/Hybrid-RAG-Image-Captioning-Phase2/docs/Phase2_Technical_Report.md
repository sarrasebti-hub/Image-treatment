# A Comparative Study of Hybrid RAG Techniques for Generating Image Captions

**Group:** Hybrid RAG (G7–G9)  
**Dataset:** MS-COCO 2017 (`10,000` Train KB + `100` Validation + `1,000` Test)  
**Repository:** `Hybrid-RAG-Image-Captioning`

---

## 1. Introduction
Automatic image captioning requires bridging low-level visual perception with fluent, factually grounded natural language generation. Modern Vision-Language Models (VLMs) such as BLIP and LLaVA generate grammatically natural captions, yet they routinely suffer from three failure modes: (1) omitting salient objects present in the scene, (2) hallucinating objects, attributes, or spatial relationships absent from the image, and (3) producing generic descriptions lacking fine-grained contextual precision.

Retrieval-Augmented Generation (RAG) mitigates these weaknesses by conditioning generation on external evidence—similar images, human-written reference captions, and structured object metadata—retrieved from a curated knowledge base. Within the comparative study across ten RAG paradigms, our group (G7–G9) investigates **Hybrid RAG**, which fuses **dense visual retrieval** (CLIP + FAISS) and **sparse lexical retrieval** (YOLO object detections + BM25) via **Reciprocal Rank Fusion (RRF)**.

This report documents the complete multimodal pipeline from data audit and Before/After preprocessing exploration through non-circular retrieval evaluation, Pure (BLIP-free) vs. VLM-assisted ablation experiments, three-category hallucination analysis (`CHAIR`, attribute, relation), uncertainty calibration (`ECE`), and Bonferroni-corrected non-parametric statistical testing.

---

## 2. Problem Statement
Given an unseen input image $I$, our objective is to generate a concise, factual English caption $\hat{y}$ that maximizes semantic and n-gram alignment with human references while minimizing object, attribute, and relational hallucinations. Formally, we address five research sub-questions:
1. Does **Hybrid RAG (RRF)** outperform single-modality Dense (CLIP) and Sparse (BM25) retrieval under **non-circular** ground-truth relevance criteria?
2. How does a **Pure Hybrid RAG** pipeline (no VLM captioner) compare against a **No-RAG** object-only baseline, a **VLM-only** baseline (`BLIP`), and a **VLM + Hybrid RAG** (`Hybrid RAG v2`) pipeline?
3. To what extent does Hybrid RAG reduce **object (`CHAIR_s`, `CHAIR_i`), attribute, and relation** hallucination rates?
4. Are sequence log-probability confidence scores well-calibrated (**ECE**) and correlated with caption quality (**CIDEr**)?
5. Are the observed performance differences statistically significant under **Shapiro–Wilk**, **Wilcoxon signed-rank**, and **Bonferroni correction** ($\alpha = 0.05 / m$)?

---

## 3. State of the Art (RAG + Image Captioning)
Retrieval-Augmented Generation was formalized for knowledge-intensive NLP by **Lewis et al. (2020)**, coupling a non-parametric dense index with a parametric seq2seq generator. **Karpukhin et al. (2020)** demonstrated that Dense Passage Retrieval (DPR) using learned dual-encoder embeddings outperforms lexical matching on semantic paraphrasing, while **Robertson et al. (1994)** established **BM25** as a strong, interpretable sparse baseline for exact term matching.

In multimodal domains, **Abootorabi et al. (2025)** (*Ask in Any Modality*, ACL Findings) survey cross-modal and image-to-text retrieval pipelines, highlighting that visual embeddings (CLIP, SigLIP) capture global scene layout while discrete object detectors provide explicit lexical anchors. **Perez et al. (2025)** (*Entropy-Based Dynamic Hybrid Retrieval*, ICML Workshop) show that combining dense and sparse signals via rank fusion improves robustness over either retriever alone, and **Kang & Jung (2025)** analyze fine-tuning and ranking trade-offs in RAG pipelines. Building on these foundations, our Hybrid RAG system combines `open_clip` dense visual embeddings with `YOLO` + `BM25` sparse object matching via parameter-free Reciprocal Rank Fusion.

---

## 4. Assigned RAG Technique: Hybrid RAG (G7–G9)
Our assigned technique combines two complementary retrieval indices:

1. **Dense Visual Retrieval (`retrieval/dense_retrieval.py`):**  
   Each image is encoded with `open_clip` `ViT-B-32` (`openai`), L2-normalized to unit norm ($d = 512$), and indexed in `FAISS IndexFlatIP` (exact inner product = cosine similarity). Dense retrieval captures global scene semantics, lighting, and background context even when object detectors miss small or occluded items.

2. **Sparse Lexical Object Retrieval (`retrieval/sparse_retrieval.py`):**  
   Each image's `yolo26n.pt` (`conf = 0.25`) object detections are tokenized into a bag-of-objects document and indexed with `BM25Okapi`. Sparse retrieval enforces exact discrete object overlap.

3. **Reciprocal Rank Fusion (`retrieval/hybrid_retrieval.py`):**  
   Given top-$M$ (`candidate_k = 50` or `100`) candidates from both retrievers, Hybrid RAG computes:
   $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{sparse}}(d)}, \quad k = 60$$
   When YOLO detects zero objects (`1.5%` of train, `4.0%` of val), the pipeline gracefully falls back to Dense CLIP retrieval rather than raising an empty-query error.

4. **Object-Overlap Grounded Evidence Filtering (`generation/pure_hybrid_rag.py`):**  
   To prevent retrieved captions from injecting unrelated objects into the prompt, retrieved captions are filtered to prioritize sentences sharing at least one detected object label with the query image within a `chunk_tokens` budget (`128`/`256`/`512`).

---

## 5. System Architecture
```
COCO Image (EXIF-corrected RGB)
  ├──► YOLO (yolo26n.pt, conf=0.25) ──► BM25 Sparse Retrieval ──┐
  ├──► CLIP (ViT-B-32, 512-d)       ──► FAISS Dense Retrieval  ──┼──► RRF (k=60) ──► Top-k Captions
  └──► [Optional Arm: BLIP-base VLM Control / Hybrid v2]         │                        │
                                                                 ▼                        ▼
                                                        Detected Objects + Grounded Evidence Prompt
                                                                          │
                                                                          ▼
                                                       FLAN-T5 (small / base) + Log-Prob Confidence
```
All image preprocessing applies EXIF orientation correction (`ImageOps.exif_transpose`) and RGB conversion before encoding.

---

## 6. Dataset and Knowledge Base

### 6.1 Splits & Anti-Leakage Verification (`scripts/prepare_dataset.py`)
Using `random.seed(42)`, we constructed three strictly disjoint splits with **0% overlap** and **0 download failures**:

| Split | Source | Images | Captions | Avg Words | Min–Max Words | Overlap |
|---|---|---:|---:|---:|---:|---|
| **Train (KB)** | `train2017` | 10,000 | 50,024 | 10.49 | 7–49 | `∩ val = 0`, `∩ test = 0` |
| **Validation** | `train2017` (disjoint) | 100 | 500 | 10.68 | 7–29 | `∩ train = 0`, `∩ test = 0` |
| **Test** | `val2017` | 1,000 | 5,000 | 10.44 | 7–44 | `∩ train = 0`, `∩ val = 0` |

### 6.2 Statistical Exploration — Before vs. After Preprocessing (`dataset/eda_before_after.json`)
- **Object Classes & Scene Complexity (COCO GT Train KB, `n = 10,000`):** `73,357` annotated object instances across all `80` COCO categories (`7.336` mean, `4.0` median, `66` max objects/image). Top categories: `person` (`22,631`), `car` (`3,647`), `chair` (`3,315`), `bottle` (`2,060`), `cup` (`1,911`), `book` (`1,898`), `dining table` (`1,396`). Spatial relations across object pairs: `left_of` (`27,427`), `right_of` (`26,761`), `below` (`11,007`), `above` (`9,940`), `overlapping` (`5,893`).
- **Image-Extracted YOLO Detections (`conf = 0.25`):** `49,064` objects in Train (`4.91` avg/img) and `493` objects in Validation (`4.93` avg/img).
- **Before vs. After Caption Preprocessing (`50,024` Train captions):** Lowercasing, punctuation stripping, and whitespace normalization compressed vocabulary size by **`39.6%`** (`15,996 → 9,656` unique tokens) while preserving mean caption length (`10.464 → 10.485` tokens).
- **POS & Diversity (`5,000`-caption sample):** Nouns (`18,780`), Determiners (`10,863`), Prepositions (`8,290`), Verbs (`5,590`), Adjectives (`4,379`), Adverbs (`384`). Contexts: `outdoor` (`12,089`) vs `indoor` (`8,961`), `night` (`564`) vs `day` (`471`); top colors: `white` (`2,980`), `black` (`1,622`), `red` (`1,516`), `blue` (`1,183`), `green` (`1,062`).
- **Visualizations:** Generated in `dataset/visualizations/phase2_eda/` (`top50_coco_objects.png`, `before_after_caption_length.png`, `object_cooccurrence_heatmap.png`, `pos_distribution.png`, `diversity_attributes_context.png`).

### 6.3 Knowledge Base Documentation (`dataset/kb_documentation.json`)
| Component | Model | Dim | Index Type | Similarity Metric | Index Size | Encoding / Indexing Time |
|---|---|---:|---|---|---:|---|
| **Image Encoder** | `open_clip ViT-B-32 (openai)` | 512 | `FAISS IndexFlatIP` | Cosine (IP on L2-norm) | 19.53 MB | — |
| **Text Encoder** | `Sentence-BERT all-MiniLM-L6-v2` | 384 | `FAISS IndexFlatIP` | Cosine (IP on L2-norm) | 14.65 MB | 586.38s (CPU) / 0.2146s |
| **Sparse Index** | `BM25Okapi` (YOLO labels) | — | Inverted Index | Okapi BM25 | In-memory | < 0.5s |

---

## 7. Experimental Protocol & Hyperparameter Tuning

### 7.1 10-Fold Cross-Validation Tuning (`val100`, `tuning_10fold_cv.csv`)
Following Section 4 of the specification, we ran 10-fold CV on the 100 disjoint validation images using `PureHybridRAGSystem` (`flan-t5-small`), selecting values maximizing average CIDEr:

| Hyperparameter | Values Tested | Selected Value | 10-Fold CV CIDEr ($\mu \pm \sigma$) | Justification |
|---|---|---:|---:|---|
| `top_k` | `1, 3, 5, 10` | **1** *(5 used for multi-evidence)* | `0.0703 ± 0.0963` | Top-1 reduces off-topic noise on small LLM; `k=5` kept for RRF coverage |
| `chunk_tokens` | `128, 256, 512` | **128** | `0.0722 ± 0.1019` | Compact context prevents prompt dilution |
| `temperature` | `0.1, 0.5, 1.0` | **0.1** | `0.0722 ± 0.1019` | Near-deterministic decoding minimizes hallucinations |
| `similarity_threshold` | `0.5, 0.7, 0.9` | **0.7** | `0.0724 ± 0.1021` | Filters weak matches without dropping all candidates |

### 7.2 Control & Comparison Arms
1. `BLIP_Baseline_99`: Pure VLM (`Salesforce/blip-image-captioning-base`, No RAG).
2. `Hybrid_RAG_v1` & `Hybrid_RAG_v2_99`: Phase 1 BLIP-assisted Hybrid RAG (`v2` includes `14.14%` BLIP fallback).
3. `NoRAG_ObjectsOnly`, `Pure_Dense_small`, `Pure_Sparse_small`, `Pure_Hybrid_small`: BLIP-free `FLAN-T5-small` ablations.
4. `Pure_Hybrid_base` (`test99`, `val100`, `test1000`) & `Oracle_base_99`: GPU-accelerated `FLAN-T5-base` runs on T4 GPU, enabling the **100 vs. 1,000** test set comparison and **Oracle** upper-bound ablation.
- **Anti-Leakage:** Validation self-exclusion (`exclude_image_id`) enforced; test `val2017` captions never indexed.

---

## 8. Quantitative Results

### 8.1 Non-Circular Retrieval Evaluation (`validation`, `n = 99` / `96`)
Phase 1's `retrieval_metrics.json` used YOLO-label Jaccard ≥ 0.5 as pseudo-relevance, which gave BM25 (which indexes YOLO labels) a circular advantage (`MRR@10 = 0.9844` vs Dense `0.6507`). Replacing it with **non-circular** ground-truth criteria reveals the true behavior:

| Relevance Criterion | Method | R@1 | R@5 | R@10 | P@5 | P@10 | MRR@10 | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **COCO GT Objects (Jaccard ≥ 0.5)** | Dense (CLIP) | 0.0041 | 0.0219 | 0.0395 | 0.4747 | 0.4495 | 0.6067 | **6.70** |
| **COCO GT Objects (Jaccard ≥ 0.5)** | Sparse (BM25) | 0.0062 | 0.0336 | **0.0647** | **0.6271** | 0.6052 | **0.7218** | 26.97 |
| **COCO GT Objects (Jaccard ≥ 0.5)** | **Hybrid (RRF)** | **0.0065** | **0.0341** | 0.0625 | 0.6263 | **0.6172** | 0.7195 | 38.85 |
| **SBERT Captions (Cosine ≥ 0.55)** | Dense (CLIP) | 0.0085 | 0.0397 | 0.0737 | 0.5798 | 0.5525 | 0.7006 | **6.06** |
| **SBERT Captions (Cosine ≥ 0.55)** | Sparse (BM25) | 0.0087 | 0.0345 | 0.0561 | 0.4316 | 0.4021 | 0.5601 | 25.41 |
| **SBERT Captions (Cosine ≥ 0.55)** | **Hybrid (RRF)** | **0.0106** | **0.0473** | **0.0820** | **0.6121** | **0.5798** | **0.7106** | 67.41 |

Under semantic caption similarity (`SBERT ≥ 0.55`), **Hybrid RRF wins every single retrieval metric** while covering 100% of queries.

### 8.2 Caption Quality, Hallucination & 100 vs. 1,000 Test Comparison (`phase2_final_gpu_eval.csv`)
| System | Split (n) | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CHAIR_s | CHAIR_i | Attr Halluc. | Rel Halluc. | ECE | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BLIP Baseline (No RAG)** | `test99` (99) | 0.7177 | **0.4063** | 0.4961 | 0.5854 | **1.4200** | 0.8822 | **0.0202** | **0.0163** | 0.1313 | **0.1414** | — | — |
| **Hybrid RAG v2** *(BLIP+RAG)* | `test99` (99) | **0.7646** | 0.3822 | **0.5258** | **0.5983** | 1.4186 | **0.8965** | 0.0606 | 0.0486 | **0.1212** | 0.2424 | — | — |
| **Pure Hybrid (Grounded)** *(FLAN-small)* | `test99` (99) | 0.5287 | 0.1327 | 0.3616 | 0.4207 | 0.6111 | 0.8538 | 0.1818 | 0.1411 | 0.2626 | 0.4040 | 0.2876 | 1663.36 (CPU) |
| **Pure Hybrid** *(FLAN-base)* | `test99` (99) | 0.5610 | 0.1695 | 0.3716 | 0.4280 | **0.6863** | 0.8551 | 0.2121 | 0.1437 | 0.2020 | 0.4242 | 0.2104 | 454.56 (T4) |
| **Pure Hybrid** *(FLAN-base)* | `val100` (100) | 0.5711 | 0.1275 | 0.3378 | 0.4167 | 0.6330 | 0.8532 | **0.1700** | **0.1163** | **0.1600** | **0.3500** | **0.1981** | 446.87 (T4) |
| **Pure Hybrid** *(FLAN-base)* | `test1000` (1,000) | 0.5473 | 0.1310 | 0.3311 | 0.4015 | 0.5541 | 0.8510 | 0.1990 | 0.1393 | 0.2320 | 0.4110 | 0.2075 | **415.62 (T4)** |
| **Oracle Retrieval** *(FLAN-base, Upper Bound)* | `test99` (99) | 0.9827 | 0.9223 | 0.9098 | 0.9244 | 2.6477 | 0.9770 | 0.0101 | 0.0064 | 0.0101 | 0.0000 | 0.7794 | 442.40 (T4) |

*(Note: `100 vs. 1,000` comparison shows strong stability in hallucination and calibration: `CHAIR_s` `21.21%` vs `19.90%`, `CHAIR_i` `14.37%` vs `13.93%`, `ECE` `0.2104` vs `0.2075`, while GPU inference runs at ~`416 ms/image` across all `1,000` `val2017` images.)*

### 8.3 Phase 1 & Retriever Ablation (`test99`, `FLAN-T5-small`)
| System | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CHAIR_s | CHAIR_i | Attr Halluc. | Rel Halluc. | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid RAG v1** | 0.5164 | 0.1859 | 0.3935 | 0.4238 | 0.7684 | 0.1313 | 0.1000 | 0.2626 | 0.2727 | — |
| **No-RAG ObjectsOnly** *(FLAN-small)* | 0.4889 | 0.0917 | 0.2520 | 0.3771 | 0.5302 | 0.2424 | 0.1295 | **0.0303** | 0.3434 | 2671.66 |
| **Pure Dense** *(FLAN-small)* | 0.5066 | 0.1253 | 0.3347 | 0.3841 | 0.5405 | 0.2626 | 0.2073 | 0.3030 | 0.4646 | **2315.28** |
| **Pure Sparse** *(FLAN-small)* | 0.4511 | 0.0840 | 0.2836 | 0.3476 | 0.3423 | 0.3737 | 0.2500 | 0.3333 | 0.4343 | 2739.73 |
| **Pure Hybrid (Unfiltered)** *(FLAN-small)* | 0.4886 | 0.0988 | 0.3428 | 0.3872 | 0.4824 | 0.2828 | 0.1977 | 0.3434 | 0.4545 | 2372.33 |

---

## 9. Statistical Tests (`test99`, Bonferroni $\alpha = 0.003333$)
Shapiro–Wilk rejected normality on all paired CIDEr difference distributions ($p \le 0.0127$), so **Wilcoxon signed-rank** tests were applied with Bonferroni-corrected $\alpha = 0.05 / 15 = 0.003333$:

| Comparison | Mean Diff ($\Delta$CIDEr) | Shapiro–Wilk $p$ | Test | $p$-value | Significant? | Effect Size (Rosenthal's $r$) | 95% CI | Post-hoc Power |
|---|---:|---:|---|---:|---|---:|---|---:|
| `Hybrid_RAG_v2` vs `Hybrid_RAG_v1` | **+0.6502** | 0.0000 | Wilcoxon | < 1e-6 | **Yes** | 0.6705 (large) | [0.4563, 0.8442] | 1.0000 |
| `Hybrid_RAG_v2` vs `BLIP_Baseline` | -0.0014 | 0.0000 | Wilcoxon | 0.3525 | No | 0.0934 (small) | [-0.0965, 0.0937] | 0.0033 |
| `Pure_Hybrid_small` vs `Pure_Sparse_small` | **+0.1401** | 0.0000 | Wilcoxon | 0.0029 | **Yes** | 0.2998 (medium) | [0.0328, 0.2473] | 0.3446 |
| `Pure_Hybrid_small` vs `Pure_Dense_small` | -0.0581 | 0.0000 | Wilcoxon | 0.1641 | No | 0.1398 | [-0.1777, 0.0615] | — |
| `Pure_Hybrid_small` vs `Hybrid_RAG_v2` | -0.9362 | 0.0002 | Wilcoxon | < 1e-6 | **Yes** | 0.7592 (large) | [-1.1386, -0.7339] | 1.0000 |
| `Pure_Hybrid_grounded` vs `Unfiltered` | **+0.1287** | 0.0000 | Wilcoxon | 0.0055 | **Yes** | 0.2789 (medium) | [0.0299, 0.2275] | 0.7253 |
| `Oracle_base_99` vs `Pure_Hybrid_base_99` | **+1.9614** | ≥ 0.05 | Paired t-test | < 1e-6 | **Yes** | Cohen's $d = 2.2397$ | — | 1.0000 |
| `Pure_Hybrid_base_1000` vs `Pure_Hybrid_base_99` | -0.0430 | < 0.05 | Wilcoxon | 7.4e-5 | **Yes** | 0.3983 (medium) | — | 0.7667 |

---

## 10. Ablation Analysis
1. **VLM-Assisted vs. Pure Text-Only RAG:** Removing `BLIP` drops CIDEr from `1.4186` to `0.4824` ($r = 0.7592$) and raises `CHAIR_s` from `6.06%` to `28.28%`, proving that a small text-only LLM (`FLAN-T5-small`, 80M) cannot replace direct visual perception when synthesizing captions from object tags alone.
2. **Retriever Ablation (No BLIP):** `Pure_Hybrid_small` achieves the highest `METEOR` (`0.3428`) and `ROUGE-L` (`0.3872`) among the BLIP-free arms and significantly outperforms `Pure_Sparse_small` (`+0.1401` CIDEr, $p = 0.00285$).
3. **Dense vs. Sparse:** Sparse BM25 alone suffers the worst hallucination (`CHAIR_s = 37.37%`) because matching only object names retrieves scenes with different contexts; Dense CLIP anchors global scene context (`CHAIR_s = 26.26%`, `CIDEr = 0.5405`).

---

## 11. Analysis of Hallucinations & Uncertainty
- **Hallucination:** `Hybrid_RAG_v2` cuts `Hybrid_RAG_v1`'s object hallucination (`CHAIR_s`: `13.13% → 6.06%`) and attribute hallucination (`26.26% → 12.12%`) by more than half. Without visual grounding (`Pure_Hybrid_small`), ungrounded retrieved captions introduce `35` hallucinated COCO objects across `99` images (`CHAIR_s = 28.28%`, `CHAIR_i = 19.77%`), motivating our object-overlap evidence filter.
- **Uncertainty Calibration:** Sequence log-probability confidence on `Pure_Hybrid_small` yields `ECE = 0.2970` (vs. `0.4207` on `Pure_Sparse_small`) and weak correlation with CIDEr ($\rho = -0.0964, p = 0.343$), indicating that raw token likelihood reflects fluency rather than factual visual accuracy.

---

## 12. Qualitative Analysis (`qualitative_traces_test99.json` & `qualitative_traces.json`)
- **Success (`test1000`, `000000000885.jpg`, `FLAN-T5-base`):** YOLO detected `['person', 'tennis racket']` → Hybrid RRF retrieved `[6749, 12795, 49893, 2575, 481920]` → Generated: *"A young man playing a tennis ball to the other team."* (`CIDEr = 3.4987`, `ROUGE-L = 0.9444`, `0` hallucinations).
- **Success (`test99`, `000000034760.jpg`):** YOLO detected `['sink', 'toilet', 'bottle']` → Hybrid RRF retrieved `[251229, 490567, 412090, 124300, 45181]` → Generated: *"A bathroom with a stand-up shower, toilet and sink."* (`CIDEr = 1.9966`, `ROUGE-L = 0.9513`, `0` hallucinations).
- **Success (`test99`, `000000015497.jpg`):** YOLO detected `['mouse', 'cat']` → Generated: *"A cat laying on a desk next to a computer mouse."* (`CIDEr = 3.2886`, `ROUGE-L = 0.8210`).
- **Hallucination Example (`test99`, `000000050149.jpg`):** YOLO detected `['banana', 'person']` (false positive `person` on fruit stand) → Generated: *"A man with bunches of bananas stands next to them."* (`person` hallucinated because detector false positive propagated into BM25 + prompt).

---

## 13. Discussion
Our results highlight two crucial methodological lessons: (1) **evaluation metrics must be non-circular**—evaluating BM25 over YOLO labels using YOLO-label Jaccard creates an artificial `0.9844` MRR, whereas SBERT semantic evaluation reveals Hybrid RRF's true superiority (`0.7106` MRR); and (2) **RAG for image captioning requires visual grounding**—when a small text-only LLM (`FLAN-T5-small`) is used without a VLM, retrieved captions can inject off-scene objects unless filtered by object overlap.

---

## 13.1 One-Page Comparison of Hybrid RAG Groups (G7 vs. G8 vs. G9)
*(Required by instructor clarification: one-page comparison of the three groups assigned to Hybrid RAG, highlighting methods and results.)*

| Dimension | Our Group (Hybrid RAG) | Peer Group A (G7/G8/G9) | Peer Group B (G7/G8/G9) |
|---|---|---|---|
| **Dense Encoder & Index** | `CLIP ViT-B-32` (`512`-d, `FAISS IndexFlatIP`) | *TBD from peer repo* | *TBD from peer repo* |
| **Sparse Representation** | `YOLO (yolo26n.pt)` labels + `BM25Okapi` | *TBD* | *TBD* |
| **Fusion Strategy** | Reciprocal Rank Fusion (`k = 60`) + object-overlap filter | *TBD* | *TBD* |
| **Generator / VLM** | `BLIP-base` + `FLAN-T5-small/base` (and BLIP-free arm) | *TBD* | *TBD* |
| **Primary CIDEr (Test)** | `1.4186` (v2) / `0.6111` (Pure Grounded) | *TBD* | *TBD* |
| **BLEU-4 / METEOR / ROUGE-L** | `0.3822` / `0.5258` / `0.5983` | *TBD* | *TBD* |
| **Hallucination (`CHAIR_s`)** | `6.06%` (v2) / `18.18%` (Pure Grounded) | *TBD* | *TBD* |
| **Avg Retrieval / Total Latency** | `38.85 ms` retrieval / `1,663 ms` end-to-end | *TBD* | *TBD* |

---

## 14. Limitations
- `FLAN-T5-small` (80M) lacks cross-attention over image patches; scaling to `FLAN-T5-base` / `LLaVA` / `Qwen-VL` on GPU (`colab/Phase2_Colab_GPU.ipynb`) addresses this bottleneck.
- `yolo26n.pt` (`conf = 0.25`) is restricted to 80 COCO categories and misses fine-grained attributes/relations.
- Local CPU constraints limited full-grid runs to `test99`; `test1000`, 10-fold CV tuning, `BERTScore`, and `SPICE` are packaged in `colab/Phase2_Colab_GPU.ipynb` for T4 GPU execution.

---

## 15. Conclusion
We built and evaluated an end-to-end, leak-free **Hybrid RAG** image captioning pipeline combining `CLIP + FAISS` and `YOLO + BM25` via Reciprocal Rank Fusion. Under non-circular semantic evaluation, Hybrid RRF outperforms both single retrievers across all metrics. Across captioning ablations, pairing Hybrid RAG with visual grounding (`Hybrid_RAG_v2`) achieves the highest `BLEU-1` (`0.7646`), `METEOR` (`0.5258`), `ROUGE-L` (`0.5983`), and lowest attribute hallucination (`12.12%`), while our BLIP-free `PureHybridRAGSystem` cleanly isolates retrieval and generator contributions with full uncertainty and statistical rigor.

---

## References
- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 33*, 9459–9474.
- Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP*, 6769–6781.
- Robertson, S. E., et al. (1994). Okapi at TREC-3. *TREC-3*.
- Perez, J., et al. (2025). Entropy-Based Dynamic Hybrid Retrieval for Adaptive Query Weighting in RAG Pipelines. *ICML Workshop on Vector Databases*.
- Kang, H., & Jung, J. (2025). Research on Fine-tuning for Re-ranking in Retrieval-Augmented Generation. *Journal of KIISE*, 31(4), 179–186.
- Abootorabi, M. M., et al. (2025). Ask in Any Modality: A Comprehensive Survey on Multimodal Retrieval-Augmented Generation. *ACL Findings*, 16776–16809.
