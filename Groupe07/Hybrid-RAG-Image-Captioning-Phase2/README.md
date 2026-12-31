# Hybrid RAG Image Captioning

## Project Description

Hybrid RAG is an image captioning system combining computer vision, information retrieval, and natural language generation.

## Technologies

- YOLO: Object detection
- CLIP: Image feature extraction
- FAISS: Dense retrieval
- BM25: Sparse retrieval
- RRF: Hybrid retrieval
- BLIP: Baseline caption generation
- FLAN-T5: Final caption generation
- Streamlit: User interface

## Project Structure

- app.py: Main Streamlit application
- preprocessing/: Dataset preprocessing
- object_extraction/: YOLO object detection
- feature_extraction/: CLIP feature extraction
- retrieval/: Dense, sparse and hybrid retrieval
- generation/: Caption generation
- evaluation/: Model evaluation
- scripts/: Utility scripts

## Installation

1. Clone the repository:
   git clone YOUR_GITHUB_REPOSITORY_URL
2. Enter the project folder:
   cd Hybrid_RAG
3. Create a virtual environment:
   python -m venv .venv
4. Activate it:
   .\.venv\Scripts\Activate.ps1
5. Install PyTorch CPU:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
6. Install dependencies:
   pip install -r requirements.txt

## Run the application

streamlit run app.py

## Dataset and Generated Files

Large datasets, COCO annotations, model weights, generated features and retrieval indexes are excluded from this repository. They must be obtained separately or generated using the project scripts.

## Phase 2 Modules & Reproduction

- `scripts/eda_before_after.py`: Before/After preprocessing EDA, top-50 objects, spatial relations, POS, co-occurrence plots
- `feature_extraction/extract_text_embeddings.py`: Sentence-BERT (`all-MiniLM-L6-v2`) KB embeddings + `dataset/kb_documentation.json`
- `generation/pure_hybrid_rag.py`: BLIP-free Hybrid RAG pipeline with confidence, entropy, and latency logging
- `evaluation/retrieval_evaluation_v2.py`: Non-circular COCO-GT & SBERT retrieval evaluation
- `evaluation/tune_hyperparams.py`: 10-fold CV tuning on the 100 validation images
- `evaluation/run_phase2_experiments.py`: Run `hybrid`, `dense`, `sparse`, and `objects_only` across `test99`, `val100`, `test1000`
- `evaluation/phase2_eval.py`: BLEU, METEOR, ROUGE-L, CIDEr, SPICE, BERTScore, CHAIR, ECE, and Wilcoxon/t-test suite
- `colab/Phase2_Colab_GPU.ipynb`: 1-click Google Colab T4 GPU runner for full `test1000` and `flan-t5-base` runs

## Notes

- Python 3.11 is recommended.
- Internet access may be required to download pretrained models.
- CPU execution is supported, but some operations may take longer.

