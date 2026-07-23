# FinSight — Fine-tuned RAG for Financial Documents

A domain-specific financial assistant combining a QLoRA fine-tuned LLM (Phi-3-mini-128k-instruct) with RAG over real SEC filings (10-K/10-Q). Training uses RAFT (Retrieval-Augmented Fine-Tuning) so every training example matches the inference prompt: retrieved context + question → grounded, cited answer.

## Architecture

Two separate flows:

1. **Training pipeline:** FinQA train split → RAFT-formatted instruction data → QLoRA fine-tune of `microsoft/Phi-3-mini-128k-instruct` → merged model pushed to HuggingFace Hub (`finsight/phi3-mini-raft-merged`).
2. **Inference pipeline:** query → sentence-transformers embedding → ChromaDB retrieval over indexed 10-K/10-Q chunks (metadata-filtered) → RAFT-style prompt → fine-tuned model → grounded answer with section citations.

## Setup

Requires Python 3.11.

```bash
git clone <repo-url>
cd FinSight
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
```

`requirements.lock` at the repo root is the single source of truth for dependency versions. Any other requirements file in this repo must be a strict subset of it at identical versions. Do not upgrade `transformers`, `peft`, `trl`, or `bitsandbytes` independently — they break each other across minor versions. To change versions, regenerate the entire lockfile and verify training and serving still work.

**Platform note:** the lockfile is the Linux reference (training runs on Colab T4, serving on HuggingFace Spaces Docker). On macOS, `bitsandbytes` has no CUDA support — local installs are for development and testing only; training requires a CUDA GPU.

## Running

- **Training** runs on Google Colab (free T4), logging to Weights & Biases. Colab setup instructions land with the fine-tuning environment ticket (FT-1).
- **Inference/demo** is a Gradio app backed by the merged model on a free CPU HuggingFace Space (~30–60s per answer). Deployment instructions land with the DEPLOY tickets.
- `make reproduce` will run data-prep → train → eval on a small subset (coming with the REPRO tickets).

## Development

- Format/lint: `black` + `ruff` (pre-commit config coming in a later REPRO ticket).
- Tests: `pytest` — unit tests required for data preprocessing scripts.
- CI: GitHub Actions (lint + unit tests + Docker build check) wired in REPRO-6.

## Evaluation

Built before training. 4-cell ablation (base / fine-tuned × no-RAG / RAG) on FinanceBench, which is held-out eval only — zero training examples from it. Primary metric is binary LLM-judge correctness across all 150 questions (the only metric with full coverage, since ~35% of gold answers are numeric); numerical-correctness rate on the numeric stratum (~52 questions) is secondary. All numbers reported with bootstrap 95% CIs on the paired per-question difference; retrieval quality (Recall@k / NDCG) reported separately from generation quality.

## Project roadmap

Source of truth: the FinSight Notion page ("Revised Plan v2") and the FinSight Roadmap Board.
