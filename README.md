# LLM Training Kata

A hands-on, beginner-friendly course for building a GPT-style Large Language Model **from scratch** using Python and PyTorch.

By the end of this kata you will have built and **trained a real GPT** on Shakespeare text. It is architecturally identical to GPT-2 — just scaled down to ~1M parameters so it trains in minutes on a laptop GPU.

---

## What You Will Build

A working character-level language model that generates Shakespeare-flavoured text like this:

```
ROMEO:
The heavens have thought upon the world,
And so the state of man like to the stars
Is not so well as in the morning air.
```

---

## Learning Path

Work through the files **in order**. Each file is self-contained and executable, with detailed comments and explanations.

| Step | File | Concept |
|------|------|---------|
| 0 | `step00_start_here.py` | Orientation + environment check |
| 1 | `step01_tokenizer.py` | How text becomes numbers (tokenisation) |
| 2 | `step02_embeddings.py` | How integers become meaningful vectors |
| 3 | `step03_self_attention.py` | The core attention mechanism |
| 4 | `step04_transformer_block.py` | Multi-head attention + FFN + residuals |
| 5 | `step05_full_gpt_model.py` | Complete GPT architecture |
| 6 | `step06_train_and_generate.py` | Train on Shakespeare + generate text |
| 7 | `step07_generate.py` | Interactive prompting of your trained model |

---

## Prerequisites

- Python 3.9+
- PyTorch (see installation below)
- An NVIDIA GPU is optional but speeds up training significantly

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/Amit-Roy/llm-training-kata
cd llm-training-kata
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Install PyTorch

**Check for a GPU first:**
```bash
nvidia-smi
```

If you have an NVIDIA GPU (CUDA 12.x), install the CUDA build (~2.6 GB, much faster training):
```bash
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
```

If you have no NVIDIA GPU (CPU only, ~114 MB):
```bash
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 4. Verify the setup

```bash
.venv\Scripts\python step00_start_here.py
```

You should see your Python version, PyTorch version, and GPU status.

---

## Running the Steps

Run each file with the virtual environment's Python:

```bash
.venv\Scripts\python step01_tokenizer.py
.venv\Scripts\python step02_embeddings.py
.venv\Scripts\python step03_self_attention.py
.venv\Scripts\python step04_transformer_block.py
.venv\Scripts\python step05_full_gpt_model.py
.venv\Scripts\python step06_train_and_generate.py   # ← trains the model (~5 min)
.venv\Scripts\python step07_generate.py              # ← interactive generation
```

---

## What Happens During Training (step06)

Training prints a progress table showing loss decreasing over time:

```
  Step    Train Loss    Val Loss      Time
  ------  ----------  ----------  --------
       0      4.1731      4.1714      0.3s
     300      1.8502      1.9644     12.1s
     600      1.6123      1.7891     24.0s
    ...
    3000      1.3214      1.5502    120.4s
```

- **Train loss** — how wrong the model is on data it has seen
- **Val loss** — how wrong on data it has never seen (tests generalisation)
- Both should decrease. If val loss rises while train loss falls, the model is overfitting.

After training completes, the model is saved to `tinygpt_checkpoint.pth`.

---

## Key Concepts Covered

| Concept | Where |
|---------|-------|
| Tokenisation (character-level) | step01 |
| Token + positional embeddings | step02 |
| Scaled dot-product attention | step03 |
| Causal (autoregressive) masking | step03, step04 |
| Multi-head attention | step04 |
| Feed-forward network (MLP) | step04 |
| Layer normalisation + residual connections | step04 |
| Weight tying | step05 |
| Cross-entropy loss | step05, step06 |
| AdamW optimiser | step06 |
| Gradient clipping | step06 |
| Temperature + top-k sampling | step05, step07 |

---

## Project Structure

```
learn_model_training/
├── step00_start_here.py         # Start here
├── step01_tokenizer.py
├── step02_embeddings.py
├── step03_self_attention.py
├── step04_transformer_block.py
├── step05_full_gpt_model.py
├── step06_train_and_generate.py
├── step07_generate.py
├── requirements.txt
├── data/                        # Auto-created by step06 (Shakespeare dataset)
└── tinygpt_checkpoint.pth       # Created after running step06
```

---

## Credits

- Training data: [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) by Andrej Karpathy
- Architecture based on: [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017)
- Implementation style inspired by: [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy

## License

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Licensed under [MITNC-1.0](LICENSE) (MIT + NO CLAUDE License).
