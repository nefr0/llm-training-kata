# Project: Learn Model Training

## Python Environment

This project uses a virtual environment located at `.venv/` in the workspace root.

**Always use the venv when running Python commands:**

- Activate:  `.venv\Scripts\activate`
- Python:    `.venv\Scripts\python`
- Pip:       `.venv\Scripts\pip`

**Never use bare `python` or `pip` commands.** Always prefix with the venv path or ensure the venv is activated first.

Examples:
```
# Correct
.venv\Scripts\python step01_tokenizer.py
.venv\Scripts\pip install torch

# Incorrect
python step01_tokenizer.py
pip install torch
```

## Installing Dependencies

**Check for a GPU first:**
```
nvidia-smi
```

If you have an NVIDIA GPU, install the CUDA build (much faster training):
```
# CUDA 12.6 build — works with CUDA 12.x drivers
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
```

If you have no NVIDIA GPU (CPU only):
```
# CPU-only build — smaller download (~114 MB vs ~2.6 GB)
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Verify the install and confirm GPU detection:
```
.venv\Scripts\python step00_start_here.py
```

## Running the learning steps

Steps must be run in order using the venv:

```
.venv\Scripts\python step00_start_here.py
.venv\Scripts\python step01_tokenizer.py
.venv\Scripts\python step02_embeddings.py
.venv\Scripts\python step03_self_attention.py
.venv\Scripts\python step04_transformer_block.py
.venv\Scripts\python step05_full_gpt_model.py
.venv\Scripts\python step06_train_and_generate.py
.venv\Scripts\python step07_generate.py
```

## Project Structure

- `step00_` → `step07_`: Ordered learning modules — each is self-contained and executable
- `data/`: Downloaded training data (auto-created by step06)
- `tinygpt_checkpoint.pth`: Saved model weights (created by step06)
- `requirements.txt`: Only dependency is `torch`
