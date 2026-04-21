"""
╔══════════════════════════════════════════════════════════════╗
║          BUILDING AN LLM FROM SCRATCH — START HERE          ║
╚══════════════════════════════════════════════════════════════╝

Welcome! This course teaches you how a Large Language Model (LLM)
like ChatGPT works — and how to build one from scratch in Python.

WHAT IS AN LLM?
───────────────
A Large Language Model is a neural network trained to predict the
next word (or character) in a sequence. That's it. No magic.

    Input:  "The cat sat on the"
    Output: "mat" (highest probability next token)

When you chain this prediction many thousands of times, you get
coherent, creative text. The "intelligence" emerges from the model
learning deep patterns in enormous amounts of text.

WHAT YOU WILL BUILD:
────────────────────
A working GPT-style language model trained on Shakespeare text.
After training, it will generate text that sounds like Shakespeare!

THE LEARNING PATH (run these files in order):
─────────────────────────────────────────────
  step01_tokenizer.py        — How text becomes numbers
  step02_embeddings.py       — How numbers become meaningful vectors
  step03_self_attention.py   — The core "attention" mechanism
  step04_transformer_block.py — The building block of LLMs
  step05_full_gpt_model.py   — The complete model architecture
  step06_train_and_generate.py — Training + generating text (THE PAYOFF!)
  step07_generate.py         — Interactive text generation

TECHNOLOGY USED:
────────────────
  Python + PyTorch — the most popular deep learning framework.
  No other dependencies needed!

HARDWARE:
─────────
  • Works on CPU (training takes ~5-10 minutes)
  • Much faster on a GPU if you have one

RUN ORDER:
──────────
  python step00_start_here.py    ← you are here
  python step01_tokenizer.py
  python step02_embeddings.py
  ... and so on up to step06
"""

import sys

print("=" * 62)
print("   LLM FROM SCRATCH — Environment Check")
print("=" * 62)

# Check Python version
major, minor = sys.version_info[:2]
print(f"\n Python version: {major}.{minor}", end="")
if major >= 3 and minor >= 9:
    print("  ✓ (good)")
else:
    print("  ✗ (need Python 3.9+)")

# Check PyTorch
print("\n Checking PyTorch...", end=" ")
try:
    import torch
    print(f"✓ PyTorch {torch.__version__} is installed!")

    # Check CUDA
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total_mb = torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)
        free_mb  = (torch.cuda.get_device_properties(0).total_memory
                    - torch.cuda.memory_reserved(0)) // (1024 ** 2)
        print(f"\n GPU detected: {name}")
        print(f" VRAM: {free_mb} MB free / {total_mb} MB total")
        print(" Training will be significantly faster than CPU!")
        if free_mb < 1500:
            print(" WARNING: Low free VRAM. Close other GPU-heavy apps")
            print(" (browser, games, etc.) before running step06.")
    else:
        print("\n No GPU detected — will use CPU.")
        print(" Training in step06 will take ~5-10 minutes, that's fine.")

except ImportError:
    print("✗ NOT installed!")
    print()
    print("  Install PyTorch by running:")
    print("  pip install torch")
    print()
    print("  Or visit: https://pytorch.org/get-started/locally/")
    sys.exit(1)

print()
print("=" * 62)
print("   Everything looks good! Start with:")
print("   python step01_tokenizer.py")
print("=" * 62)
print()
print("KEY CONCEPTS YOU WILL LEARN:")
print()
print("  1. Tokenization    — text → integers")
print("  2. Embeddings      — integers → dense vectors")
print("  3. Self-Attention  — tokens communicating with each other")
print("  4. Transformer     — the architecture that powers all modern LLMs")
print("  5. Training        — adjusting weights to minimize prediction error")
print("  6. Generation      — sampling text from the trained model")
print()
print("By the end you will have built and trained a real GPT.")
print("It's small (~1M parameters vs GPT-3's 175 billion),")
print("but ARCHITECTURALLY IDENTICAL to the real thing!")
print()
