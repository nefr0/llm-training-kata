"""
STEP 7: INTERACTIVE GENERATION — Talk to Your Trained Model
============================================================
After running step06, you have a trained checkpoint file.
This script loads that checkpoint and lets you generate text
interactively with any prompt you choose.

Run with: python step07_generate.py

You will be prompted to:
  1. Enter a text prompt (or press Enter for a default)
  2. Choose how many tokens to generate
  3. Adjust temperature (optional)

TEMPERATURE EXPLAINED:
───────────────────────
Temperature controls how "creative" vs "focused" the output is.

  temperature = 0.2  → very focused, repetitive, predictable
  temperature = 0.8  → balanced (recommended)
  temperature = 1.0  → matches training distribution exactly
  temperature = 1.5  → very creative, sometimes incoherent

Mathematically: logits = logits / temperature
  Low T  → divides by small number → exaggerates differences → sharp distribution
  High T → divides by large number → compresses differences → flat distribution

TOP-K SAMPLING:
───────────────
Instead of sampling from ALL vocab tokens, we only consider the
top-k most probable ones. This prevents the model from ever
picking very unlikely (usually nonsensical) tokens.
  top_k=1   → always pick the single most likely token (greedy — boring)
  top_k=40  → pick from top 40 (good balance)
  top_k=None → sample from full vocabulary (may produce weird tokens)
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT = "tinygpt_checkpoint.pth"


# ═══════════════════════════════════════════════════════════════
# MODEL (must match step06 exactly to load the checkpoint)
# ═══════════════════════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.d_model  = d_model
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj  = nn.Linear(d_model, d_model,     bias=False)
        self.mask: torch.Tensor
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        Q, K, V = self.qkv_proj(x).split(self.d_model, dim=2)
        def rh(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        Q, K, V = rh(Q), rh(K), rh(V)
        s = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        s = s.masked_fill(self.mask[:T, :T], float('-inf'))
        out = F.softmax(s, dim=-1) @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, context_length)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = FeedForward(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, context_length):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding   = nn.Embedding(context_length, d_model)
        self.blocks   = nn.Sequential(
            *[TransformerBlock(d_model, n_heads, context_length) for _ in range(n_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, token_ids, targets=None):
        B, T = token_ids.shape
        pos  = torch.arange(T, device=token_ids.device)
        x    = self.token_embedding(token_ids) + self.pos_embedding(pos)
        x    = self.blocks(x)
        x    = self.ln_final(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            ctx    = token_ids[:, -self.context_length:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            nxt   = torch.multinomial(probs, num_samples=1)
            token_ids = torch.cat([token_ids, nxt], dim=1)
        return token_ids


# ═══════════════════════════════════════════════════════════════
# LOAD MODEL FROM CHECKPOINT
# ═══════════════════════════════════════════════════════════════

def load_model(checkpoint_path: str, device: str):
    """Load a trained TinyGPT from a checkpoint file."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint '{checkpoint_path}' not found.\n"
            "Run step06_train_and_generate.py first to train the model!"
        )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    cfg = ckpt["config"]
    model = TinyGPT(
        vocab_size      = cfg["vocab_size"],
        d_model         = cfg["d_model"],
        n_heads         = cfg["n_heads"],
        n_layers        = cfg["n_layers"],
        context_length  = cfg["context_length"],
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    c2i = ckpt["c2i"]
    i2c = ckpt["i2c"]
    # Convert string keys back to integers (JSON serialization converts them)
    i2c = {int(k): v for k, v in i2c.items()}

    encode = lambda s: [c2i[ch] for ch in s if ch in c2i]
    decode = lambda ids: "".join(i2c.get(i, "?") for i in ids)

    return model, encode, decode, cfg


# ═══════════════════════════════════════════════════════════════
# INTERACTIVE GENERATION
# ═══════════════════════════════════════════════════════════════

def interactive_generate(model, encode, decode, cfg, device):
    """Run an interactive generation loop."""

    context_length = cfg["context_length"]

    print("\nType a prompt and press Enter. The model continues the text.")
    print("Type 'quit' to exit.\n")

    while True:
        # ── Get prompt ────────────────────────────────────
        try:
            prompt = input("Your prompt (or press Enter for '\\n'): ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if prompt.lower() == "quit":
            print("Goodbye!")
            break

        if prompt == "":
            prompt = "\n"

        # ── Get generation settings ───────────────────────
        try:
            n_tokens = int(input("  Tokens to generate [200]: ").strip() or "200")
        except ValueError:
            n_tokens = 200

        try:
            temp_str = input("  Temperature [0.8]: ").strip() or "0.8"
            temperature = float(temp_str)
        except ValueError:
            temperature = 0.8

        try:
            topk_str = input("  Top-k [40] (or 0 for none): ").strip() or "40"
            top_k = int(topk_str)
            if top_k == 0:
                top_k = None
        except ValueError:
            top_k = 40

        # ── Encode prompt ─────────────────────────────────
        encoded = encode(prompt)
        if not encoded:
            print("  (Prompt contains characters not in the vocabulary — using newline)")
            encoded = encode("\n")

        token_ids = torch.tensor([encoded], dtype=torch.long, device=device)

        # Trim to context window
        if token_ids.shape[1] > context_length:
            token_ids = token_ids[:, -context_length:]
            print(f"  (Prompt trimmed to last {context_length} characters)")

        # ── Generate ──────────────────────────────────────
        print(f"\n  Generating {n_tokens} tokens (temperature={temperature}, top_k={top_k})...\n")
        print("─" * 64)
        print(prompt, end="", flush=True)

        with torch.no_grad():
            generated = model.generate(token_ids, n_tokens, temperature, top_k)

        # Print only the NEW tokens (not the prompt)
        new_token_ids = generated[0, len(encoded):].tolist()
        new_text      = decode(new_token_ids)
        print(new_text)
        print("─" * 64)
        print()


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 64)
    print("TinyGPT — Interactive Text Generation")
    print("=" * 64)
    print(f"\nDevice: {device}")

    print(f"\nLoading checkpoint: {CHECKPOINT}")
    try:
        model, encode, decode, cfg = load_model(CHECKPOINT, device)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        return

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded successfully!")
    print(f"  Parameters   : {n_params:,}")
    print(f"  Vocabulary   : {cfg['vocab_size']} tokens")
    print(f"  Architecture : {cfg['n_layers']} layers, d_model={cfg['d_model']}")

    # Run one automatic generation first as a demo
    print("\nQuick demo (generating 200 tokens from newline prompt):")
    print("─" * 64)
    start   = torch.tensor([[0]], dtype=torch.long, device=device)
    gen_ids = model.generate(start, 200, temperature=0.8, top_k=40)
    print(decode(gen_ids[0].tolist()))
    print("─" * 64)

    # Interactive loop
    interactive_generate(model, encode, decode, cfg, device)


if __name__ == "__main__":
    main()
