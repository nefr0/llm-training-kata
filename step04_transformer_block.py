"""
STEP 4: THE TRANSFORMER BLOCK — The Repeating Building Block
=============================================================
Now we assemble all the pieces into a single "Transformer block".
The full GPT model is just many of these blocks stacked on top
of each other.

A Transformer block has four components:

  ┌─────────────────────────────────────────────────────┐
  │  Input x                                            │
  │       │                                             │
  │       ├──→ LayerNorm → Multi-Head Attention ──→ +   │
  │       │                                         ↑   │
  │       └─────────────────────────────────────────┘   │
  │       │         (residual connection)               │
  │       │                                             │
  │       ├──→ LayerNorm → Feed-Forward Network ──→ +   │
  │       │                                         ↑   │
  │       └─────────────────────────────────────────┘   │
  │       │         (residual connection)               │
  │  Output x'                                          │
  └─────────────────────────────────────────────────────┘

COMPONENT 1 — MULTI-HEAD ATTENTION:
  Run self-attention multiple times in parallel, each with its own
  Q, K, V weight matrices ("heads"). Results are concatenated.
  Why multiple heads? Each head learns different relationships:
    - Head 1: might learn grammatical dependencies
    - Head 2: might learn coreference ("it" → "animal")
    - Head 3: might learn positional patterns
    - etc.

COMPONENT 2 — FEED-FORWARD NETWORK (FFN):
  A simple two-layer MLP applied to EACH TOKEN INDEPENDENTLY.
  Structure: Linear → GELU → Linear
  Inner dimension is 4× the embedding size (standard practice).
  This is where the model stores "factual knowledge" — it acts
  like a key-value memory.

COMPONENT 3 — LAYER NORMALIZATION:
  Normalizes activations to have mean≈0, std≈1.
  Applied BEFORE each sub-layer (this is "pre-norm" style, used
  by modern LLMs — it's more stable than original "post-norm").

COMPONENT 4 — RESIDUAL CONNECTIONS:
  Add the input to the output of each sub-layer:  x = x + sublayer(x)
  This lets gradients flow cleanly during training (no vanishing
  gradient problem). Also means each block learns a small refinement
  on top of the previous representation.

Run with: python step04_transformer_block.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(0)


# ─────────────────────────────────────────────────────────────
# COMPONENT 1: Multi-Head Attention
# ─────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention.

    Instead of one big attention computation, we run N_HEADS smaller
    ones in parallel. The input (d_model dimensions) is split evenly
    across heads — each head works on (d_model / n_heads) dimensions.

    Example: d_model=128, n_heads=4 → each head works on 32 dims.
    """

    def __init__(self, d_model: int, n_heads: int, context_length: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model   = d_model
        self.n_heads   = n_heads
        self.head_dim  = d_model // n_heads   # per-head dimension

        # One fused linear for Q, K, V — faster than three separate ones
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # Combines all heads' outputs back into d_model
        self.out_proj  = nn.Linear(d_model, d_model, bias=False)

        # Pre-compute the causal mask and store it as a buffer (not a parameter)
        self.mask: torch.Tensor
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # batch, time (seq len), channels (d_model)

        # 1. Project input to Q, K, V all at once
        qkv = self.qkv_proj(x)                           # (B, T, 3*C)
        Q, K, V = qkv.split(self.d_model, dim=2)         # each: (B, T, C)

        # 2. Reshape so each head is processed independently
        #    (B, T, C) → (B, T, n_heads, head_dim) → (B, n_heads, T, head_dim)
        def reshape_for_heads(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        Q = reshape_for_heads(Q)   # (B, n_heads, T, head_dim)
        K = reshape_for_heads(K)
        V = reshape_for_heads(V)

        # 3. Scaled dot-product attention for ALL heads simultaneously
        scale  = math.sqrt(self.head_dim)
        scores = (Q @ K.transpose(-2, -1)) / scale    # (B, n_heads, T, T)

        # 4. Apply causal mask
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))

        # 5. Softmax → weighted sum
        weights = F.softmax(scores, dim=-1)            # (B, n_heads, T, T)
        out     = weights @ V                          # (B, n_heads, T, head_dim)

        # 6. Re-assemble all heads: (B, n_heads, T, head_dim) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # 7. Final linear projection
        return self.out_proj(out)                      # (B, T, d_model)


# ─────────────────────────────────────────────────────────────
# COMPONENT 2: Feed-Forward Network
# ─────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Position-wise two-layer MLP.

    Applied IDENTICALLY to each token position (no cross-token communication).
    Structure: d_model → 4*d_model → d_model

    GELU activation: a smooth version of ReLU used in GPT-2 and beyond.
    It lets some negative values through (unlike ReLU which zeros them all),
    which can help gradient flow.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),   # expand
            nn.GELU(),                          # non-linearity
            nn.Linear(4 * d_model, d_model),   # contract
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────
# FULL TRANSFORMER BLOCK
# ─────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    One complete Transformer block.

    Forward pass:
        x = x + Attention( LayerNorm(x) )    ← attention + residual
        x = x + FFN( LayerNorm(x) )           ← FFN + residual
    """

    def __init__(self, d_model: int, n_heads: int, context_length: int):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, context_length)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = FeedForward(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention sub-layer (pre-norm + residual)
        x = x + self.attn(self.ln1(x))
        # FFN sub-layer (pre-norm + residual)
        x = x + self.ffn(self.ln2(x))
        return x


# ─────────────────────────────────────────────────────────────
# DEMONSTRATION
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    D_MODEL        = 64
    N_HEADS        = 4
    CONTEXT_LENGTH = 32
    BATCH_SIZE     = 2
    SEQ_LEN        = 16

    print("=" * 60)
    print("Transformer Block — Architecture & Parameter Count")
    print("=" * 60)

    block = TransformerBlock(D_MODEL, N_HEADS, CONTEXT_LENGTH)

    print(f"\nConfiguration:")
    print(f"  d_model        = {D_MODEL}")
    print(f"  n_heads        = {N_HEADS}   (each head works on {D_MODEL // N_HEADS} dims)")
    print(f"  context_length = {CONTEXT_LENGTH}")
    print(f"  FFN inner dim  = {4 * D_MODEL}")

    print(f"\nParameter breakdown:")
    total = 0
    for name, module in block.named_children():
        n = sum(p.numel() for p in module.parameters())
        total += n
        print(f"  {name:8s}  →  {n:,} parameters")
    print(f"  {'TOTAL':8s}  →  {total:,} parameters")

    # Run a forward pass
    x   = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    out = block(x)

    print(f"\nForward pass:")
    print(f"  Input shape:  {x.shape}   (batch, seq_len, d_model)")
    print(f"  Output shape: {out.shape}   (same!)")

    print("""
The output shape is IDENTICAL to the input shape.
This is critical — it means we can stack these blocks:

    Input → Block 1 → Block 2 → Block 3 → ... → Block N → Output

Each block refines the representations a little more.
Real LLM depths:
  GPT-2 small : 12 blocks   (117M params total)
  GPT-3       : 96 blocks   (175B params total)
  Our TinyGPT : 4  blocks   (~1M params total)
""")

    print("=" * 60)
    print("NEXT STEP: python step05_full_gpt_model.py")
    print("=" * 60)
