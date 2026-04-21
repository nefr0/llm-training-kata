"""
STEP 5: THE COMPLETE GPT MODEL
===============================
We now assemble all the pieces into a full GPT-style model.

FULL ARCHITECTURE:
──────────────────
  token IDs  (batch × seq_len)
       │
       ▼
  Token Embedding  +  Positional Embedding   → (batch × seq_len × d_model)
       │
       ▼
  Transformer Block 1
       │
       ▼
  Transformer Block 2
       │
       ▼
       ...  (n_layers blocks total)
       │
       ▼
  Transformer Block N
       │
       ▼
  LayerNorm   (final normalization)
       │
       ▼
  Linear layer   d_model → vocab_size   ("LM head")
       │
       ▼
  Logits  (batch × seq_len × vocab_size)
       │
       ▼
  Cross-entropy loss  (during training)
  OR
  Softmax → sample next token  (during generation)

KEY DETAILS:
────────────
• WEIGHT TYING: The token embedding matrix and the LM head
  share the same weights. This halves parameters and actually
  IMPROVES performance (the model uses the same space to
  understand tokens as inputs and to predict them as outputs).

• LOGITS: The LM head outputs one score (logit) per vocabulary
  token. A higher logit means the model thinks that token is
  more likely to come next. These are NOT probabilities yet.
  Applying softmax converts them to probabilities.

• LOSS: Cross-entropy loss measures how surprised the model is
  at the correct answer. If the model is very confident and
  correct, loss ≈ 0. If it's confident but wrong, loss is large.
  The theoretical minimum for a random model is ln(vocab_size).

Run with: python step05_full_gpt_model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# Sub-modules (same as step04, reproduced for self-containment)
# ─────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.d_model  = d_model
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj  = nn.Linear(d_model, d_model, bias=False)
        self.mask: torch.Tensor
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        Q, K, V = self.qkv_proj(x).split(self.d_model, dim=2)
        def rh(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        Q, K, V = rh(Q), rh(K), rh(V)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
        out = F.softmax(scores, dim=-1) @ V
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


# ─────────────────────────────────────────────────────────────
# THE COMPLETE GPT MODEL
# ─────────────────────────────────────────────────────────────

class TinyGPT(nn.Module):
    """
    A complete GPT-style causal language model.

    Architecturally identical to GPT-2, just much smaller.

    Args:
        vocab_size     : Number of unique tokens in the vocabulary
        d_model        : Embedding dimension (width of the model)
        n_heads        : Number of attention heads per block
        n_layers       : Number of stacked transformer blocks (depth)
        context_length : Maximum sequence length the model can handle
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        context_length: int,
    ):
        super().__init__()
        self.context_length = context_length

        # ── Input ──────────────────────────────────────────
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding   = nn.Embedding(context_length, d_model)

        # ── Core ───────────────────────────────────────────
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, n_heads, context_length)
              for _ in range(n_layers)]
        )

        # ── Output ─────────────────────────────────────────
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: token embedding and lm_head share the same matrix.
        # The intuition: if token 42 has embedding vector v,
        # we want the model to output token 42 when the hidden state ≈ v.
        # Sharing weights enforces this relationship.
        self.lm_head.weight = self.token_embedding.weight

        # ── Initialization ─────────────────────────────────
        # Small normal distribution for weights — prevents large initial
        # activations that would cause unstable training.
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ):
        """
        Forward pass through the full model.

        Args:
            token_ids : Integer token IDs, shape (batch, seq_len)
            targets   : Target token IDs for loss, shape (batch, seq_len)
                        If provided, the model computes cross-entropy loss.
                        During generation, targets are None.

        Returns:
            logits : Raw scores, shape (batch, seq_len, vocab_size)
            loss   : Scalar cross-entropy loss, or None if no targets given
        """
        B, T = token_ids.shape
        assert T <= self.context_length, (
            f"Sequence length {T} > context_length {self.context_length}"
        )

        # Build position indices [0, 1, 2, ..., T-1]
        positions = torch.arange(T, device=token_ids.device)

        # Embed tokens and positions, then sum them
        x = self.token_embedding(token_ids) + self.pos_embedding(positions)
        # x shape: (B, T, d_model)

        # Pass through all transformer blocks
        x = self.blocks(x)          # (B, T, d_model)

        # Final normalisation + project to vocabulary
        x      = self.ln_final(x)   # (B, T, d_model)
        logits = self.lm_head(x)    # (B, T, vocab_size)

        # Compute loss if we have targets
        loss = None
        if targets is not None:
            # Cross-entropy expects 2D inputs: (N, C) and 1D targets: (N,)
            # So flatten batch and time dimensions together
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),   # (B*T, vocab_size)
                targets.view(-1),                    # (B*T,)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 40,
    ) -> torch.Tensor:
        """
        Autoregressively generate new tokens.

        Algorithm (repeated max_new_tokens times):
          1. Feed current token sequence through the model
          2. Take the LAST position's logits (prediction for next token)
          3. Apply temperature and top-k filtering
          4. Sample one token from the resulting distribution
          5. Append it and repeat

        Args:
            token_ids      : Starting context, shape (1, seq_len)
            max_new_tokens : How many tokens to generate
            temperature    : > 1 = more random, < 1 = more focused/repetitive
            top_k          : Only sample from the top-k most probable tokens
                             Set to None to sample from the full vocabulary

        Returns:
            token_ids : Original + generated tokens, shape (1, seq_len + max_new_tokens)
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Trim to context window if the sequence is already long
            context = token_ids[:, -self.context_length:]

            logits, _ = self(context)
            logits = logits[:, -1, :]   # We only care about the last position

            # Temperature scaling: divide logits before softmax
            # low T → sharper distribution → more predictable text
            # high T → flatter distribution → more creative/random text
            logits = logits / temperature

            # Top-k filtering: set all but the top-k logits to -inf
            # helps avoid sampling very unlikely (often nonsensical) tokens
            if top_k is not None:
                topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                threshold = topk_vals[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < threshold, float('-inf'))

            probs      = F.softmax(logits, dim=-1)         # (1, vocab_size)
            next_token = torch.multinomial(probs, num_samples=1)   # (1, 1)
            token_ids  = torch.cat([token_ids, next_token], dim=1)

        return token_ids


# ─────────────────────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Config (small but real) ───────────────────────────
    VOCAB_SIZE      = 65    # ~65 unique ASCII chars in Shakespeare
    D_MODEL         = 128
    N_HEADS         = 4
    N_LAYERS        = 4
    CONTEXT_LENGTH  = 64

    print("=" * 64)
    print("TinyGPT — Full Model")
    print("=" * 64)

    model = TinyGPT(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, CONTEXT_LENGTH)

    # Parameter count
    total = sum(p.numel() for p in model.parameters())
    print(f"\nModel configuration:")
    print(f"  vocab_size     = {VOCAB_SIZE}")
    print(f"  d_model        = {D_MODEL}    (embedding dimension)")
    print(f"  n_heads        = {N_HEADS}     (attention heads per block)")
    print(f"  n_layers       = {N_LAYERS}     (transformer blocks)")
    print(f"  context_length = {CONTEXT_LENGTH}    (max sequence length)")
    print(f"\nTotal trainable parameters: {total:,}")

    print(f"\nComparison:")
    print(f"  GPT-2 small :   117,000,000 parameters")
    print(f"  GPT-3       : 175,000,000,000 parameters")
    print(f"  Our TinyGPT :       {total:,} parameters")
    print(f"  (architecturally identical, just scaled down!)")

    # ── Forward pass ─────────────────────────────────────
    B, T = 4, 32
    dummy_tokens  = torch.randint(0, VOCAB_SIZE, (B, T))
    dummy_targets = torch.randint(0, VOCAB_SIZE, (B, T))

    logits, loss = model(dummy_tokens, dummy_targets)

    print(f"\nForward pass (batch={B}, seq_len={T}):")
    print(f"  Input shape:  {dummy_tokens.shape}")
    print(f"  Logits shape: {logits.shape}  ← one score per vocab token")
    print(f"  Loss:         {loss.item():.4f}")

    baseline = math.log(VOCAB_SIZE)
    print(f"\n  Random baseline loss: ln({VOCAB_SIZE}) = {baseline:.4f}")
    print(f"  {'✓ Makes sense!' if abs(loss.item() - baseline) < 0.5 else '✗ Unexpected'}")

    print(f"""
  The initial loss is close to ln(vocab_size) because:
  - The model starts with random weights
  - It's roughly equally likely to predict any of the {VOCAB_SIZE} tokens
  - A perfectly random model has loss = ln({VOCAB_SIZE}) = {baseline:.2f}
  - Training will push this loss DOWN toward 0
""")

    # ── Generation (before training — random output) ─────
    print("Generation test (untrained — output is random noise):")
    start = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(start, max_new_tokens=30, temperature=1.0)
    print(f"  Generated token IDs: {generated[0].tolist()}")
    print(f"  (After training, these will be real text!)")

    print("\n" + "=" * 64)
    print("NEXT STEP: python step06_train_and_generate.py")
    print("(This trains the model and generates Shakespeare-like text!)")
    print("=" * 64)
