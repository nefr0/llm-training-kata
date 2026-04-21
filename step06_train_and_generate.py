"""
STEP 6: TRAINING & GENERATION — The Full Pipeline
===================================================
This script trains our TinyGPT from scratch on Shakespeare text.
After training, it generates new text in Shakespeare's style.

WHAT TRAINING DOES:
────────────────────
Training is just a loop of:
  1. Feed a batch of token sequences into the model
  2. Model predicts the next token at EVERY position
  3. Compare predictions to ground truth (cross-entropy loss)
  4. Compute gradients (backpropagation)
  5. Nudge weights in the direction that reduces the loss (AdamW)
  6. Repeat thousands of times

THE OPTIMIZER — AdamW:
───────────────────────
AdamW (Adam with decoupled Weight decay) is the standard optimizer
for LLMs. It adapts the learning rate for each parameter individually,
which makes training much more stable than plain SGD.
  • lr (learning_rate): How large each weight update is. Too high =
    unstable training. Too low = too slow. 3e-4 is a safe default.
  • weight_decay: Regularization — gently pushes weights toward 0
    to prevent overfitting on the training data.

OVERFITTING:
────────────
If train loss keeps dropping but val (validation) loss stops
improving or rises, the model is "memorizing" the training data
rather than learning generalizable patterns.
We watch both losses to detect this.

EXPECTED RESULTS after 3000 steps (~5-10 min on CPU):
  Train loss: ~1.3–1.5
  Val loss:   ~1.5–1.7
  Generated text: grammatically plausible, Shakespeare-flavored

Run with: python step06_train_and_generate.py
"""

import os
import math
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

# ═══════════════════════════════════════════════════════════════
# SECTION 1 — HYPERPARAMETERS
# Adjust these to experiment. Larger values = better model but
# slower training.
# ═══════════════════════════════════════════════════════════════

# Model architecture
D_MODEL        = 128   # Embedding dimension
N_HEADS        = 4     # Attention heads per block
N_LAYERS       = 4     # Number of transformer blocks
CONTEXT_LENGTH = 128   # Tokens the model sees at once

# Training
BATCH_SIZE     = 32    # Sequences per training step
LEARNING_RATE  = 3e-4  # AdamW learning rate
WEIGHT_DECAY   = 0.01  # AdamW weight decay
MAX_STEPS      = 3000  # Total training iterations
EVAL_INTERVAL  = 300   # Print progress every N steps
EVAL_STEPS     = 50    # Batches to average when evaluating

# Generation
GEN_TOKENS     = 400   # Tokens to generate at the end
TEMPERATURE    = 0.8   # Sampling temperature (0.8 = fairly focused)
TOP_K          = 40    # Top-k sampling

CHECKPOINT     = "tinygpt_checkpoint.pth"

# ═══════════════════════════════════════════════════════════════
# SECTION 2 — MODEL (copied from step05 for self-containment)
# ═══════════════════════════════════════════════════════════════

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.d_model  = d_model
        self.n_heads  = n_heads
        # Each head works on a slice of the full embedding dimension.
        # e.g. d_model=128, n_heads=4 → head_dim=32 per head
        self.head_dim = d_model // n_heads

        # One fused projection computes Q, K, V simultaneously — faster
        # than three separate nn.Linear layers.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)

        # After all heads are concatenated back together, project to d_model.
        self.out_proj  = nn.Linear(d_model, d_model,     bias=False)

        # Causal mask: upper triangle is True (blocked), lower is False (allowed).
        # Stored as a buffer — moves to GPU automatically, not a learned parameter.
        self.mask: torch.Tensor
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape   # batch size, sequence length, d_model

        # Project input to Q, K, V all at once, then split into three equal parts.
        Q, K, V = self.qkv_proj(x).split(self.d_model, dim=2)

        # Reshape from (B, T, d_model) → (B, n_heads, T, head_dim)
        # so each head can attend independently in parallel.
        def rh(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        Q, K, V = rh(Q), rh(K), rh(V)

        # Scaled dot-product attention: score[i,j] = Q[i]·K[j] / sqrt(head_dim)
        # Dividing by sqrt(head_dim) prevents scores from growing too large,
        # which would push softmax into saturation and kill gradients.
        s = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask: set future positions to -inf so softmax → 0.
        # [:T, :T] slices the mask down to the actual sequence length T.
        s = s.masked_fill(self.mask[:T, :T], float('-inf'))

        # softmax converts scores to probabilities, then weighted-sum the values.
        out = F.softmax(s, dim=-1) @ V

        # Re-assemble heads: (B, n_heads, T, head_dim) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Final linear mixes information across heads.
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # Two-layer MLP applied independently to each token position.
        # Expand to 4×d_model then contract back — standard Transformer ratio.
        # GELU is a smooth non-linearity that avoids "dead neuron" problems of ReLU.
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),   # expand: d_model → 4*d_model
            nn.GELU(),                          # smooth non-linearity
            nn.Linear(4 * d_model, d_model),   # contract: 4*d_model → d_model
        )

    def forward(self, x):
        # x shape: (B, T, d_model) — each token processed independently
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        # LayerNorm normalises activations before each sub-layer (pre-norm style).
        # This is more stable than applying norm AFTER (post-norm, original paper).
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, context_length)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = FeedForward(d_model)

    def forward(self, x):
        # Residual connection pattern: x = x + sublayer(norm(x))
        # The "+ x" (skip connection) lets gradients flow directly backwards
        # without passing through the attention/FFN layers — prevents vanishing gradients.

        # 1. Attention sub-layer: tokens communicate with each other
        x = x + self.attn(self.ln1(x))

        # 2. FFN sub-layer: each token "thinks" independently
        x = x + self.ffn(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, context_length):
        super().__init__()
        self.context_length = context_length

        # Token embedding: maps each integer token ID to a d_model-dimensional vector.
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional embedding: maps each position (0, 1, 2, ...) to a vector,
        # so the model knows WHERE each token is in the sequence.
        self.pos_embedding   = nn.Embedding(context_length, d_model)

        # Stack n_layers Transformer blocks — this is the bulk of the model.
        # nn.Sequential chains them: output of block i → input of block i+1.
        self.blocks   = nn.Sequential(
            *[TransformerBlock(d_model, n_heads, context_length) for _ in range(n_layers)]
        )

        # Final LayerNorm before the output projection.
        self.ln_final = nn.LayerNorm(d_model)

        # Language model head: projects d_model → vocab_size to get one score
        # per vocabulary token. The highest score = most likely next token.
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share weights between token_embedding and lm_head.
        # Intuition: the same vector space used to understand input tokens
        # is reused to predict output tokens. Halves parameters + improves quality.
        self.lm_head.weight = self.token_embedding.weight

        # Initialise all weights with small random values (std=0.02).
        # Large initial weights cause unstable training.
        self.apply(self._init_weights)

    def _init_weights(self, m):
        # Small normal distribution for Linear and Embedding weights.
        # Biases start at zero (no initial preference for any direction).
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, token_ids, targets=None):
        B, T = token_ids.shape   # batch size, sequence length

        # Build position indices [0, 1, 2, ..., T-1] on the same device as input.
        # device= ensures this works on both CPU and GPU without manual moves.
        pos  = torch.arange(T, device=token_ids.device)

        # Combine token meaning (what) + position (where) into one vector per token.
        x    = self.token_embedding(token_ids) + self.pos_embedding(pos)

        # Pass through all Transformer blocks.
        x    = self.blocks(x)

        # Normalise before the output head.
        x    = self.ln_final(x)

        # Project to vocabulary: (B, T, d_model) → (B, T, vocab_size)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Cross-entropy loss: measures how surprised the model is at the
            # correct next token. Flatten (B, T) into one dimension since
            # cross_entropy expects shape (N, vocab_size) and (N,).
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()   # no gradient tracking needed — we are not learning here
    def generate(self, token_ids, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()   # disable dropout / batch norm training behaviour
        for _ in range(max_new_tokens):
            # If the sequence is longer than our context window, trim from the left.
            ctx    = token_ids[:, -self.context_length:]

            # Forward pass — only the LAST position's logits matter for next token.
            logits, _ = self(ctx)
            logits = logits[:, -1, :]   # shape: (1, vocab_size)

            # Temperature scaling: divide logits before softmax.
            # Low temp (< 1.0) → sharper, more predictable output.
            # High temp (> 1.0) → flatter, more random/creative output.
            logits = logits / temperature

            # Top-k filtering: set all logits below the k-th highest to -inf.
            # This stops the model from ever sampling very unlikely tokens.
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Convert logits to probabilities, then sample one token.
            probs = F.softmax(logits, dim=-1)
            nxt   = torch.multinomial(probs, num_samples=1)   # shape: (1, 1)

            # Append the new token and loop.
            token_ids = torch.cat([token_ids, nxt], dim=1)

        return token_ids


# ═══════════════════════════════════════════════════════════════
# SECTION 3 — DATA LOADING & TOKENIZATION
# ═══════════════════════════════════════════════════════════════

def load_text() -> str:
    """Download the tiny Shakespeare dataset (~1 MB) if not present."""
    path = os.path.join("data", "tiny_shakespeare.txt")
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(path):
        url = (
            "https://raw.githubusercontent.com/karpathy/char-rnn/"
            "master/data/tinyshakespeare/input.txt"
        )
        print(f"  Downloading dataset from GitHub... ", end="", flush=True)
        try:
            urllib.request.urlretrieve(url, path)
            print("done!")
        except Exception as exc:
            print(f"\n  Download failed ({exc}). Using a built-in sample.")
            # Fallback: a tiny excerpt repeated many times
            excerpt = (
                "HAMLET: To be, or not to be, that is the question:\n"
                "Whether 'tis nobler in the mind to suffer\n"
                "The slings and arrows of outrageous fortune,\n"
                "Or to take arms against a sea of troubles\n"
                "And by opposing end them.\n\n"
                "OPHELIA: O, what a noble mind is here o'erthrown!\n"
                "The courtier's, soldier's, scholar's, eye, tongue, sword;\n"
                "The expectancy and rose of the fair state,\n"
                "The glass of fashion and the mould of form,\n"
                "The observed of all observers, quite, quite down!\n\n"
            ) * 500
            with open(path, "w", encoding="utf-8") as f:
                f.write(excerpt)

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_tokenizer(text: str):
    """Character-level tokenizer: returns encode fn, decode fn, vocab_size."""
    # Collect every unique character in the dataset and sort them.
    # This gives a stable, deterministic vocabulary.
    chars       = sorted(set(text))
    vocab_size  = len(chars)

    # Two lookup dictionaries:
    #   c2i: character → integer   (used when encoding text for the model)
    #   i2c: integer → character   (used when decoding model output back to text)
    c2i         = {ch: i for i, ch in enumerate(chars)}
    i2c         = {i: ch for i, ch in enumerate(chars)}

    encode      = lambda s: [c2i[c] for c in s]
    decode      = lambda ids: "".join(i2c[i] for i in ids)
    return encode, decode, vocab_size, c2i, i2c


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: str,
):
    """
    Sample a random mini-batch of (input, target) pairs.

    For every sampled start index i:
      x = data[i   : i+context_length]    (the input)
      y = data[i+1 : i+context_length+1]  (the target — shifted by 1)

    At each position j in x, y[j] is the correct next token.
    """
    # Pick `batch_size` random start positions in the dataset.
    # Subtract context_length so we never run off the end.
    ix = torch.randint(len(data) - context_length, (batch_size,))

    # x: the input tokens.   y: the same window shifted right by 1.
    # At every position j, y[j] is the correct next token after x[j].
    # Example for context_length=4, starting at i=10:
    #   x = [data[10], data[11], data[12], data[13]]
    #   y = [data[11], data[12], data[13], data[14]]
    x  = torch.stack([data[i:     i + context_length    ] for i in ix])
    y  = torch.stack([data[i + 1: i + context_length + 1] for i in ix])

    # Move tensors to GPU if available — training is faster there.
    return x.to(device), y.to(device)


# ═══════════════════════════════════════════════════════════════
# SECTION 4 — EVALUATION
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()   # no gradients needed — we are just measuring, not learning
def estimate_loss(model, train_data, val_data, device):
    """Average loss over EVAL_STEPS batches for both splits."""
    # model.eval() disables behaviours only needed during training
    # (e.g. dropout). We want a clean measurement.
    model.eval()
    results = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        # Average over EVAL_STEPS batches for a stable estimate.
        # A single batch is too noisy (high variance) to trust.
        losses = torch.zeros(EVAL_STEPS)
        for k in range(EVAL_STEPS):
            x, y = get_batch(data, BATCH_SIZE, CONTEXT_LENGTH, device)
            _, loss = model(x, y)
            # .item() extracts the Python float from the 0-dimensional tensor.
            losses[k] = loss.item()
        results[name] = losses.mean().item()
    # Switch back to training mode before returning.
    model.train()
    return results


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    # ── Device ────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 64)
    print("TinyGPT Training")
    print("=" * 64)
    print(f"\nDevice: {device}")
    if device == "cpu":
        print("(CPU training — expect ~5-10 minutes for 3000 steps)")

    # ── Data ──────────────────────────────────────────────
    print("\n[1/4] Loading data...")
    text = load_text()
    encode, decode, vocab_size, c2i, i2c = build_tokenizer(text)

    print(f"  Dataset size : {len(text):,} characters")
    print(f"  Vocabulary   : {vocab_size} unique characters")

    # Encode the entire text as a flat tensor of integer token IDs.
    # dtype=torch.long is required — embedding layers expect 64-bit integers.
    data   = torch.tensor(encode(text), dtype=torch.long)

    # Split: 90% training, 10% validation.
    # The model NEVER sees validation data during training — it's used only
    # to check whether the model generalises or is just memorising.
    split  = int(0.9 * len(data))
    t_data = data[:split]   # training split
    v_data = data[split:]   # validation split
    print(f"  Train tokens : {len(t_data):,}")
    print(f"  Val tokens   : {len(v_data):,}")

    # ── Model ─────────────────────────────────────────────
    print("\n[2/4] Building model...")
    # .to(device) moves all model weights to GPU if available.
    # Without this, the model stays on CPU even if CUDA is present.
    model = TinyGPT(vocab_size, D_MODEL, N_HEADS, N_LAYERS, CONTEXT_LENGTH).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters   : {n_params:,}")
    print(f"  Architecture : {N_LAYERS} blocks × {N_HEADS} heads × d_model={D_MODEL}")

    # ── Optimizer ─────────────────────────────────────────
    # AdamW adapts the learning rate per parameter and adds weight decay
    # (a gentle regulariser that pushes weights toward 0 to prevent overfitting).
    # model.parameters() returns every learnable tensor in the model.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ── Training loop ─────────────────────────────────────
    print(f"\n[3/4] Training for {MAX_STEPS:,} steps...")
    print(f"  (Evaluating every {EVAL_INTERVAL} steps)\n")
    print(f"  {'Step':>6}  {'Train Loss':>10}  {'Val Loss':>10}  {'Time':>8}")
    print(f"  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*8}")

    t0 = time.time()
    model.train()

    for step in range(MAX_STEPS + 1):

        # Periodic evaluation
        if step % EVAL_INTERVAL == 0:
            losses  = estimate_loss(model, t_data, v_data, device)
            elapsed = time.time() - t0
            print(
                f"  {step:6d}  {losses['train']:10.4f}  {losses['val']:10.4f}"
                f"  {elapsed:7.1f}s"
            )
            model.train()

        if step == MAX_STEPS:
            break

        # ── One training step ──────────────────────────────────────────────────
        # The entire learning process is these four lines, repeated MAX_STEPS times:

        # 1. Sample a random mini-batch of (input, target) token sequences.
        x, y = get_batch(t_data, BATCH_SIZE, CONTEXT_LENGTH, device)

        # 2. FORWARD PASS — run the model, get predictions and loss.
        #    loss measures how wrong the model was (cross-entropy).
        _, loss = model(x, y)

        # 3. BACKWARD PASS — compute gradients via backpropagation.
        #    zero_grad() clears gradients from the previous step first;
        #    set_to_none=True is slightly faster than zeroing them.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()   # fills .grad on every parameter tensor

        # Gradient clipping: if any gradient is very large (exploding gradients),
        # scale the whole gradient vector down so its norm ≤ 1.0.
        # This prevents rare but catastrophic weight updates.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 4. WEIGHT UPDATE — AdamW nudges every weight in the direction
        #    that reduces the loss, by an amount proportional to lr.
        optimizer.step()

    total_time = time.time() - t0
    print(f"\n  Training finished in {total_time:.1f}s")

    # ── Generate text ─────────────────────────────────────
    print(f"\n[4/4] Generating {GEN_TOKENS} tokens...")
    print("-" * 64)

    # Begin with a newline (token 0 in Shakespeare charset is usually '\n')
    start_char  = "\n"
    start_token = torch.tensor([[c2i.get(start_char, 0)]], dtype=torch.long, device=device)

    generated    = model.generate(start_token, GEN_TOKENS, TEMPERATURE, TOP_K)
    output_text  = decode(generated[0].tolist())

    print(output_text)
    print("-" * 64)

    # ── Save checkpoint ───────────────────────────────────
    # Save everything needed to reload and use the model later:
    #   model_state_dict — all learned weights
    #   config           — architecture settings (needed to reconstruct the model)
    #   c2i / i2c        — the tokenizer mappings (needed to encode/decode text)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size":      vocab_size,
                "d_model":         D_MODEL,
                "n_heads":         N_HEADS,
                "n_layers":        N_LAYERS,
                "context_length":  CONTEXT_LENGTH,
            },
            "c2i": c2i,
            "i2c": i2c,
        },
        CHECKPOINT,
    )
    print(f"\nModel saved → {CHECKPOINT}")
    print("To generate more text: python step07_generate.py")
    print("=" * 64)


if __name__ == "__main__":
    main()
