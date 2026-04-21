"""
STEP 2: EMBEDDINGS — From Integers to Meaningful Vectors
=========================================================
After tokenization we have integers like [7, 4, 11, 11, 14].
But these integers carry no meaning about the tokens themselves.

Is token 5 similar to token 6? Is token 100 closer to token 99 or
token 50? Raw integers tell us nothing.

SOLUTION: Map each token integer to a vector of floating-point numbers.
          These vectors are called EMBEDDINGS.

WHY VECTORS?
────────────
A vector lets us encode relationships. After training:
  • "king" and "queen" will have similar vectors
  • "cat" and "dog" will have similar vectors
  • "cat" and "democracy" will have very different vectors

The famous example:
  vector("king") - vector("man") + vector("woman") ≈ vector("queen")

The model LEARNS the best vectors during training. We just provide
a random starting point (a lookup table) and the training process
adjusts them.

WE ALSO NEED POSITION:
───────────────────────
Attention (next step) is order-agnostic: "dog bites man" and
"man bites dog" would look identical to the model!

Solution: add a POSITIONAL EMBEDDING to each token — a learned
vector that encodes WHERE the token is in the sequence (position
0, 1, 2, ...).

Run with: python step02_embeddings.py
"""

import torch
import torch.nn as nn

# ─────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────
VOCAB_SIZE      = 27   # 26 letters + space (tiny toy vocabulary)
D_MODEL         = 8    # Size of each embedding vector (tiny for demo; real models use 768–12288)
CONTEXT_LENGTH  = 16   # Maximum sequence length

print("=" * 58)
print("PART 1: Token Embeddings (the lookup table)")
print("=" * 58)

# nn.Embedding is a matrix of shape (VOCAB_SIZE × D_MODEL).
# Given an integer i, it returns row i of that matrix.
# These rows start random and are updated during training.
token_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)

print(f"""
nn.Embedding creates a trainable lookup table:
  Shape: ({VOCAB_SIZE} tokens  ×  {D_MODEL} dimensions)
  = {VOCAB_SIZE * D_MODEL} numbers total, all learned during training.

Given token ID  →  returns a {D_MODEL}-dimensional vector.
""")
print(f"Embedding table shape: {token_emb.weight.shape}")

# Look up embeddings for a tiny sequence: [0, 3, 1, 5]  ("a d b f")
sample_ids = torch.tensor([0, 3, 1, 5])
embeddings = token_emb(sample_ids)

print(f"\nToken IDs:         {sample_ids.tolist()}")
print(f"Embeddings shape:  {embeddings.shape}   (4 tokens × {D_MODEL} dims)")
print(f"\nToken 0 vector:  {embeddings[0].detach().numpy().round(3)}")
print(f"Token 3 vector:  {embeddings[1].detach().numpy().round(3)}")
print("(These are random right now — they become meaningful after training)")


print("\n" + "=" * 58)
print("PART 2: Positional Embeddings")
print("=" * 58)

pos_emb = nn.Embedding(CONTEXT_LENGTH, D_MODEL)

print(f"""
Positional embeddings are another lookup table:
  Shape: ({CONTEXT_LENGTH} positions  ×  {D_MODEL} dimensions)

Position 0 gets a learned vector, position 1 gets a different
learned vector, etc.

This gives the model a way to know WHERE each token is.
""")

# For a sequence of 4 tokens, positions are [0, 1, 2, 3]
T = 4
positions = torch.arange(T)          # tensor([0, 1, 2, 3])
pos_vectors = pos_emb(positions)

print(f"Positions:               {positions.tolist()}")
print(f"Positional embeds shape: {pos_vectors.shape}   ({T} positions × {D_MODEL} dims)")
print(f"\nPosition 0 vector: {pos_vectors[0].detach().numpy().round(3)}")
print(f"Position 1 vector: {pos_vectors[1].detach().numpy().round(3)}")
print("(Note: each position has a DIFFERENT vector)")


print("\n" + "=" * 58)
print("PART 3: Combining Token + Positional Embeddings")
print("=" * 58)

# The final embedding is a simple SUM of token + positional embedding.
# Both have the same shape (T × D_MODEL), so we can add them directly.
tok_vecs = token_emb(sample_ids)   # shape: (4, 8)
pos_vecs = pos_emb(positions)      # shape: (4, 8)

final = tok_vecs + pos_vecs        # shape: (4, 8)

print(f"""
Token embedding shape:      {tok_vecs.shape}
Positional embedding shape: {pos_vecs.shape}
Sum (final input) shape:    {final.shape}

Each token now has ONE vector that encodes BOTH:
  1. WHAT the token is  (token embedding)
  2. WHERE it appears   (positional embedding)
""")

print("Token 0 (what):     ", tok_vecs[0].detach().numpy().round(3))
print("Position 0 (where): ", pos_vecs[0].detach().numpy().round(3))
print("Sum (combined):     ", final[0].detach().numpy().round(3))


print("\n" + "=" * 58)
print("PART 4: A Batched Real-World Example")
print("=" * 58)
print("""
In training, we process many sequences at once (a "batch").
Shapes become: (BATCH_SIZE × SEQ_LEN × D_MODEL).
""")

BATCH_SIZE = 4
SEQ_LEN    = 8
D_MODEL_REAL = 32   # slightly larger to be realistic

tok_emb_real = nn.Embedding(VOCAB_SIZE, D_MODEL_REAL)
pos_emb_real = nn.Embedding(CONTEXT_LENGTH, D_MODEL_REAL)

# Simulate a batch of token ID sequences
batch_tokens = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))

# Get embeddings
tok_part = tok_emb_real(batch_tokens)               # (B, T, D)
pos_part = pos_emb_real(torch.arange(SEQ_LEN))      # (T, D)  — broadcast across batch

x = tok_part + pos_part                             # (B, T, D)

print(f"batch_tokens shape: {batch_tokens.shape}   ← input integers")
print(f"tok_part shape:     {tok_part.shape}  ← token embeddings")
print(f"pos_part shape:     {pos_part.shape}   ← position embeddings (broadcast)")
print(f"x shape:            {x.shape}  ← ready to feed into the Transformer!")


print("\n" + "=" * 58)
print("SUMMARY")
print("=" * 58)
print("""
  Text         "hello"
     ↓  tokenize
  Integers     [7, 4, 11, 11, 14]
     ↓  token embedding lookup
  Vectors      [[0.1, 0.3, ...], [0.9, -0.2, ...], ...]
     ↓  + positional embeddings
  Final input  vectors that encode WHAT and WHERE each token is
     ↓
  Feed into the Transformer (next step!)
""")
print("NEXT STEP: python step03_self_attention.py")
print("=" * 58)
