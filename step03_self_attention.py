"""
STEP 3: SELF-ATTENTION — How Tokens "Talk" to Each Other
=========================================================
This is THE most important concept in modern LLMs.
Everything else is just plumbing around this idea.

THE PROBLEM ATTENTION SOLVES:
──────────────────────────────
When predicting the next word in "The animal didn't cross the
street because IT was too tired", what does "it" refer to?
"animal" or "street"?

Humans know it's "animal". A model needs a mechanism to connect
"it" to "animal" across a long distance in the sequence.
Self-attention is that mechanism.

THE CORE IDEA:
──────────────
Each token gets to "look at" all previous tokens and decide
HOW MUCH to borrow from each one's information.

This is done using three learned vectors per token:
  Q (Query)  — "What am I looking for?"
  K (Key)    — "What kind of information do I contain?"
  V (Value)  — "What information do I actually pass along?"

ANALOGY: A search engine
  Q = your search query
  K = the title/tags of each web page
  V = the actual content of each web page
  Attention score = relevance of each page to your query

THE FORMULA:
────────────
  Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V

Step by step:
  1. Q · Kᵀ     → raw "relevance" score for every pair of tokens
  2. / √d_k     → scale down to prevent vanishing gradients
  3. softmax()  → convert scores to probabilities (sum to 1)
  4. · V        → weighted average of value vectors

Run with: python step03_self_attention.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

torch.manual_seed(42)  # For reproducible output

D_MODEL  = 8   # Embedding dimension
HEAD_DIM = 8   # Dimension of Q, K, V (same as D_MODEL for single-head)
SEQ_LEN  = 6   # "the cat sat on the mat"

# A fake input: 6 token embeddings, each 8-dimensional
x = torch.randn(SEQ_LEN, D_MODEL)
TOKENS = ["the", "cat", "sat", "on", "the", "mat"]

print("=" * 62)
print("PART 1: Computing Q, K, V")
print("=" * 62)
print("""
We have three learned weight matrices (Wq, Wk, Wv).
We multiply our input embeddings by each matrix to get Q, K, V.

Think of these as three different "lenses" on the same data:
  x @ Wq  →  Q   ("What am I looking for?")
  x @ Wk  →  K   ("What am I about?")
  x @ Wv  →  V   ("What info do I share?")
""")

Wq = nn.Linear(D_MODEL, HEAD_DIM, bias=False)
Wk = nn.Linear(D_MODEL, HEAD_DIM, bias=False)
Wv = nn.Linear(D_MODEL, HEAD_DIM, bias=False)

Q = Wq(x)   # shape: (SEQ_LEN, HEAD_DIM)
K = Wk(x)   # shape: (SEQ_LEN, HEAD_DIM)
V = Wv(x)   # shape: (SEQ_LEN, HEAD_DIM)

print(f"Input x shape: {x.shape}  ({SEQ_LEN} tokens, each {D_MODEL}-dim)")
print(f"Q shape:       {Q.shape}  ← queries")
print(f"K shape:       {K.shape}  ← keys")
print(f"V shape:       {V.shape}  ← values")


print("\n" + "=" * 62)
print("PART 2: Computing Attention Scores  (Q · Kᵀ)")
print("=" * 62)
print("""
For every pair of tokens (i, j), we compute:
    score[i][j] = Q[i] · K[j]
    (dot product = similarity measure)

A high score means token i should "pay attention to" token j.
""")

raw_scores = Q @ K.T                     # shape: (SEQ_LEN, SEQ_LEN)
scaled_scores = raw_scores / math.sqrt(HEAD_DIM)

print(f"Raw scores shape: {raw_scores.shape}  (every token vs every token)")
print(f"\nWhy scale by sqrt({HEAD_DIM}) = {math.sqrt(HEAD_DIM):.2f}?")
print("  → Dot products grow large as HEAD_DIM grows.")
print("  → Large values push softmax into saturation (near 0/1 gradients).")
print("  → Scaling keeps them in a reasonable range for training.")


print("\n" + "=" * 62)
print("PART 3: Causal Masking — Can't Look into the Future!")
print("=" * 62)
print("""
For LANGUAGE MODELING, when predicting token at position i,
the model must NOT use information from positions i+1, i+2, ...
(those tokens don't exist yet at generation time).

We enforce this by setting future scores to -infinity BEFORE softmax.
After softmax, -infinity becomes 0 (completely ignored).

This is called a CAUSAL MASK (or autoregressive mask).
""")

# triu creates the upper triangle (positions above the diagonal)
# diagonal=1 means we keep the diagonal (a token can attend to itself)
mask = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN), diagonal=1).bool()

print("Causal mask (True = BLOCKED, False = allowed):")
print("  Tokens:", TOKENS)
for i, row in enumerate(mask):
    row_str = ["BLOCK" if v else "  OK " for v in row.tolist()]
    print(f"  '{TOKENS[i]:3s}': {row_str}")

print("""
The diagonal and everything BELOW it is allowed (past + present).
Everything ABOVE the diagonal is blocked (future).
""")

masked_scores = scaled_scores.masked_fill(mask, float('-inf'))


print("=" * 62)
print("PART 4: Softmax — Scores to Probabilities")
print("=" * 62)
print("""
softmax converts raw scores into probabilities that sum to 1.
  -infinity → 0.0   (blocked future tokens disappear)
  Large positive score → high probability (strong attention)
  Large negative score → low probability (weak attention)
""")

attention_weights = F.softmax(masked_scores, dim=-1)  # shape: (SEQ_LEN, SEQ_LEN)

print("Attention weights (each row sums to 1.0):")
print(f"  {'':5s}", end="")
for t in TOKENS:
    print(f"  {t:5s}", end="")
print()
for i, row in enumerate(attention_weights):
    vals = [f"{v:5.2f}" if not torch.isnan(v) else " NaN " for v in row.detach()]
    print(f"  {TOKENS[i]:5s}  {'  '.join(vals)}")

print("""
Notice:
  'the'  (row 0) can only attend to itself.
  'cat'  (row 1) can attend to 'the' and 'cat'.
  'mat'  (row 5) can attend to all 6 tokens.
""")


print("=" * 62)
print("PART 5: Weighted Sum of Values")
print("=" * 62)
print("""
Finally, we compute a WEIGHTED AVERAGE of the value vectors,
where the weights are the attention probabilities.

  output[i] = Σ_j  attention_weight[i][j] * V[j]

Token i's new representation is a mix of all previous tokens'
information, weighted by how relevant they are.
""")

output = attention_weights @ V    # shape: (SEQ_LEN, D_MODEL)

print(f"Attention weights: {attention_weights.shape}")
print(f"Values:            {V.shape}")
print(f"Output:            {output.shape}  ← same shape as input!")
print("""
The output has the SAME shape as the input.
Each token has a new, richer representation that incorporates
context from all the tokens it can attend to.
""")


print("=" * 62)
print("BONUS: Complete Self-Attention Function")
print("=" * 62)

def self_attention(x: torch.Tensor, Wq, Wk, Wv, causal: bool = True):
    """
    Single-head self-attention.

    Args:
        x     : Input embeddings, shape (seq_len, d_model)
        Wq/Wk/Wv : Linear projection layers (no bias)
        causal : If True, mask out future positions

    Returns:
        out     : Updated representations, shape (seq_len, d_model)
        weights : Attention weights, shape (seq_len, seq_len)
    """
    T = x.shape[0]

    Q = Wq(x)                               # (T, head_dim)
    K = Wk(x)                               # (T, head_dim)
    V = Wv(x)                               # (T, head_dim)

    scores = (Q @ K.T) / math.sqrt(K.shape[-1])   # (T, T)

    if causal:
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))

    weights = F.softmax(scores, dim=-1)     # (T, T)
    out = weights @ V                       # (T, head_dim)

    return out, weights


out, w = self_attention(x, Wq, Wk, Wv)
print(f"\nInput:  {x.shape}")
print(f"Output: {out.shape}  (same shape — transformed representations)")


print("\n" + "=" * 62)
print("KEY TAKEAWAYS")
print("=" * 62)
print("""
1. Self-attention lets every token update its representation
   by looking at (attending to) everything before it.

2. The Q, K, V weight matrices are LEARNED during training.
   The model figures out what to "look for" and "give".

3. Causal masking ensures the model can't cheat by looking
   at future tokens — critical for text generation.

4. The output has the same shape as the input. This is important:
   we can stack many attention layers on top of each other!

In the next step, we wrap attention in a full Transformer block.
""")
print("NEXT STEP: python step04_transformer_block.py")
print("=" * 62)
