"""
STEP 1: TOKENIZATION — Converting Text to Numbers
===================================================
Before an LLM can process anything, it must convert text into
numbers. Computers only work with numbers, not characters.

This process is called "TOKENIZATION" and the unit of text it
produces is called a "TOKEN".

THREE COMMON STRATEGIES:
─────────────────────────
  1. Character-level  : each character = one token  (simplest!)
     "hello" → [7, 4, 11, 11, 14]

  2. Word-level       : each word = one token
     "hello world" → [302, 5481]

  3. Subword (BPE)    : parts of words = tokens     (used by GPT, BERT...)
     "unhappiness" → ["un", "happiness"] → [1984, 14099]

We use CHARACTER-LEVEL tokenization because it is the easiest to
understand and implement. Real LLMs use subword tokenization but
the concept is the same.

Run with: python step01_tokenizer.py
"""

# ─────────────────────────────────────────────────────
# PART 1: Building a vocabulary
# ─────────────────────────────────────────────────────
print("=" * 56)
print("PART 1: The Vocabulary")
print("=" * 56)

text = "Hello! I am learning to build an LLM from scratch."

# The "vocabulary" is just the set of all unique characters.
chars = sorted(set(text))
VOCAB_SIZE = len(chars)

print(f"\nText:            '{text}'")
print(f"Unique chars:    {chars}")
print(f"Vocabulary size: {VOCAB_SIZE}")

print("""
Think of the vocabulary as a dictionary that maps every unique
character to a unique integer ID. The model never sees characters —
it only sees these integers.
""")


# ─────────────────────────────────────────────────────
# PART 2: Encode (text → numbers) and Decode (numbers → text)
# ─────────────────────────────────────────────────────
print("=" * 56)
print("PART 2: Encoding and Decoding")
print("=" * 56)

# Create two lookup tables
char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}

print("\nThe mapping (character → integer ID):")
for ch, idx in char_to_int.items():
    print(f"  '{ch}'  →  {idx}")


def encode(s: str) -> list[int]:
    """Convert a string into a list of integer token IDs."""
    return [char_to_int[ch] for ch in s]


def decode(tokens: list[int]) -> str:
    """Convert a list of integer token IDs back into a string."""
    return "".join([int_to_char[i] for i in tokens])


print("\n--- Encoding examples ---")
for word in ["Hello", "LLM", "from"]:
    encoded = encode(word)
    decoded = decode(encoded)
    print(f"  encode('{word}') = {encoded}  →  decode back = '{decoded}'")

full_encoded = encode(text)
print(f"\nFull text as integers:\n  {full_encoded}")
print(f"\nOriginal length : {len(text)} characters")
print(f"Encoded length  : {len(full_encoded)} tokens  (same for char-level!)")


# ─────────────────────────────────────────────────────
# PART 3: The problem with character-level tokenization
# ─────────────────────────────────────────────────────
print("\n" + "=" * 56)
print("PART 3: Real LLM Tokenization (for context)")
print("=" * 56)
print("""
Character-level tokenization is simple but has a downside:
long sequences. "Hello world" = 11 tokens (one per character).

GPT-4 uses a method called Byte-Pair Encoding (BPE), which
merges common character sequences into single tokens:
  "ing"  → one token (common English suffix)
  "tion" → one token
  "the"  → one token

This results in shorter sequences and lets the model process
much longer text in the same context window.

GPT-4 vocabulary has ~100,000 tokens.
Our tiny model has just the unique chars in our dataset (~65).

For LEARNING, character-level is perfect. The concepts are identical.
""")


# ─────────────────────────────────────────────────────
# PART 4: What the training data looks like
# ─────────────────────────────────────────────────────
print("=" * 56)
print("PART 4: How the model learns from tokens")
print("=" * 56)

sample = "Hello"
tokens = encode(sample)
print(f"\nFor the sequence '{sample}' = {tokens}")
print()
print("The model is trained to predict the NEXT token at every step:")
print()
print("  Input tokens         →  Target (next token)")
print("  ─────────────────────────────────────────────")
for i in range(1, len(tokens)):
    inp = tokens[:i]
    target = tokens[i]
    inp_chars = decode(inp)
    target_char = decode([target])
    print(f"  {inp}  ('{inp_chars}')  →  {target}  ('{target_char}')")

print("""
The model sees input tokens and must predict what comes next.
By doing this millions of times on huge text, it learns language!
""")

print("=" * 56)
print("NEXT STEP: python step02_embeddings.py")
print("=" * 56)
