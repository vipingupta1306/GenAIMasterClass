"""
Gen AI Masterclass · Ep 24 · Query, Key, Value: scaled dot-product attention (with code)
Channel: @DecodeWithVipin1306

Every snippet from the video, in video order: PROBLEM first, then SOLUTION.
Runs on CPU in a few seconds.
    pip install torch numpy
    python qkv_attention.py

Story: Rohan's doubt-solving app routes student questions to a subject.
"river bank erosion" is Geography, "bank interest rate" is Maths.
A static word vector for "bank" is the same in both questions, so the router
gets one of them wrong. One self-attention layer gives "bank" a vector that
depends on its neighbours.

Real models LEARN W_Q, W_K, W_V in training. Here the toy weights are written
by hand (4 features) so every number on screen is easy to follow.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=2, sci_mode=False)


def banner(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Toy word vectors: 4 features = [geography, money, is_a_noun, ambiguous]
# ---------------------------------------------------------------------------
VOCAB = {
    "river":    [1.0, 0.0, 1.0, 0.0],
    "erosion":  [1.0, 0.0, 1.0, 0.0],
    "bank":     [0.5, 0.5, 1.0, 1.0],   # same vector in every sentence
    "interest": [0.0, 1.0, 1.0, 0.0],
    "rate":     [0.0, 1.0, 1.0, 0.0],
    "<pad>":    [0.0, 0.0, 0.0, 0.0],
}


def embed(words):
    return torch.tensor([VOCAB[w] for w in words])


geo_q = ["river", "bank", "erosion"]
math_q = ["bank", "interest", "rate"]

# ---------------------------------------------------------------------------
# S3 · PROBLEM: a static vector for "bank" is identical in both questions
# ---------------------------------------------------------------------------
banner("S3 · static word vectors: 'bank' is the same in both questions")
bank_geo = embed(geo_q)[1]
bank_math = embed(math_q)[0]
print("bank in 'river bank erosion':", bank_geo.tolist())
print("bank in 'bank interest rate':", bank_math.tolist())
print("same vector?", torch.equal(bank_geo, bank_math))          # True

# ---------------------------------------------------------------------------
# S5 · Analogy in code: a Python dict = HARD lookup, attention = SOFT lookup
# ---------------------------------------------------------------------------
banner("S5 · dict (exact key) vs attention (weighted mix of all values)")
shop = {"ladoo": "sweet", "jalebi": "sweet", "namkeen": "salty"}
print('shop["ladoo"]  ->', shop["ladoo"])
try:
    shop["kuch meetha"]
except KeyError as e:
    print('shop["kuch meetha"] -> KeyError', e)
# soft version: score every key, softmax, mix the values
scores = torch.tensor([3.0, 2.0, -1.0])         # how well each key matches the query
weights = F.softmax(scores, dim=-1)
print("soft weights (ladoo, jalebi, namkeen):", weights)          # 0.72, 0.26, 0.01

# ---------------------------------------------------------------------------
# S6 · PROBLEM: attention without Q/K/V (scores = X @ X.T)
# every word looks mostly at ITSELF, so "bank" stays ambiguous
# ---------------------------------------------------------------------------
banner("S6 · no Q/K/V: scores = X @ X.T")
X = embed(geo_q)
raw = X @ X.T
print("raw scores (row = query word):\n", raw)
print("'bank' row:", raw[1].tolist(), "-> highest is bank itself (2.5)")
print("weights for 'bank':", F.softmax(raw[1] / math.sqrt(4), dim=-1))

# ---------------------------------------------------------------------------
# S7 · SOLUTION: separate projections W_Q, W_K, W_V
# Query  = "what am I looking for?"
# Key    = "what do I contain?"
# Value  = "what do I pass on if you pick me?"
# ---------------------------------------------------------------------------
banner("S7 · Q, K, V = three nn.Linear projections of the same X")
d_model, d_k = 4, 2
W_Q = nn.Linear(d_model, d_k, bias=False)
W_K = nn.Linear(d_model, d_k, bias=False)
W_V = nn.Linear(d_model, d_k, bias=False)
with torch.no_grad():
    # hand-made weights (rows = output dims, cols = [geo, money, noun, ambiguous])
    W_Q.weight[:] = torch.tensor([[0., 0., 0., 2.],    # an ambiguous word asks:
                                  [0., 0., 0., 2.]])   # "where is the topic?"
    W_K.weight[:] = torch.tensor([[1., 0., 0., -.5],   # key = how clearly I show
                                  [0., 1., 0., -.5]])  # a topic (ambiguity lowers it)
    W_V.weight[:] = torch.tensor([[1., 0., 0., 0.],    # value = my topic info
                                  [0., 1., 0., 0.]])   # [geo, money]


def show_qkv(words):
    X = embed(words)
    Q, K, V = W_Q(X), W_K(X), W_V(X)
    print("X", tuple(X.shape), "-> Q", tuple(Q.shape), "K", tuple(K.shape), "V", tuple(V.shape))
    return Q, K, V


Q, K, V = show_qkv(geo_q)
print("Q:\n", Q, "\nK:\n", K, "\nV:\n", V)


# ---------------------------------------------------------------------------
# S8 · Scaled dot-product attention, step by step
# ---------------------------------------------------------------------------
def attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)       # [n, n]
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)                       # each row sums to 1
    return weights @ V, weights                               # [n, d_v]


banner("S8 · softmax(Q K^T / sqrt(d_k)) V")
for words in (geo_q, math_q):
    Q, K, V = show_qkv(words)
    out, w = attention(Q, K, V)
    i = words.index("bank")
    print(f"{' '.join(words)!r}")
    print("  weights of 'bank' over", words, "->", [round(x, 2) for x in w[i].tolist()])
    print("  row sum:", round(w[i].sum().item(), 4))
    print("  new 'bank' vector [geo, money] ->", [round(x, 2) for x in out[i].tolist()])

# ---------------------------------------------------------------------------
# S9 · PROBLEM: no sqrt(d_k) -> softmax saturates, gradients ~ 0
# ---------------------------------------------------------------------------
banner("S9 · why divide by sqrt(d_k)")
torch.manual_seed(0)
for d in (4, 64, 512):
    q, k = torch.randn(10000, d), torch.randn(10000, d)
    print(f"d_k={d:4d}  std of q.k = {(q * k).sum(-1).std():6.2f}   (sqrt(d_k) = {math.sqrt(d):5.2f})")

torch.manual_seed(1)
d = 512
q = torch.randn(d)
Kmat = torch.randn(8, d)
for name, s in (("no scaling", Kmat @ q), ("/ sqrt(d_k)", Kmat @ q / math.sqrt(d))):
    s = s.clone().requires_grad_(True)
    w = F.softmax(s, dim=-1)
    w[0].backward()            # gradient that reaches the scores
    print(f"{name:12s} max weight = {w.max().item():.4f}   "
          f"largest |grad| = {s.grad.abs().max().item():.6f}")

# ---------------------------------------------------------------------------
# S10 · PROBLEM: softmax on the wrong dim in a batch
# ---------------------------------------------------------------------------
banner("S10 · softmax(dim=0) vs softmax(dim=-1) on a batch [B, n, n]")
batch = torch.stack([embed(geo_q), embed(math_q)])         # [2, 3, 4]
Qb, Kb, Vb = W_Q(batch), W_K(batch), W_V(batch)
scores = Qb @ Kb.transpose(-2, -1) / math.sqrt(d_k)          # [2, 3, 3]
bad = F.softmax(scores, dim=0)                               # BUG: across the batch
good = F.softmax(scores, dim=-1)
print("scores shape:", tuple(scores.shape))
print("dim=0  row sums:", bad.sum(-1)[0].tolist())
print("dim=-1 row sums:", good.sum(-1)[0].tolist())
# the bug makes one question's answer depend on the OTHER question in the batch
alone = F.softmax(scores[:1], dim=0)[0, 1]
with_other = bad[0, 1]
print("bug: 'bank' weights alone in batch     :", [round(x, 2) for x in alone.tolist()])
print("bug: 'bank' weights next to other query:", [round(x, 2) for x in with_other.tolist()])
print("solution dim=-1, same in both cases    :", [round(x, 2) for x in good[0, 1].tolist()])

# ---------------------------------------------------------------------------
# S11 · Hidden detail 1: padding tokens steal attention -> mask with -inf
# ---------------------------------------------------------------------------
banner("S11 · padding mask")
padded = ["river", "bank", "erosion", "<pad>", "<pad>"]
Q, K, V = show_qkv(padded)
_, w_nomask = attention(Q, K, V)
pad_mask = torch.tensor([w == "<pad>" for w in padded])     # True = ignore
_, w_mask = attention(Q, K, V, mask=pad_mask)                # mask broadcasts over rows
print("no mask, 'bank' weights :", [round(x, 2) for x in w_nomask[1].tolist()])
print("with mask, 'bank' weights:", [round(x, 2) for x in w_mask[1].tolist()])

# ---------------------------------------------------------------------------
# S11 · Hidden detail 2: n words -> n x n scores
# ---------------------------------------------------------------------------
for n in (3, 1000, 8000):
    print(f"n = {n:5d} tokens -> {n * n:,} scores per attention")

# ---------------------------------------------------------------------------
# S12 · PyTorch already solves this: F.scaled_dot_product_attention
# ---------------------------------------------------------------------------
banner("S12 · F.scaled_dot_product_attention (PyTorch 2.0+)")
Q, K, V = show_qkv(padded)
mine, _ = attention(Q, K, V, mask=pad_mask)
theirs = F.scaled_dot_product_attention(Q, K, V, attn_mask=~pad_mask)  # True = keep
print("same as our version?", torch.allclose(mine, theirs, atol=1e-6))

# ---------------------------------------------------------------------------
# S13 · Rohan's result: contextual 'bank' routes correctly
# ---------------------------------------------------------------------------
banner("S13 · chapter tagger: static vs attention vector for 'bank'")
static = W_V(embed(["bank"]))[0].tolist()          # same projection, no attention
print(f"static 'bank' (any question) -> geo {static[0]:.2f}, money {static[1]:.2f} -> tie")
for words in (geo_q, math_q):
    Q, K, V = show_qkv(words)
    out, _ = attention(Q, K, V)
    geo, money = out[words.index("bank")].tolist()
    print(f"{' '.join(words):22s} bank -> geo {geo:.2f}, money {money:.2f} ->",
          "Geography" if geo > money else "Maths")

# Quiz check (answers for the pinned comment)
banner("Quiz")
print("Q1  d_k = 128 -> divide by", math.sqrt(128).__round__(2), "; d_k = 64 ->", math.sqrt(64))
print("Q2  2,000 tokens -> scores:", f"{2000*2000:,}")
