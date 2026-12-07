"""
Gen AI Masterclass Ep 25 (Hindi) · Multi-head attention: heads, parallel attention, concat and projection
@DecodeWithVipin1306 · code for the video, in video order, PROBLEM first, then SOLUTION.

Run:   pip install torch numpy
       python multi_head_attention.py        (CPU, about 10-20 seconds; the training demo takes most of it)

Query/Key/Value, the score matrix, softmax and the sqrt(d) scaling were explained in the previous episode.
This file uses them as building blocks and only adds what is new: many heads.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)          # keeps the training numbers reproducible across machines
torch.set_printoptions(precision=2, sci_mode=False)


def attention(x, Wq, Wk, Wv):
    """One attention head: softmax(Q K^T / sqrt(d_head)) V   (the previous episode's formula)."""
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    weights = F.softmax(q @ k.T / math.sqrt(q.shape[-1]), dim=-1)
    return weights, weights @ v


# =====================================================================================
# S3 / S6 · PROBLEM: one head has ONE softmax, so it can only return ONE weighted average
# =====================================================================================
# Sentence: "Ram ने Shyam को letter लिखा". The word "लिखा" needs two answers at once:
# who wrote (giver) and to whom (receiver).
# Toy embedding, d_model = 8:
#   dims 0-3 = which word it is   (Ram, Shyam, letter, लिखा)
#   dims 4-7 = its role            (giver, receiver, object, verb)
# In a real model earlier layers + word order produce such role information; word order
# gets its own episode next. Here we write it by hand so every number is visible.
WORDS = {"Ram": 0, "Shyam": 1, "letter": 2, "लिखा": 3}


def sentence(giver, receiver):
    rows = []
    for word, role in [(giver, 4), ("ने", None), (receiver, 5), ("को", None), ("letter", 6), ("लिखा", 7)]:
        r = torch.zeros(8)
        if word in WORDS:
            r[WORDS[word]] = 1.0
        if role is not None:
            r[role] = 1.0
        rows.append(r)
    return torch.stack(rows)                     # [6 tokens, 8]


a = sentence("Ram", "Shyam")                     # Ram ने Shyam को letter लिखा
b = sentence("Shyam", "Ram")                     # Shyam ने Ram को letter लिखा

# single head, d_head = 8: the verb's query asks for giver AND receiver at the same time
Wq = torch.zeros(8, 8); Wq[7, 4] = 10.0; Wq[7, 5] = 10.0     # verb -> "look at giver + receiver"
Wk = torch.zeros(8, 8); Wk[4:8, 4:8] = torch.eye(4)           # key = the role
Wv = torch.zeros(8, 8); Wv[0:4, 0:4] = torch.eye(4)           # value = which word it is

w_a, out_a = attention(a, Wq, Wk, Wv)
w_b, out_b = attention(b, Wq, Wk, Wv)
print("S6 problem · one head")
print("  weights of 'लिखा' :", w_a[-1])                        # 0.47 on Ram, 0.47 on Shyam
print("  output of 'लिखा'  :", out_a[-1, :4])                  # half Ram + half Shyam = a blur
print("  swap Ram/Shyam, same output? ", torch.allclose(out_a[-1], out_b[-1]))   # True  (bug)

# =====================================================================================
# S7 · SOLUTION: two smaller heads (d_head = 4 each), each with its own Wq, Wk, Wv
# =====================================================================================
def head(role_dim):
    Wq = torch.zeros(8, 4); Wq[7, role_dim - 4] = 10.0        # head asks for ONE role only
    Wk = torch.zeros(8, 4); Wk[4:8, 0:4] = torch.eye(4)
    Wv = torch.zeros(8, 4); Wv[0:4, 0:4] = torch.eye(4)
    return Wq, Wk, Wv

heads = [head(4), head(5)]                                    # head 1: giver, head 2: receiver


def two_heads(x):
    outs, ws = [], []
    for Wq, Wk, Wv in heads:
        w, o = attention(x, Wq, Wk, Wv)
        outs.append(o); ws.append(w)
    return ws, torch.cat(outs, dim=-1)                        # concat: [6, 4 + 4] = [6, 8]

ws_a, out2_a = two_heads(a)
ws_b, out2_b = two_heads(b)
print("\nS7 solution · two heads")
print("  head 1 weights   :", ws_a[0][-1])                     # 0.97 on the giver
print("  head 2 weights   :", ws_a[1][-1])                     # 0.97 on the receiver
print("  concat output    :", out2_a[-1])                      # [Ram | Shyam], kept apart
print("  swap Ram/Shyam, same output? ", torch.allclose(out2_a[-1], out2_b[-1]))  # False (solved)


# =====================================================================================
# S7 · the same thing, LEARNED: one word must pull 3 different tokens (who, whom, what)
# Same nn.MultiheadAttention, same parameter count, only num_heads changes.
# =====================================================================================
def train_three_roles(num_heads, seed=0, V=32, T=8, d=16, steps=1500):
    torch.manual_seed(seed)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V + 1, d)
            self.pos = nn.Parameter(torch.randn(T, d) * 0.5)    # position info (own episode next)
            self.att = nn.MultiheadAttention(d, num_heads, batch_first=True)
            self.out = nn.Linear(d, 3 * V)                      # predict token 0, 1 and 2

        def forward(self, x):
            e = self.emb(x) + self.pos
            o, _ = self.att(e[:, -1:], e, e)                    # last token asks the question
            return self.out(o[:, 0]).view(-1, 3, V)

    model = Tiny()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    def batch(n):
        x = torch.randint(0, V, (n, T)); x[:, -1] = V            # last token = "question" token
        return x, x[:, :3]                                       # answer: who, whom, what

    for _ in range(steps):
        x, y = batch(256)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    x, y = batch(4000)
    with torch.no_grad():
        acc = (model(x).argmax(-1) == y).all(-1).float().mean().item()
    params = sum(p.numel() for p in model.att.parameters())
    return round(acc, 3), params

print("\nS7 learned · 3 tokens to fetch at once")
print("  1 head :", train_three_roles(1))     # (0.679, 1088)  about 68% fully right
print("  4 heads:", train_three_roles(4))     # (1.0, 1088)    100%, same 1,088 parameters


# =====================================================================================
# S8 · Split d_model into heads: [B, T, C] -> [B, h, T, d_head]
# =====================================================================================
torch.manual_seed(0)
B, T, C, h = 1, 6, 512, 8
d_head = C // h                                               # 64
q = torch.randn(B, T, C)

q_heads = q.view(B, T, h, d_head).transpose(1, 2)            # SOLUTION: [1, 8, 6, 64]
wrong = q.view(B, h, T, d_head)                               # PROBLEM: same shape, no error
print("\nS8 split")
print("  shapes            :", tuple(q_heads.shape), tuple(wrong.shape))
print("  same tensor?      :", torch.equal(wrong, q_heads))                       # False
print("  wrong[0,0,1] is token 0's 2nd slice?", torch.equal(wrong[0, 0, 1], q[0, 0, 64:128]))  # True


# =====================================================================================
# S9 · All heads in parallel: ONE batched matmul gives [B, h, T, T]
# =====================================================================================
k = torch.randn(B, T, C)
v = torch.randn(B, T, C)
k_heads = k.view(B, T, h, d_head).transpose(1, 2)
v_heads = v.view(B, T, h, d_head).transpose(1, 2)

scores = q_heads @ k_heads.transpose(-2, -1)                  # [1, 8, 6, 6]: 8 score matrices at once
w_ok = F.softmax(scores / math.sqrt(d_head), dim=-1)          # SOLUTION: scale by sqrt(64) = 8
w_bad = F.softmax(scores / math.sqrt(C), dim=-1)              # PROBLEM: sqrt(512) = 22.6, too flat
print("\nS9 parallel heads")
print("  scores shape      :", tuple(scores.shape))
print("  avg top weight, sqrt(d_head):", round(w_ok.max(-1).values.mean().item(), 2))   # 0.41
print("  avg top weight, sqrt(C)     :", round(w_bad.max(-1).values.mean().item(), 2))  # 0.25  (uniform over 6 tokens = 0.17)


# =====================================================================================
# S10 · Concat (merge heads back) + output projection W_O
# =====================================================================================
out_heads = w_ok @ v_heads                                    # [1, 8, 6, 64]
try:
    out_heads.transpose(1, 2).view(B, T, C)                  # PROBLEM: crash
except RuntimeError as e:
    print("\nS10 concat\n  RuntimeError:", str(e)[:70], "...")
concat = out_heads.transpose(1, 2).contiguous().view(B, T, C)  # SOLUTION: [1, 6, 512]
print("  concat shape      :", tuple(concat.shape))

W_O = nn.Linear(C, C)


def merge(vh):
    o = (w_ok @ vh).transpose(1, 2).contiguous().view(B, T, C)
    return o


v_changed = v_heads.clone()
v_changed[:, 3] += 1.0                                        # change only head 3's values
no_proj = (merge(v_changed) != merge(v_heads)).any(dim=1).sum().item()
with torch.no_grad():
    with_proj = (W_O(merge(v_changed)) != W_O(merge(v_heads))).any(dim=1).sum().item()
print("  head 3 changed -> dims changed WITHOUT W_O:", no_proj, "of", C)    # 64 of 512
print("  head 3 changed -> dims changed WITH W_O   :", with_proj, "of", C)  # 512 of 512


# =====================================================================================
# S11 · More heads = same parameters, same compute. embed_dim must divide by num_heads.
# =====================================================================================
count = lambda m: sum(p.numel() for p in m.parameters())
print("\nS11 parameters")
print("  MultiheadAttention(512, 1):", count(nn.MultiheadAttention(512, 1)))   # 1,050,624
print("  MultiheadAttention(512, 8):", count(nn.MultiheadAttention(512, 8)))   # 1,050,624
print("  4 x (512*512 + 512)       :", 4 * (512 * 512 + 512))
try:
    nn.MultiheadAttention(512, 6)                             # PROBLEM: 512 / 6 is not whole
except AssertionError as e:
    print("  AssertionError:", e)                             # embed_dim must be divisible by num_heads


# =====================================================================================
# S13 · PyTorch already does the whole multi-head step for you
# =====================================================================================
fast = F.scaled_dot_product_attention(q_heads, k_heads, v_heads)   # takes [B, h, T, d_head]
print("\nS13 built-in")
print("  same as our manual heads?", torch.allclose(fast, out_heads, atol=1e-5))   # True

mha = nn.MultiheadAttention(512, 8, batch_first=True)        # split + all heads + concat + W_O
x = torch.randn(1, 6, 512)
y, avg_w = mha(x, x, x)
print("  nn.MultiheadAttention out:", tuple(y.shape), "weights:", tuple(avg_w.shape))   # (1,6,512) (1,6,6)
_, per_head = mha(x, x, x, average_attn_weights=False)
print("  per-head weights         :", tuple(per_head.shape))                            # (1, 8, 6, 6)

# Hidden detail: grouped-query attention (Llama 2 70B: 64 query heads share 8 key/value heads).
k_small = torch.randn(1, 2, 6, 64)                            # only 2 K heads stored
k_shared = k_small.repeat_interleave(4, dim=1)                # each K head serves 4 query heads
print("  GQA: K stored", tuple(k_small.shape), "-> used as", tuple(k_shared.shape))  # 4x less K/V memory
