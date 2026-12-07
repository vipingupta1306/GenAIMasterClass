"""
Gen AI Masterclass Ep 26 (Hindi) · Positional encoding and RoPE
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.
Runs on CPU in under a second. Only dependency: NumPy  (pip install numpy)
Outputs written in the comments are the real outputs of this file (seeded).
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)
d = 8                                   # tiny embedding size so numbers stay readable


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def cos_sim(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------
# S3 · PROBLEM: attention alone does not see word order (Rohan's cache bug)
# --------------------------------------------------------------------------
words = "divide 5 by 2 dog bites man".split()
vocab = {w: rng.normal(size=d) for w in words}          # one embedding per token
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))


def embed(text):
    return np.stack([vocab[w] for w in text.split()])   # [n_tokens, d]


def attention(X):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv                    # scaled dot-product attention
    return softmax(Q @ K.T / np.sqrt(d)) @ V            # [n_tokens, d]


def sentence_vec(X):
    return attention(X).mean(0)                         # Rohan's cache key


a = embed("divide 5 by 2")
b = embed("divide 2 by 5")
print("S3 cos(divide 5 by 2, divide 2 by 5) =", round(cos_sim(sentence_vec(a), sentence_vec(b)), 4))
# -> 1.0   (cache thinks both questions are the same)

out1, out2 = attention(embed("dog bites man")), attention(embed("man bites dog"))
print("S3 'dog' row same in both sentences:", np.allclose(out1[0], out2[2]))
# -> True  (every token gets the same output, only the rows are shuffled)


# --------------------------------------------------------------------------
# S4 · developer's first ideas (and why they fail)
# --------------------------------------------------------------------------
# idea 1: add the raw position number to every dimension
x5, x2 = vocab["5"], vocab["2"]
print("S4 cos('5','2') at position 0   :", round(cos_sim(x5 + 0, x2 + 0), 4))
print("S4 cos('5','2') at position 1000:", round(cos_sim(x5 + 1000, x2 + 1000), 4))
# -> position 0: a low value (different words) ; position 1000: 1.0 (meaning drowned)

# idea 2 (GPT-2 / BERT style): a learned position table with a set number of rows
pos_table = rng.normal(size=(1024, d))                  # GPT-2 has 1024 positions
try:
    pos_table[1024]                                     # token number 1025
except IndexError as e:
    print("S4 learned table:", "IndexError:", e)
# -> IndexError: index 1024 is out of bounds for axis 0 with size 1024


# --------------------------------------------------------------------------
# S6 · SOLUTION 1: sinusoidal positional encoding (Attention Is All You Need, 2017)
# --------------------------------------------------------------------------
def sinusoidal(n, d, base=10000):
    pos = np.arange(n)[:, None]                         # [n, 1]
    i = np.arange(0, d, 2)                              # even dims
    angle = pos / base ** (i / d)                       # fast waves first, slow waves last
    pe = np.zeros((n, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angle), np.cos(angle)
    return pe


pe = sinusoidal(5000, d)
print("S6 pe shape:", pe.shape, " min/max:", round(pe.min(), 4), round(pe.max(), 4))
# -> (5000, 8)  values always between -1 and 1, works for any length
print("S6 all 5000 rows unique:", len(np.unique(pe.round(6), axis=0)) == 5000)

a_pe = a + pe[:4]
b_pe = b + pe[:4]
print("S6 cos with sinusoidal:", round(cos_sim(sentence_vec(a_pe), sentence_vec(b_pe)), 4))
# -> below 1.0 now: the cache sees two different questions

print("S6 pe[10]@pe[13] =", round(pe[10] @ pe[13], 4), " pe[100]@pe[103] =", round(pe[100] @ pe[103], 4))
# -> equal: the dot product of two position vectors depends only on their distance


# --------------------------------------------------------------------------
# S7 · PROBLEM with adding: the attention score still depends on absolute position
# --------------------------------------------------------------------------
q, k = rng.normal(size=d), rng.normal(size=d)           # same query word, same key word
s_start = (q + pe[5]) @ (k + pe[3])                     # 2 tokens apart, chapter start
s_later = (q + pe[905]) @ (k + pe[903])                 # 2 tokens apart, 900 tokens later
print("S7 added PE: score at 5,3 =", round(s_start, 4), " at 905,903 =", round(s_later, 4))
# -> two different scores for the same pair at the same distance


# --------------------------------------------------------------------------
# S8 · SOLUTION 2: RoPE, rotate q and k by an angle proportional to position
# --------------------------------------------------------------------------
def rope(x, pos, base=10000):
    d = x.shape[-1]
    theta = base ** (-np.arange(0, d, 2) / d)           # one speed per pair of dims
    c, s = np.cos(pos * theta), np.sin(pos * theta)
    x1, x2 = x[..., 0::2], x[..., 1::2]                 # (x1, x2) = one 2-D pair
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s                    # 2-D rotation of every pair
    out[..., 1::2] = x1 * s + x2 * c
    return out


r_start = rope(q, 5) @ rope(k, 3)
r_later = rope(q, 905) @ rope(k, 903)
print("S8 RoPE: score at 5,3 =", round(r_start, 4), " at 905,903 =", round(r_later, 4),
      " equal:", np.isclose(r_start, r_later))
# -> equal: the score depends only on the distance (5-3 = 905-903 = 2)
print("S8 rotation keeps the length:", np.isclose(np.linalg.norm(rope(q, 905)), np.linalg.norm(q)))


def attention_rope(X):
    pos = np.arange(len(X))[:, None]
    Q, K, V = rope(X @ Wq, pos), rope(X @ Wk, pos), X @ Wv   # V is NOT rotated
    return softmax(Q @ K.T / np.sqrt(d)) @ V


print("S8 cos with RoPE:", round(cos_sim(attention_rope(a).mean(0), attention_rope(b).mean(0)), 4))
# -> below 1.0: word order now changes the answer


# --------------------------------------------------------------------------
# S9 · hidden detail: rotate AFTER the Q/K projection, inside every attention layer
# --------------------------------------------------------------------------
xq, xk = rng.normal(size=d), rng.normal(size=d)          # two token embeddings
# PROBLEM: rotate the embedding once at the input, then project (like adding PE once)
w_start = (rope(xq, 5) @ Wq) @ (rope(xk, 3) @ Wk)
w_later = (rope(xq, 905) @ Wq) @ (rope(xk, 903) @ Wk)
print("S9 rotate before Wq/Wk: equal?", np.isclose(w_start, w_later))
# -> False: the projection mixes the pairs, the distance property is lost
# SOLUTION: project first, then rotate q and k (V untouched), in every layer
ok_start = rope(xq @ Wq, 5) @ rope(xk @ Wk, 3)
ok_later = rope(xq @ Wq, 905) @ rope(xk @ Wk, 903)
print("S9 rotate after Wq/Wk : equal?", np.isclose(ok_start, ok_later))
# -> True

# --------------------------------------------------------------------------
# S10 · context extension: train on 2048, ask for 8192
# --------------------------------------------------------------------------
D = 128                                                 # head size of Llama-style models
theta_slow = 10000 ** (-(D - 2) / D)                    # the slowest "hour hand"
print("S10 slowest angle, max seen in training (pos 2047):", round(2047 * theta_slow, 4), "rad")
print("S10 slowest angle at pos 8191 (never seen)       :", round(8191 * theta_slow, 4), "rad")
print("S10 with position interpolation, 8191 / 4        :", round(8191 / 4 * theta_slow, 4), "rad")
# PROBLEM: angles beyond what the model ever saw -> output quality falls apart
# SOLUTION: positions / 4 squeeze 0..8191 back into the trained range (+ short fine-tune)
# Hugging Face config for the same idea (not run here):
#   LlamaConfig(..., rope_scaling={"rope_type": "linear", "factor": 4.0})

# Bigger base = slower hands (Llama 3 uses rope_theta = 500000)
theta_slow_l3 = 500000 ** (-(D - 2) / D)
print("S10 base 500000, slowest angle at pos 8191       :", round(8191 * theta_slow_l3, 4), "rad")


# --------------------------------------------------------------------------
# Quiz check (answers in the pinned comment)
# --------------------------------------------------------------------------
print("Quiz 1: sinusoidal PE at position 0 =", sinusoidal(1, 8)[0])
# -> [0. 1. 0. 1. 0. 1. 0. 1.]  (sin 0 = 0, cos 0 = 1)
print("Quiz 2: RoPE score (7,4) == (1007,1004):", np.isclose(rope(q, 7) @ rope(k, 4), rope(q, 1007) @ rope(k, 1004)))
# -> True: same distance 3
print("Quiz 3: 4096 -> 16384 needs factor", 16384 // 4096, "; position 16000 becomes", 16000 / (16384 // 4096))
# -> factor 4 ; 4000.0
