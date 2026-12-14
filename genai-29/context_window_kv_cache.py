"""
Gen AI Masterclass Ep 29 (Hindi) · Context window and KV cache
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.
Runs on a normal laptop CPU in a few seconds. Only dependency: NumPy (pip install numpy)
Counts and memory numbers in the comments are exact outputs of this file (seed 0).
Timings depend on your CPU, so yours will differ a little; the RATIOS are what matter.
"""
import time
import numpy as np

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# --------------------------------------------------------------------------
# S3 · PROBLEM: the context window is ONE budget for prompt + answer
# Rohan's "chat with your chapter" sends system + whole chapter + history + question.
# Token counts below are from Rohan's request log (counted with the model's tokenizer).
# --------------------------------------------------------------------------
N_CTX = 8192                     # Llama 3 8B was trained with an 8,192-token window

request = {"system": 350, "chapter": 7400, "history": 620, "question": 40}
max_new_tokens = 512             # room for the answer


def fits(req, max_new, n_ctx=N_CTX):
    used = sum(req.values()) + max_new          # prompt AND answer share the window
    return used, used <= n_ctx


print("S3 tokens needed:", fits(request, max_new_tokens))
# -> (8922, False)   server: "This model's maximum context length is 8192 tokens"

# SOLUTION: reserve room for the answer, then trim the OLDEST history first
history_turns = [130, 110, 150, 120, 110]        # 5 old turns = 620 tokens


def trim_history(req, turns, max_new, n_ctx=N_CTX):
    turns = list(turns)
    while turns and sum(req.values()) - req["history"] + sum(turns) + max_new > n_ctx:
        turns.pop(0)                             # drop the oldest turn
    req = dict(req, history=sum(turns))
    return req, len(turns)


trimmed, kept = trim_history(request, history_turns, max_new_tokens)
print("S3 after trim:", fits(trimmed, max_new_tokens), "turns kept:", kept)
# -> (8302, False) turns kept: 0  -> even with NO history the chapter alone is too big:
#    the real solution is to send less chapter (RAG, Ep 19), not to trim harder.
request_rag = dict(request, chapter=1600)        # top-4 chunks of 400 tokens instead
print("S3 with top-4 chunks:", fits(request_rag, max_new_tokens))
# -> (3122, True)


# --------------------------------------------------------------------------
# S4 · PROBLEM: attention cost grows with n², not n
# --------------------------------------------------------------------------
d = 64


def attention(Q, K, V):
    return softmax(Q @ K.T / np.sqrt(d)) @ V     # Q @ K.T is an [n, n] score matrix


times = {}
for n in (2048, 4096, 8192):
    X = rng.normal(size=(n, d)).astype(np.float32)
    attention(X, X, X)                           # warm-up
    t = time.perf_counter()
    for _ in range(3):
        attention(X, X, X)
    times[n] = (time.perf_counter() - t) / 3
    print(f"S4 n={n:5d}  scores={n*n:>11,}  time={times[n]*1000:7.1f} ms")
print("S4 2x tokens ->", round(times[4096] / times[2048], 1), "x time,",
      round(times[8192] / times[4096], 1), "x time")
# -> scores 4,194,304 / 16,777,216 / 67,108,864 ; roughly 4x time per doubling

n = 131_072                                      # a 128K-token prompt
print("S4 128K scores per head per layer:", f"{n*n:,}",
      "| fp16 bytes:", round(n * n * 2 / 1e9, 1), "GB")
# -> 17,179,869,184 scores | 34.4 GB  (FlashAttention / PyTorch SDPA never store this
#    full matrix, they work in tiles; memory becomes linear, but compute is still n²)


# --------------------------------------------------------------------------
# S6 · PROBLEM: generating without a cache recomputes K and V for every old token
# A tiny 2-layer decoder (random weights) so the numbers stay exact and fast.
# --------------------------------------------------------------------------
V_SIZE, L = 500, 2
E = rng.normal(size=(V_SIZE, d)) / np.sqrt(d)                     # token embeddings
W = [{k: rng.normal(size=(d, d)) / np.sqrt(d) for k in "qkvo"} for _ in range(L)]


def layer_full(X, w, causal=True):
    Q, K, V = X @ w["q"], X @ w["k"], X @ w["v"]
    s = Q @ K.T / np.sqrt(d)
    if causal:                                   # token i may only see tokens 0..i
        s = s + np.triu(np.full(s.shape, -1e9), 1)
    return X + softmax(s) @ V @ w["o"]           # residual


def forward_full(ids, causal=True):
    X = E[ids]
    for w in W:
        X = layer_full(X, w, causal)
    return X


def generate_no_cache(prompt, steps, causal=True):
    ids, kv_rows = list(prompt), 0
    for _ in range(steps):
        H = forward_full(ids, causal)            # whole sequence, every step
        kv_rows += len(ids) * L                  # K,V rows computed this step
        ids.append(int(np.argmax(H[-1] @ E.T)))
    return ids, kv_rows, H[-1]


prompt = list(rng.integers(0, V_SIZE, 1000))     # 1,000-token prompt (chapter + question)
STEPS = 200                                      # 200-token answer

t = time.perf_counter()
ids_a, rows_a, last_a = generate_no_cache(prompt, STEPS)
t_a = time.perf_counter() - t
print(f"S6 no cache : K/V rows computed = {rows_a:,}   time = {t_a:.2f} s")
# -> 439,800 rows (= 219,900 per layer x 2 layers)


# --------------------------------------------------------------------------
# S7 · SOLUTION: KV cache. Keep every old token's K and V, compute only the new one.
# --------------------------------------------------------------------------
def generate_kv_cache(prompt, steps):
    cache = [{"K": None, "V": None} for _ in range(L)]
    ids, kv_rows = list(prompt), 0
    X = E[ids]                                   # PREFILL: the whole prompt once
    for li, w in enumerate(W):
        cache[li]["K"], cache[li]["V"] = X @ w["k"], X @ w["v"]
        kv_rows += len(X)
        X = layer_full(X, w, causal=True)
    h = X[-1]
    for step in range(steps):                    # DECODE: one token at a time
        if step > 0:
            x = E[ids[-1]][None, :]              # only the newest token
            for li, w in enumerate(W):
                q = x @ w["q"]
                cache[li]["K"] = np.vstack([cache[li]["K"], x @ w["k"]])  # append
                cache[li]["V"] = np.vstack([cache[li]["V"], x @ w["v"]])
                kv_rows += 1
                a = softmax(q @ cache[li]["K"].T / np.sqrt(d)) @ cache[li]["V"]
                x = x + a @ w["o"]
            h = x[0]
        ids.append(int(np.argmax(h @ E.T)))
    return ids, kv_rows, h, cache


t = time.perf_counter()
ids_b, rows_b, last_b, cache = generate_kv_cache(prompt, STEPS)
t_b = time.perf_counter() - t
print(f"S7 KV cache : K/V rows computed = {rows_b:,}   time = {t_b:.2f} s")
print("S7 same answer tokens:", ids_a == ids_b, "| same hidden state:", np.allclose(last_a, last_b))
print("S7 speed-up:", round(t_a / t_b), "x  | rows saved:", round(rows_a / rows_b), "x")
print("S7 cache shape per layer:", cache[0]["K"].shape)
# -> 2,398 rows ; same tokens True ; same state True ; 183x fewer K/V rows


# --------------------------------------------------------------------------
# S7b · HIDDEN DETAIL: the cache is only correct because the decoder is CAUSAL.
# Without the mask (BERT-style), an old token's layer-2 K/V change when a new token
# arrives, so yesterday's cached K/V would be wrong.
# --------------------------------------------------------------------------
seq = prompt[:50]
X1_short = layer_full(E[seq], W[0], causal=True)
X1_long = layer_full(E[seq + [7]], W[0], causal=True)
print("S7b causal  : old tokens' layer-2 K unchanged after new token:",
      np.allclose(X1_short @ W[1]["k"], (X1_long @ W[1]["k"])[:50]))
X1_short = layer_full(E[seq], W[0], causal=False)
X1_long = layer_full(E[seq + [7]], W[0], causal=False)
print("S7b no mask : old tokens' layer-2 K unchanged after new token:",
      np.allclose(X1_short @ W[1]["k"], (X1_long @ W[1]["k"])[:50]))
# -> True / False


# --------------------------------------------------------------------------
# S8 · PROBLEM: the KV cache itself eats GPU memory, per user, per token
# --------------------------------------------------------------------------
def kv_cache_gb(layers, kv_heads, head_dim, tokens, bytes_per=2):     # fp16 = 2 bytes
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per / 2**30  # 2 = K and V


print("S8 Llama 2 7B  ,   4K tokens:", kv_cache_gb(32, 32, 128, 4096), "GiB")
print("S8 Llama 3.1 8B, 128K tokens:", kv_cache_gb(32, 8, 128, 131072), "GiB")
print("S8 same, if all 32 heads kept K/V:", kv_cache_gb(32, 32, 128, 131072), "GiB")
print("S8 Llama 3.1 8B weights (8.03B params, fp16):", round(8.03e9 * 2 / 2**30, 1), "GiB")
print("S8 per token, Llama 3.1 8B:", kv_cache_gb(32, 8, 128, 1) * 2**20, "KiB")
# -> 2.0 GiB ; 16.0 GiB ; 64.0 GiB ; 15.0 GiB weights ; 128 KiB per token
#    grouped-query attention (8 K/V heads shared by 32 query heads) = 4x smaller cache


# --------------------------------------------------------------------------
# S9 · PROBLEM: same chapter every request, but the prompt PREFIX changes -> no reuse
# Provider prompt caching (OpenAI automatic, Anthropic cache_control) reuses the KV of
# an EXACT matching prefix. A toy prefix cache shows why the order matters.
# --------------------------------------------------------------------------
class PrefixCache:
    def __init__(self):
        self.seen = []

    def reused(self, tokens):
        best = 0
        for old in self.seen:
            k = 0
            while k < min(len(old), len(tokens)) and old[k] == tokens[k]:
                k += 1
            best = max(best, k)
        self.seen.append(tokens)
        return best


SYSTEM = ["sys"] * 350
CHAPTER = ["ch"] * 7400


def tokens_bad(question, minute):
    return [f"time={minute}"] + SYSTEM + CHAPTER + [question]     # timestamp FIRST


def tokens_good(question, minute):
    return SYSTEM + CHAPTER + [f"time={minute}", question]        # stable part first


pc = PrefixCache()
pc.reused(tokens_bad("q1", "10:01"))
print("S9 bad order , tokens reused:", pc.reused(tokens_bad("q2", "10:02")))
pc = PrefixCache()
pc.reused(tokens_good("q1", "10:01"))
print("S9 good order, tokens reused:", pc.reused(tokens_good("q2", "10:02")))
# -> 0 / 7750

# Real API shape (not run here, needs a key):
# client.messages.create(model=..., max_tokens=512,
#     system=[{"type": "text", "text": SYSTEM_TEXT + CHAPTER_TEXT,
#              "cache_control": {"type": "ephemeral"}}],
#     messages=[{"role": "user", "content": question}])
# OpenAI: automatic for prompts of 1,024+ tokens; check usage.prompt_tokens_details.cached_tokens


# --------------------------------------------------------------------------
# S10 · PROBLEM: lost in the middle. SOLUTION: best chunks at the START and the END
# --------------------------------------------------------------------------
chunks = [f"c{i}" for i in range(1, 11)]          # sorted by relevance: c1 best ... c10 worst
by_page = ["c7", "c4", "c9", "c2", "c1", "c6", "c10", "c3", "c8", "c5"]
print("S10 page order: best chunk c1 at position", by_page.index("c1") + 1, "of 10")
# -> 5 of 10 (right in the middle)


def reorder(docs):                                # same idea as LangChain's LongContextReorder
    out = []
    for i, doc in enumerate(reversed(docs)):
        if i % 2 == 1:
            out.append(doc)
        else:
            out.insert(0, doc)
    return out


print("S10 reordered:", reorder(chunks))
# -> ['c2', 'c4', 'c6', 'c8', 'c10', 'c9', 'c7', 'c5', 'c3', 'c1']
#    best two (c1, c2) at the two ends, weakest (c9, c10) in the middle
# LangChain already ships this: LongContextReorder().transform_documents(docs)


# --------------------------------------------------------------------------
# Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
print("Q1 8K -> 32K tokens, attention scores grow by:", (32768 ** 2) // (8192 ** 2), "x")
print("Q2 KV cache, Llama 3.1 8B, 10 users x 32K tokens:",
      kv_cache_gb(32, 8, 128, 32768) * 10, "GiB")
print("Q3 reorder of [a, b, c, d]:", reorder(list("abcd")))
