"""
Gen AI Masterclass Ep 37 (Hindi) · Running models locally
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.

1. Memory maths: parameters x bytes per parameter (FP32 / FP16 / INT8 / INT4),
   and why tokens per second is limited by memory bandwidth.
2. Quantization from scratch: absmax INT8 / INT4, the outlier problem,
   block-wise scales as the solution, FP16 overflow vs BF16.
3. How low can you go? A toy network quantized to 8 / 6 / 4 / 3 / 2 bits.
4. GGUF: bits per weight of Q8_0 / Q4_0 / Q4_K, file sizes, reading a GGUF header.
5. Ollama: the local API call, tokens per second, and the one-line base_url switch
   (needs Ollama running; skipped gracefully if it is not).
6. Serving many users: KV-cache bytes per token, the naive "reserve max length"
   problem, a PagedAttention-style block allocator (block table, prefix sharing),
   and continuous batching vs static batching.
7. vLLM: the real serve / LLM(...) code (commented, needs an NVIDIA GPU).
8. Quiz checks (answers in the pinned comment).

Only dependency: NumPy (pip install numpy). Runs on a laptop CPU in seconds.
Seeds are fixed, so the numbers are repeatable on one machine (they can move a
little between machines); timings depend on your CPU.
"""
import json
import struct
import time
import urllib.error
import urllib.request

import numpy as np

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()
GB = 1e9


# --------------------------------------------------------------------------
# S1 · The opening numbers: how big is a model file?
# --------------------------------------------------------------------------
def llama_params(hidden, layers, ffn, vocab, heads, kv_heads):
    head_dim = hidden // heads
    emb = vocab * hidden                                   # input embedding
    attn = 2 * hidden * hidden + 2 * hidden * kv_heads * head_dim   # q,o + k,v (GQA-aware)
    mlp = 3 * hidden * ffn                                 # gate, up, down
    norms = 2 * hidden
    return 2 * emb + layers * (attn + mlp + norms) + hidden    # untied output head


P7 = llama_params(4096, 32, 11008, 32000, 32, 32)          # Llama-2-7B
P70 = llama_params(8192, 80, 28672, 32000, 64, 8)          # Llama-2-70B (grouped-query attention)
print("S1 Llama-2-7B params :", f"{P7:,}")                  # 6,738,415,616
print("S1 Llama-2-70B params:", f"{P70:,}")

BYTES = {"FP32": 4.0, "FP16": 2.0, "INT8": 1.0, "INT4": 0.5}      # bytes per parameter
for name, b in BYTES.items():
    print(f"S1 {name}: 7B = {P7 * b / GB:6.1f} GB | 70B = {P70 * b / GB:6.1f} GB")
print("S1 70B in FP16 fits one 80 GB GPU?", P70 * 2 / GB < 80)       # False
print("S1 70B at 4.84 bits/weight (Q4_K_M):", round(P70 * 4.84 / 8 / GB, 1), "GB")

# --------------------------------------------------------------------------
# S3 · PROBLEM: Rohan's laptop has 16 GB RAM. Does the model fit? How fast is it?
# --------------------------------------------------------------------------
LAPTOP_RAM = 16
for name, b in BYTES.items():
    fits = P7 * b / GB < LAPTOP_RAM * 0.75                # keep ~25% for OS + KV cache
    print(f"S3 7B {name}: {P7 * b / GB:5.1f} GB -> fits a {LAPTOP_RAM} GB laptop (75% usable)? {fits}")

# Decoding reads EVERY weight once per generated token, so memory bandwidth sets the speed:
#   tokens/s  <=  memory bandwidth / model size in bytes      (an upper bound)
BANDWIDTH = 100e9                                          # 100 GB/s: assumed laptop-class number
for name, b in BYTES.items():
    print(f"S3 7B {name}: at most {BANDWIDTH / (P7 * b):5.1f} tokens/s on {BANDWIDTH / GB:.0f} GB/s")


# --------------------------------------------------------------------------
# S5 · Quantization from scratch: absmax
# --------------------------------------------------------------------------
def quantize_absmax(w, bits):
    """One scale for the WHOLE tensor. q is a small integer, scale is one float."""
    qmax = 2 ** (bits - 1) - 1                             # 127 for INT8, 7 for INT4
    scale = np.abs(w).max() / qmax
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return q, scale


def dequantize(q, scale):
    return q.astype(np.float32) * scale


rng = np.random.default_rng(0)
W = rng.normal(0, 0.02, (1024, 1024)).astype(np.float32)   # a well-behaved weight matrix
W_out = W.copy()
W_out.flat[rng.choice(W.size, 8, replace=False)] = 1.0     # 8 outliers, 50x the typical weight


def err(w, w_hat):                                         # mean abs error / mean |w|, in %
    return 100 * np.abs(w - w_hat).mean() / np.abs(w).mean()


for bits in (8, 4):
    q, s = quantize_absmax(W, bits)
    print(f"S5 per-tensor INT{bits}, normal weights : error {err(W, dequantize(q, s)):6.2f}%")
for bits in (8, 4):
    q, s = quantize_absmax(W_out, bits)
    print(f"S5 per-tensor INT{bits}, 8 outliers      : error {err(W_out, dequantize(q, s)):6.2f}%  <- one big value ruins the scale")


# SOLUTION: block-wise scales. Every block of 64 weights gets its OWN scale.
def quantize_blockwise(w, bits, block=64):
    flat = w.reshape(-1, block)
    qmax = 2 ** (bits - 1) - 1
    scales = np.abs(flat).max(axis=1, keepdims=True) / qmax
    scales[scales == 0] = 1.0
    q = np.clip(np.round(flat / scales), -qmax, qmax).astype(np.int8)
    return q, scales


def dequantize_blockwise(q, scales, shape):
    return (q.astype(np.float32) * scales).reshape(shape)


for bits in (8, 4):
    q, s = quantize_blockwise(W_out, bits, 64)
    print(f"S5 block-wise (64) INT{bits}, 8 outliers : error {err(W_out, dequantize_blockwise(q, s, W_out.shape)):6.2f}%")
print("S5 cost of the block scales (fp16 per 64 weights):", 16 / 64, "extra bits per weight")

# Output error of a layer: y = W @ x
x = rng.normal(0, 1, 1024).astype(np.float32)
y = W_out @ x
for label, w_hat in (
    ("per-tensor INT4", dequantize(*quantize_absmax(W_out, 4))),
    ("block-wise INT4", dequantize_blockwise(*quantize_blockwise(W_out, 4, 64), W_out.shape)),
):
    print(f"S5 layer output error, {label}: {100 * np.linalg.norm(y - w_hat @ x) / np.linalg.norm(y):5.2f}%")

# --- FP16 vs BF16: the number FORMAT is a quantization choice too
big = np.float32(70000.0)
with np.errstate(over="ignore"):
    print("S5 FP16 can hold at most", np.finfo(np.float16).max, "| 70000 as FP16 ->", np.float16(big))   # inf


def to_bf16(a):                                            # BF16 = top 16 bits of FP32
    a = np.asarray(a, dtype=np.float32)
    return (a.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


print("S5 70000 as BF16 ->", to_bf16(big), "(same range as FP32, fewer mantissa bits)")
w16 = W.astype(np.float16).astype(np.float32)
print("S5 normal weights FP32 -> FP16 error:", f"{err(W, w16):.4f}%", "| -> BF16:", f"{err(W, to_bf16(W)):.4f}%")


# --------------------------------------------------------------------------
# S6 · How low can you go? A toy classifier quantized to fewer and fewer bits
# --------------------------------------------------------------------------
def make_data(n, rng, centers):
    y = rng.integers(0, 10, n)
    return (centers[y] + rng.normal(0, 2.0, (n, 32))).astype(np.float32), y


rng = np.random.default_rng(1)
centers = rng.normal(0, 1.0, (10, 32))
Xtr, ytr = make_data(4000, rng, centers)
Xte, yte = make_data(2000, rng, centers)


def forward(p, X):
    h1 = np.maximum(0, X @ p["W1"] + p["b1"])
    h2 = np.maximum(0, h1 @ p["W2"] + p["b2"])
    return h1, h2, h2 @ p["W3"] + p["b3"]


def init(rng):
    d = [32, 256, 256, 10]
    p = {}
    for i in range(3):
        p[f"W{i + 1}"] = (rng.normal(0, np.sqrt(2 / d[i]), (d[i], d[i + 1]))).astype(np.float32)
        p[f"b{i + 1}"] = np.zeros(d[i + 1], np.float32)
    return p


def train(p, X, y, steps=300, lr=0.01):                    # full-batch Adam
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    Y = np.eye(10, dtype=np.float32)[y]
    for t in range(1, steps + 1):
        h1, h2, logit = forward(p, X)
        e = np.exp(logit - logit.max(1, keepdims=True))
        d3 = (e / e.sum(1, keepdims=True) - Y) / len(X)
        g = {"W3": h2.T @ d3, "b3": d3.sum(0)}
        d2 = (d3 @ p["W3"].T) * (h2 > 0)
        g.update(W2=h1.T @ d2, b2=d2.sum(0))
        d1 = (d2 @ p["W2"].T) * (h1 > 0)
        g.update(W1=X.T @ d1, b1=d1.sum(0))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
    return p


def accuracy(p, X, y):
    return 100 * (forward(p, X)[2].argmax(1) == y).mean()


model = train(init(np.random.default_rng(2)), Xtr, ytr)
print("S6 FP32 test accuracy:", f"{accuracy(model, Xte, yte):.1f}%")


def quantize_model(p, bits, block=32):
    out = dict(p)
    for k in ("W1", "W2", "W3"):
        pad = (-p[k].size) % block
        flat = np.pad(p[k].reshape(-1), (0, pad)).reshape(-1, block)
        q, s = quantize_blockwise(flat, bits, block)
        out[k] = dequantize_blockwise(q, s, flat.shape).reshape(-1)[: p[k].size].reshape(p[k].shape)
    return out


for bits in (8, 6, 4, 3, 2):
    print(f"S6 {bits}-bit weights (block 32): test accuracy {accuracy(quantize_model(model, bits), Xte, yte):5.1f}%")


# --------------------------------------------------------------------------
# S7 · GGUF: the file format llama.cpp and Ollama use. Bits per weight, file size.
# --------------------------------------------------------------------------
def bpw_block(weights_per_block, quant_bits, extra_bits):
    return (weights_per_block * quant_bits + extra_bits) / weights_per_block


BPW = {
    "Q8_0": bpw_block(32, 8, 16),                          # 32 int8 + one fp16 scale
    "Q5_0": bpw_block(32, 5, 16),
    "Q4_0": bpw_block(32, 4, 16),                          # 32 int4 + one fp16 scale
    "Q4_K": bpw_block(256, 4, 8 * 6 + 8 * 6 + 2 * 16),     # super-block of 256: 8 sub-blocks with 6-bit scale + 6-bit min, 2 fp16
}
for name, bpw in BPW.items():
    print(f"S7 {name}: {bpw:.2f} bits/weight -> Llama-2-7B file ~ {P7 * bpw / 8 / GB:.2f} GB")
print("S7 Q4_K_M mixes Q4_K and Q6_K layers: about 4.84 bits/weight ->", round(P7 * 4.84 / 8 / GB, 2), "GB")
print("S7 FP16 file for comparison:", round(P7 * 16 / 8 / GB, 2), "GB")


def read_gguf_header(path):
    """A GGUF file starts with: magic 'GGUF', version u32, tensor_count u64, metadata_kv_count u64 (little-endian)."""
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
    assert magic == b"GGUF", "not a GGUF file"
    return {"version": version, "tensors": n_tensors, "metadata_keys": n_kv}


with open("/tmp/_demo.gguf", "wb") as f:                   # a fake 24-byte header, only to show the layout
    f.write(struct.pack("<4sIQQ", b"GGUF", 3, 291, 25))
print("S7 header of a GGUF file:", read_gguf_header("/tmp/_demo.gguf"))     # a real 7B model: 291 tensors


# --------------------------------------------------------------------------
# S8 · Ollama: call the local model from Python (needs Ollama running)
#   shell:  ollama pull llama3.2   then   ollama run llama3.2
# --------------------------------------------------------------------------
def ask_ollama(prompt, model="llama3.2", host="http://localhost:11434"):
    body = json.dumps({"model": model, "stream": False,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(f"{host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    tok_s = out["eval_count"] / (out["eval_duration"] / 1e9)       # durations are in nanoseconds
    return out["message"]["content"], tok_s


try:
    text, tok_s = ask_ollama("Explain Newton's second law in simple Hinglish.")
    print("S8 answer:", text[:120].replace("\n", " "), "...")
    print(f"S8 measured speed: {tok_s:.1f} tokens/s (compare with the bandwidth bound from S3)")
except (urllib.error.URLError, OSError):
    print("S8 Ollama is not running here, skipped. Install it from ollama.com, run `ollama pull llama3.2`, then re-run.")

# PROBLEM (cloud): every student question leaves the school and costs money
#   client = OpenAI(api_key="sk-...")                          # base_url = api.openai.com
# SOLUTION (local): the SAME client code, one line changed; nothing leaves the laptop
#   client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # key is required but ignored
#   client.chat.completions.create(model="llama3.2", messages=[{"role": "user", "content": "Hi"}])


# --------------------------------------------------------------------------
# S9 · PROBLEM: serving many users. The KV cache decides how many fit on one GPU.
# --------------------------------------------------------------------------
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_value      # 2 = keys AND values


KV7 = kv_bytes_per_token(32, 32, 128)                      # Llama-2-7B: no grouped-query attention
KV70 = kv_bytes_per_token(80, 8, 128)                      # Llama-2-70B: 8 KV heads
print("S9 KV cache per token: 7B =", f"{KV7:,}", "bytes | 70B =", f"{KV70:,}", "bytes")
print("S9 one 4096-token chat, 7B:", round(4096 * KV7 / GB, 2), "GB | 1,000 tokens:", round(1000 * KV7 / GB, 3), "GB")

GPU_GB, UTIL, MAX_LEN, BLOCK = 80, 0.90, 4096, 16
kv_budget = GPU_GB * GB * UTIL - P7 * 2                    # 90% of an 80 GB GPU minus FP16 weights
print("S9 GPU memory left for the KV cache:", round(kv_budget / GB, 1), "GB")

# NAIVE: reserve MAX_LEN tokens of KV cache for every request, up front, contiguous.
naive_slots = int(kv_budget // (MAX_LEN * KV7))
print("S9 naive: every request reserves", round(MAX_LEN * KV7 / GB, 2), "GB ->", naive_slots, "requests at once")

rng = np.random.default_rng(3)
lengths = np.clip(rng.lognormal(5.6, 0.7, 5000), 20, MAX_LEN).astype(int)    # real chats: mostly short
print("S9 real tokens per request: mean", int(lengths.mean()), "| median", int(np.median(lengths)),
      f"| naive memory actually used: {100 * lengths.mean() / MAX_LEN:.1f}%")


# SOLUTION: PagedAttention idea. KV cache in small fixed blocks, handed out on demand,
# tracked in a block table (just like virtual memory pages in an operating system).
class BlockAllocator:
    def __init__(self, num_blocks, block_size=BLOCK):
        self.block_size = block_size
        self.free = list(range(num_blocks))
        self.ref = {}                                      # block id -> how many sequences use it
        self.table = {}                                    # seq id -> list of block ids (the block table)
        self.length = {}                                   # seq id -> tokens stored

    def add_token(self, seq):
        n = self.length.get(seq, 0)
        if n % self.block_size == 0:                       # last block full (or first token): take a new block
            if not self.free:
                return False                               # out of memory: caller must wait / preempt
            b = self.free.pop()
            self.table.setdefault(seq, []).append(b)
            self.ref[b] = 1
        self.length[seq] = n + 1
        return True

    def fork(self, parent, child):                         # share the parent's blocks (e.g. a system prompt)
        self.table[child] = list(self.table[parent])
        self.length[child] = self.length[parent]
        for b in self.table[child]:
            self.ref[b] += 1

    def release(self, seq):
        for b in self.table.pop(seq):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)
        self.length.pop(seq)


num_blocks = int(kv_budget // (BLOCK * KV7))
print("S9 paged:", f"{num_blocks:,}", "blocks of", BLOCK, "tokens =", round(BLOCK * KV7 / 1e6, 2), "MB each")
alloc, active, used_tokens = BlockAllocator(num_blocks), 0, 0
for i, L in enumerate(lengths):                            # admit requests until memory is full
    ok = True
    for _ in range(L):
        if not alloc.add_token(i):
            ok = False
            break
    if not ok:
        alloc.release(i)
        break
    active += 1
    used_tokens += L
held = num_blocks - len(alloc.free)
print(f"S9 paged: {active} requests at once (naive: {naive_slots}), "
      f"{100 * used_tokens / (held * BLOCK):.1f}% of the held blocks hold real tokens")

# Prefix sharing: three requests with the same 500-token system prompt
a = BlockAllocator(1000)
for _ in range(500):
    a.add_token("sys")
a.fork("sys", "r1"); a.fork("sys", "r2"); a.fork("sys", "r3")
print("S9 shared system prompt: blocks in use =", 1000 - len(a.free), "(without sharing:", 4 * -(-500 // BLOCK), ")")


# --------------------------------------------------------------------------
# S10 · Continuous batching vs static batching (decode steps, equal cost per step)
# --------------------------------------------------------------------------
def static_steps(out_lens, slots):
    steps = 0
    for i in range(0, len(out_lens), slots):               # a batch finishes only when its LONGEST request does
        steps += max(out_lens[i:i + slots])
    return steps


def continuous_steps(out_lens, slots):
    queue, running, steps = list(out_lens), [], 0
    while queue or running:
        while queue and len(running) < slots:              # a free slot is refilled immediately
            running.append(queue.pop(0))
        running = [r - 1 for r in running if r - 1 > 0]
        steps += 1
    return steps


out_lens = [int(x) for x in np.random.default_rng(4).integers(20, 400, 64)]
s, c = static_steps(out_lens, 8), continuous_steps(out_lens, 8)
print(f"S10 64 requests, 8 slots: static batching {s} steps | continuous batching {c} steps | {s / c:.2f}x faster")
print("S10 GPU slot utilization: static", f"{100 * sum(out_lens) / (s * 8):.0f}%", "| continuous", f"{100 * sum(out_lens) / (c * 8):.0f}%")


# --------------------------------------------------------------------------
# S11 · vLLM: the real code (NOT run here: needs an NVIDIA GPU + a model download)
# --------------------------------------------------------------------------
#   shell:   pip install vllm
#            vllm serve meta-llama/Llama-2-7b-chat-hf --max-model-len 4096 --gpu-memory-utilization 0.90
#   -> an OpenAI-compatible server on http://localhost:8000/v1 (default port 8000)
#
#   from openai import OpenAI
#   client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")   # SAME client as Ollama / cloud
#   client.chat.completions.create(model="meta-llama/Llama-2-7b-chat-hf",
#                                  messages=[{"role": "user", "content": "Newton's second law?"}])
#
#   # or offline, inside Python:
#   from vllm import LLM, SamplingParams
#   llm = LLM(model="meta-llama/Llama-2-7b-chat-hf", gpu_memory_utilization=0.90, max_model_len=4096)
#   outs = llm.generate(["Explain Newton's second law."], SamplingParams(temperature=0.7, max_tokens=200))
#
#   # a pre-quantized (AWQ, 4-bit) checkpoint saves memory for weights AND leaves more room for KV cache:
#   llm = LLM(model="TheBloke/Llama-2-7B-AWQ", quantization="awq")


def pick_runtime(users, has_nvidia_gpu):
    if users <= 5:
        return "Ollama / llama.cpp with a GGUF Q4_K_M file (laptop, privacy, simple)"
    if has_nvidia_gpu:
        return "vLLM (PagedAttention + continuous batching) on the GPU"
    return "rent a GPU first: a laptop cannot serve many users"


print("S11 Rohan, 1 teacher on a laptop :", pick_runtime(1, False))
print("S11 Rohan, 300 students at once  :", pick_runtime(300, True))


# --------------------------------------------------------------------------
# Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
print("Quiz 1: 13B model in INT8 =", 13e9 * 1 / GB, "GB")
print("Quiz 2: 7B Q4_0 on 200 GB/s -> at most", round(200e9 / (P7 * BPW["Q4_0"] / 8), 1), "tokens/s")
print("Quiz 3: KV cache for 1,000 tokens (7B) =", round(1000 * KV7 / GB, 3), "GB")
print(f"Done in {time.time() - T0:.1f} s")
