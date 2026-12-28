"""
Gen AI Masterclass Ep 35 (Hindi) · LoRA and QLoRA
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.

1. Memory maths of full fine-tuning (7B and 65B) vs LoRA vs QLoRA.
2. Low-rank matrices: W + (alpha/r) * B @ A, and proof (SVD) that a real
   fine-tuning update is close to low-rank.
3. Exact LoRA parameter counts for Llama-2-7B (q,v at r=8 and all linear at r=16).
4. A tiny "pretrained" network fine-tuned on a new task: full fine-tuning vs LoRA,
   catastrophic forgetting, detaching the adapter, replay data, rank sweep.
5. Merging an adapter into W (zero extra inference cost) and unmerging it.
6. QLoRA pieces: 4-bit NF4 vs plain INT4 error, double quantization bits,
   LoRA trained on top of a 4-bit frozen base.

Only dependency: NumPy (pip install numpy). Runs on a laptop CPU in well under a
minute. Seeds are fixed, so counts and accuracies are repeatable on one machine
(they can move by a point between machines); timings depend on your CPU.
The real Hugging Face PEFT + bitsandbytes code is at the end (commented, needs a GPU).
"""
import time
import numpy as np

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()
GB = 1e9


# --------------------------------------------------------------------------
# S1 · The opening numbers: why full fine-tuning needs so much GPU memory
# --------------------------------------------------------------------------
def full_ft_bytes_per_param():
    weights = 2          # fp16 / bf16 weights
    grads = 2            # one gradient per weight, also 16-bit
    adam = 4 + 4         # Adam keeps two fp32 numbers per weight (momentum m, variance v)
    return weights + grads + adam                     # = 12 bytes, BEFORE activations


bpp = full_ft_bytes_per_param()
print("S1 full fine-tuning bytes per parameter (weights+grads+Adam):", bpp)
print("S1 65B model, full 16-bit fine-tuning:", round(65e9 * bpp / GB), "GB")   # 780 GB (QLoRA paper: >780 GB)
print("S1 that is how many 80 GB A100s:", round(65e9 * bpp / GB / 80, 2))

# QLoRA's Guanaco-65B: LoRA r=64 on all linear layers of LLaMA-65B. How much was trained?
h65, l65, f65 = 8192, 80, 22016                              # LLaMA-65B config
total65 = 2 * 32000 * h65 + l65 * (4 * h65 * h65 + 3 * h65 * f65 + 2 * h65) + h65
lora65 = l65 * 64 * (4 * (h65 + h65) + 3 * (h65 + f65))
print("S1 LLaMA-65B params:", f"{total65:,}", "| LoRA r=64 all linear:", f"{lora65:,}",
      "| frozen:", round(100 * (1 - lora65 / total65), 1), "%")          # ~98.8 % never trained


# --------------------------------------------------------------------------
# S3 · PROBLEM: Rohan wants to fine-tune a 7B model (Llama-2-7B shapes)
# --------------------------------------------------------------------------
HID, LAYERS, FFN, VOCAB = 4096, 32, 11008, 32000           # Llama-2-7B config


def llama7b_params():
    emb = VOCAB * HID
    attn = 4 * HID * HID                     # q, k, v, o projections
    mlp = 3 * HID * FFN                      # gate, up, down
    norms = 2 * HID
    head = VOCAB * HID
    return emb + LAYERS * (attn + mlp + norms) + HID + head


P7 = llama7b_params()
print("\nS3 Llama-2-7B parameters:", f"{P7:,}")                       # 6,738,415,616
print("S3 full fine-tuning memory:", round(P7 * bpp / GB, 1), "GB (+ activations)")   # ~80.9 GB
print("S3 fits on a 24 GB GPU?", P7 * bpp / GB < 24)
print("S3 one full fine-tuned copy on disk (fp16):", round(P7 * 2 / GB, 1), "GB")    # ~13.5 GB


# --------------------------------------------------------------------------
# S5 · SOLUTION idea: a low-rank update  W' = W + (alpha / r) * B @ A
# --------------------------------------------------------------------------
d = k = 4096
r = 8
print("\nS5 one 4096x4096 matrix, full update params:", f"{d * k:,}")     # 16,777,216
print("S5 LoRA r=8 params (B: d x r, A: r x k):", f"{r * (d + k):,}")    # 65,536
print("S5 fewer by:", d * k // (r * (d + k)), "x")                       # 256x

rng = np.random.default_rng(0)
dd, kk, rr = 256, 256, 8
W = rng.standard_normal((dd, kk)) * 0.02          # frozen pretrained weight
A = rng.standard_normal((rr, kk)) / np.sqrt(kk)   # A: small random
B = np.zeros((dd, rr))                            # B: ZEROS -> at step 0 nothing changes
alpha = 16
W_eff = W + (alpha / rr) * B @ A
print("S5 at init, W_eff == W ?", np.array_equal(W_eff, W))             # True
print("S5 rank of B@A can be at most r:", rr)


# --------------------------------------------------------------------------
# S6 · Exact LoRA counts for Llama-2-7B
# --------------------------------------------------------------------------
def lora_params(r, targets):
    shapes = {"q": (HID, HID), "k": (HID, HID), "v": (HID, HID), "o": (HID, HID),
              "gate": (HID, FFN), "up": (HID, FFN), "down": (FFN, HID)}
    return LAYERS * sum(r * (shapes[t][0] + shapes[t][1]) for t in targets)


qv8 = lora_params(8, ["q", "v"])
all16 = lora_params(16, ["q", "k", "v", "o", "gate", "up", "down"])
print("\nS6 LoRA r=8 on q,v:", f"{qv8:,}", "trainable =", round(100 * qv8 / P7, 4), "%")      # 4,194,304 = 0.0622 %
print("S6 LoRA r=16 on all 7 linear layers:", f"{all16:,}", "=", round(100 * all16 / P7, 3), "%")
print("S6 Adam + grads for the r=8 adapter:", round(qv8 * bpp / 1e6), "MB")
print("S6 adapter file (fp16):", round(qv8 * 2 / 1e6, 1), "MB vs full copy",
      round(P7 * 2 / GB, 1), "GB")
print("S6 base weights still needed in fp16:", round(P7 * 2 / GB, 1), "GB")


# --------------------------------------------------------------------------
# S7 · A tiny pretrained network, then Rohan's new task
# --------------------------------------------------------------------------
D, H, C = 32, 128, 6


def teacher(seed):
    Wt = np.random.default_rng(seed).standard_normal((D, C))
    return lambda x: np.argmax(x @ Wt, 1)


teach_old, teach_new = teacher(1), teacher(2)
shift = np.zeros(D)
shift[:8] = 2.0


def make(task, n, seed):
    x = np.random.default_rng(seed).standard_normal((n, D))
    if task == "new":                       # Rohan's data: different inputs, different answers
        x = x + shift
        return x, teach_new(x)
    return x, teach_old(x)                  # what the base model already knew


Xo, Yo = make("old", 8000, 10)
Xn, Yn = make("new", 4000, 11)
Xo_tr, Yo_tr, Xo_te, Yo_te = Xo[:6000], Yo[:6000], Xo[6000:], Yo[6000:]
Xn_tr, Yn_tr, Xn_te, Yn_te = Xn[:3000], Yn[:3000], Xn[3000:], Yn[3000:]
MATS = ("W1", "W2", "W3")


def init_net():
    g = np.random.default_rng(3)
    return {"W1": g.standard_normal((D, H)) * np.sqrt(2 / D), "b1": np.zeros(H),
            "W2": g.standard_normal((H, H)) * np.sqrt(2 / H), "b2": np.zeros(H),
            "W3": g.standard_normal((H, C)) * np.sqrt(2 / H), "b3": np.zeros(C)}


def forward(p, x):
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0)
    return h1, h2, h2 @ p["W3"] + p["b3"]


def loss_and_grads(p, x, y):
    h1, h2, logits = forward(p, x)
    logits = logits - logits.max(1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(1, keepdims=True)
    loss = -np.log(prob[np.arange(len(y)), y] + 1e-9).mean()
    dz = prob
    dz[np.arange(len(y)), y] -= 1
    dz /= len(y)
    g = {"W3": h2.T @ dz, "b3": dz.sum(0)}
    d2 = dz @ p["W3"].T * (h2 > 0)
    g["W2"], g["b2"] = h1.T @ d2, d2.sum(0)
    d1 = d2 @ p["W2"].T * (h1 > 0)
    g["W1"], g["b1"] = x.T @ d1, d1.sum(0)
    return loss, g


def accuracy(p, x, y):
    return round(100 * float((forward(p, x)[2].argmax(1) == y).mean()), 1)


class Adam:
    def __init__(self, params, lr):
        self.lr, self.t = lr, 0
        self.m = {n: np.zeros_like(v) for n, v in params.items()}
        self.v = {n: np.zeros_like(v) for n, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for n, g in grads.items():
            self.m[n] = 0.9 * self.m[n] + 0.1 * g
            self.v[n] = 0.999 * self.v[n] + 0.001 * g * g
            mh = self.m[n] / (1 - 0.9 ** self.t)
            vh = self.v[n] / (1 - 0.999 ** self.t)
            params[n] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def batches(X, Y, steps, seed, bs=256):
    g = np.random.default_rng(seed)
    for _ in range(steps):
        i = g.integers(0, len(X), bs)
        yield X[i], Y[i]


def full_finetune(p, X, Y, steps, seed, lr=2e-3):
    opt = Adam(p, lr)
    for xb, yb in batches(X, Y, steps, seed):
        _, g = loss_and_grads(p, xb, yb)
        opt.step(p, g)                       # EVERY weight changes
    return p


def n_params(p):
    return sum(v.size for v in p.values())


t = time.time()
base = full_finetune(init_net(), Xo_tr, Yo_tr, 5000, seed=5)
print("\nS7 base model (pretrained):  old-task acc", accuracy(base, Xo_te, Yo_te),
      "% | Rohan's task acc", accuracy(base, Xn_te, Yn_te), "%",
      f"({time.time() - t:.1f} s)")

# PROBLEM in code: full fine-tuning on Rohan's data only
full = full_finetune({n: v.copy() for n, v in base.items()}, Xn_tr, Yn_tr, 1500, seed=6)
print("S7 FULL fine-tune:           old-task acc", accuracy(full, Xo_te, Yo_te),
      "% | Rohan's task acc", accuracy(full, Xn_te, Yn_te), "%  <- catastrophic forgetting")
print("S7 full fine-tune trainable params:", n_params(base))

# Is the full update low-rank? (the LoRA paper's key observation)
dW2 = full["W2"] - base["W2"]
s = np.linalg.svd(dW2, compute_uv=False)
energy = np.cumsum(s ** 2) / np.sum(s ** 2)
print("S5 full-FT update dW2 is 128x128; energy in top 4 / 8 / 16 directions:",
      [round(100 * float(energy[i - 1]), 1) for i in (4, 8, 16)], "%")


# SOLUTION in code: LoRA. Base frozen, only A and B train.
def merged(p, lora, scale):
    """W_eff = W + scale * A_in @ B_out for each matrix (shapes follow x @ W)."""
    q = dict(p)
    if lora is not None:
        for m in MATS:
            q[m] = p[m] + scale * lora[m + "_down"] @ lora[m + "_up"]
    return q


def lora_finetune(base, X, Y, r, alpha, steps, seed, lr=2e-3):
    g = np.random.default_rng(seed)
    L = {}
    for m in MATS:
        n_in, n_out = base[m].shape
        L[m + "_down"] = g.standard_normal((n_in, r)) / np.sqrt(n_in)   # "A": random
        L[m + "_up"] = np.zeros((r, n_out))                              # "B": zeros
    scale = alpha / r
    opt = Adam(L, lr)
    for xb, yb in batches(X, Y, steps, seed):
        _, gW = loss_and_grads(merged(base, L, scale), xb, yb)          # base never updated
        gL = {}
        for m in MATS:                       # chain rule through W + scale * down @ up
            gL[m + "_down"] = scale * gW[m] @ L[m + "_up"].T
            gL[m + "_up"] = scale * L[m + "_down"].T @ gW[m]
        opt.step(L, gL)
    return L, scale


t = time.time()
lora8, sc8 = lora_finetune(base, Xn_tr, Yn_tr, r=8, alpha=16, steps=1500, seed=7)
with_adapter = merged(base, lora8, sc8)
print("S7 LoRA r=8, adapter ON:     old-task acc", accuracy(with_adapter, Xo_te, Yo_te),
      "% | Rohan's task acc", accuracy(with_adapter, Xn_te, Yn_te), "%",
      f"({time.time() - t:.1f} s)")
print("S7 LoRA trainable params:", n_params(lora8), "of", n_params(base))
print("S7 adapter OFF (base only):  old-task acc", accuracy(base, Xo_te, Yo_te),
      "%  <- base weights were never touched")

# SOLUTION for forgetting while the adapter is on: mix some old data back in (replay)
Xmix = np.vstack([Xn_tr, Xo_tr[:1000]])
Ymix = np.concatenate([Yn_tr, Yo_tr[:1000]])
lora_mix, scm = lora_finetune(base, Xmix, Ymix, r=8, alpha=16, steps=1500, seed=7)
mix = merged(base, lora_mix, scm)
print("S7 LoRA r=8 + 25% old data:  old-task acc", accuracy(mix, Xo_te, Yo_te),
      "% | Rohan's task acc", accuracy(mix, Xn_te, Yn_te), "%")


# --------------------------------------------------------------------------
# S8 · Rank r: how small can it be?
# --------------------------------------------------------------------------
print("\nS8 rank sweep (alpha = 2r), Rohan's task accuracy:")
for rk in (1, 2, 4, 8, 16, 32):
    Lr, scr = lora_finetune(base, Xn_tr, Yn_tr, r=rk, alpha=2 * rk, steps=1500, seed=7)
    print(f"   r={rk:<3} params={n_params(Lr):>6,}  acc={accuracy(merged(base, Lr, scr), Xn_te, Yn_te)}%")
print("S8 full fine-tune for comparison: params", f"{n_params(base):,}",
      " acc", accuracy(full, Xn_te, Yn_te), "%")


# --------------------------------------------------------------------------
# S9 · Merge the adapter: same output, zero extra cost at inference
# --------------------------------------------------------------------------
x = Xn_te[:500]
two_paths = forward(with_adapter, x)[2]                    # W x + scale * B A x (computed separately)


def forward_two_paths(p, L, scale, x):
    """What happens BEFORE merging: frozen path + adapter path, every layer."""
    h = x
    for i, m in enumerate(MATS, 1):
        z = h @ p[m] + scale * (h @ L[m + "_down"]) @ L[m + "_up"] + p[f"b{i}"]
        h = np.maximum(z, 0) if i < 3 else z
    return h


unmerged_out = forward_two_paths(base, lora8, sc8, x)
W_merged = {m: base[m] + sc8 * lora8[m + "_down"] @ lora8[m + "_up"] for m in MATS}
merged_net = {**base, **W_merged}
merged_out = forward(merged_net, x)[2]
print("\nS9 max |unmerged - merged| output diff:", f"{np.abs(unmerged_out - merged_out).max():.1e}")
print("S9 merged model has the same param count as base:", n_params(merged_net) == n_params(base))
unmerged_back = {m: W_merged[m] - sc8 * lora8[m + "_down"] @ lora8[m + "_up"] for m in MATS}
print("S9 unmerge restores base (allclose):",
      all(np.allclose(unmerged_back[m], base[m]) for m in MATS))


# --------------------------------------------------------------------------
# S10 · QLoRA: store the frozen base in 4-bit NF4
# --------------------------------------------------------------------------
# NF4: 16 levels placed at normal-distribution quantiles (values from bitsandbytes)
NF4 = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
                0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                0.7229568362236023, 1.0])
INT4 = np.arange(-7, 8) / 7.0                     # plain evenly spaced 4-bit levels (absmax)


def quantize(w, levels, block=64):
    """Blockwise absmax quantization: one fp32 scale per 64 weights, 4-bit code per weight."""
    flat = w.reshape(-1, block)
    absmax = np.abs(flat).max(1, keepdims=True)
    normed = flat / absmax                                        # now in [-1, 1]
    codes = np.abs(normed[..., None] - levels).argmin(-1).astype(np.uint8)   # 4-bit index
    return codes, absmax


def dequantize(codes, absmax, levels, shape):
    return (levels[codes] * absmax).reshape(shape)


wbig = np.random.default_rng(1).standard_normal((1024, 1024)) * 0.02   # LLM weights ~ normal
for name, lv in (("INT4 (even levels)", INT4), ("NF4  (normal levels)", NF4)):
    c, am = quantize(wbig, lv)
    err = np.abs(dequantize(c, am, lv, wbig.shape) - wbig).mean() / np.abs(wbig).mean()
    print(f"S10 {name}: mean error {100 * err:.2f}% of mean |w|")

# Memory per parameter
const_plain = 32 / 64                            # one fp32 absmax per 64 weights
const_double = 8 / 64 + 32 / (64 * 256)          # double quant: 8-bit absmax + fp32 per 256 blocks
print("S10 quantization constants: plain", const_plain, "bits/param, double-quant",
      round(const_double, 3), "bits/param")
print("S10 saved on a 65B model by double quant:", round(65e9 * (const_plain - const_double) / 8 / GB, 2), "GB")
print("S10 7B base in fp16:", round(P7 * 2 / GB, 1), "GB | in NF4 + double quant:",
      round(P7 * (4 + const_double) / 8 / GB, 1), "GB")
print("S10 65B base in NF4 + double quant:", round(65e9 * (4 + const_double) / 8 / GB, 1),
      "GB (+ adapters, activations, paged optimizer) -> fits a 48 GB GPU")

# QLoRA in the toy: freeze a 4-bit copy of the base, train LoRA on top (compute in float)
q_base = dict(base)
for m in MATS:
    c, am = quantize(base[m], NF4)
    q_base[m] = dequantize(c, am, NF4, base[m].shape)       # dequantized on the fly in real QLoRA
print("S10 4-bit base, old-task acc:", accuracy(q_base, Xo_te, Yo_te), "% (fp base",
      accuracy(base, Xo_te, Yo_te), "%)")
qlora, scq = lora_finetune(q_base, Xn_tr, Yn_tr, r=8, alpha=16, steps=1500, seed=7)
print("S10 QLoRA r=8, Rohan's task acc:", accuracy(merged(q_base, qlora, scq), Xn_te, Yn_te),
      "% | LoRA on fp base:", accuracy(with_adapter, Xn_te, Yn_te),
      "% | full fine-tune:", accuracy(full, Xn_te, Yn_te), "%")


# --------------------------------------------------------------------------
# S12 · Quiz checks
# --------------------------------------------------------------------------
print("\nS12 quiz 1: LoRA params for one 4096x4096 matrix at r=16:", 16 * (4096 + 4096))
print("S12 quiz 2: alpha=32, r=16 -> scale", 32 / 16)
print("S12 quiz 3: 13B model in 4-bit (no constants):", 13e9 * 4 / 8 / GB, "GB")
print(f"\nTotal run time: {time.time() - T0:.1f} s")


# --------------------------------------------------------------------------
# The real thing: Hugging Face transformers + peft + bitsandbytes (QLoRA)
# NOT run here (needs an NVIDIA GPU and a model download). Documented APIs.
# --------------------------------------------------------------------------
# import torch
# from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
#
# bnb = BitsAndBytesConfig(load_in_4bit=True,
#                          bnb_4bit_quant_type="nf4",          # NormalFloat4
#                          bnb_4bit_use_double_quant=True,     # quantize the constants too
#                          bnb_4bit_compute_dtype=torch.bfloat16)
# model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf",
#                                              quantization_config=bnb, device_map="auto")
# model = prepare_model_for_kbit_training(model)
# cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
#                  target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
# model = get_peft_model(model, cfg)
# model.print_trainable_parameters()     # trainable params: 4,194,304 || ... || trainable%: ~0.06
# args = TrainingArguments(output_dir="rohan-lora", optim="paged_adamw_8bit",   # paged optimizer
#                          per_device_train_batch_size=4, learning_rate=2e-4, bf16=True)
# ... train with transformers.Trainer / trl.SFTTrainer ...
# model.save_pretrained("rohan-lora")    # saves ONLY the adapter (a few MB)
# merged = model.merge_and_unload()      # for serving: fold B@A into W (fp16 base)
