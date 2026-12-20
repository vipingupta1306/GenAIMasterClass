"""
Gen AI Masterclass Ep 30 (Hindi) · Scaling laws: parameters, data, compute
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.
Plain Python 3 (only the math module). Runs instantly, no GPU, no API key.
Numbers in the comments are the exact outputs of this file.

Sources of the constants (see README.md):
- H100 SXM peak dense BF16: ~989 TFLOPS (NVIDIA spec sheet)
- Training compute C ~= 6 * N * D (Kaplan et al. 2020)
- GPT-3: 175B parameters, 300B tokens, 3.14e23 FLOPs (Brown et al. 2020)
- Kaplan power law L(N) = (Nc / N) ** 0.076, Nc = 8.8e13 (non-embedding params)
- Chinchilla fitted loss L(N, D) = E + A / N**alpha + B / D**beta,
  E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28 (Hoffmann et al. 2022)
- Gopher 280B on 300B tokens, Chinchilla 70B on 1.4T tokens (Hoffmann et al. 2022)
"""
import math


def sci(x):
    """Print big numbers like 2.73e+21."""
    return f"{x:.2e}"


# --------------------------------------------------------------------------
# S3 · PROBLEM: Rohan plans his GPU budget with the spec-sheet number
# Budget: 8 x H100 rented for 10 days. Compute is counted in FLOPs
# (floating point operations: one multiply or one add).
# --------------------------------------------------------------------------
H100_PEAK = 989e12          # FLOPs per second, dense BF16, from the spec sheet
GPUS = 8
DAYS = 10
SECONDS = DAYS * 24 * 3600

budget_peak = GPUS * H100_PEAK * SECONDS
print("S3 budget at spec-sheet peak:", sci(budget_peak), "FLOPs")
# -> 6.84e+21  (BUG: assumes every GPU runs at 100% every second)

# SOLUTION: multiply by MFU (model FLOPs utilization) = useful work / peak.
# Data loading, GPU-to-GPU communication and memory reads eat the rest.
MFU = 0.40                  # assumption: large training runs often land around 40%
budget = budget_peak * MFU
print("S3 real budget with MFU 40%:", sci(budget), "FLOPs")
# -> 2.73e+21
print("S3 a run planned for 10 days at peak really takes:", DAYS / MFU, "days")
# -> 25.0 days


def measured_mfu(tokens_per_sec, n_params, gpus=GPUS, peak=H100_PEAK):
    """Measure MFU from a short trial run instead of guessing it."""
    return tokens_per_sec * 6 * n_params / (gpus * peak)


# Illustrative trial run: a 3B model on 8 x H100 processes 176,000 tokens/s
print(f"S3 measured MFU: {measured_mfu(176_000, 3e9):.0%}")
# -> 40%


# --------------------------------------------------------------------------
# S4 · How many FLOPs does one training run eat?  C ~= 6 * N * D
# forward pass : 2 FLOPs per parameter per token (one multiply + one add)
# backward pass: about 2x the forward = 4 FLOPs
# total        : 6 FLOPs per parameter per token
# --------------------------------------------------------------------------
def train_flops(n_params, n_tokens):
    return 6 * n_params * n_tokens


print("S4 GPT-3 (175B params, 300B tokens):", sci(train_flops(175e9, 300e9)), "FLOPs")
# -> 3.15e+23   (the GPT-3 paper reports 3.14e+23)


def tokens_for(budget_flops, n_params):
    """Turn the formula around: how many tokens can this budget train?"""
    return budget_flops / (6 * n_params)


# --------------------------------------------------------------------------
# S5 · PROBLEM (developer ki soch): "budget tay hai, sabse bada model lo"
# --------------------------------------------------------------------------
N_BIG = 13e9
D_BIG = tokens_for(budget, N_BIG)
print("S5 13B model gets", round(D_BIG / 1e9, 1), "B tokens =",
      round(D_BIG / N_BIG, 1), "tokens per parameter")
# -> 35.1 B tokens = 2.7 tokens per parameter  (big notebook, little reading)


# --------------------------------------------------------------------------
# S7 · Power law (Kaplan et al. 2020): loss falls as a straight line on log-log
# --------------------------------------------------------------------------
def kaplan_loss(n_params, nc=8.8e13, alpha=0.076):
    return (nc / n_params) ** alpha


prev = None
for n in (1e9, 1e10, 1e11):
    loss = kaplan_loss(n)
    drop = "" if prev is None else f"  ({(1 - loss / prev) * 100:.0f}% lower)"
    print(f"S7 {n / 1e9:>5.0f}B params -> loss {loss:.3f}{drop}")
    prev = loss
# ->     1B params -> loss 2.376
# ->    10B params -> loss 1.994  (16% lower)
# ->   100B params -> loss 1.674  (16% lower)
# Every 10x model = the same ~16% drop: predictable, but each step costs 10x.


def kaplan_loss_data(n_tokens, dc=5.4e13, alpha=0.095):
    return (dc / n_tokens) ** alpha


print(f"S7 10x more tokens -> loss {(1 - kaplan_loss_data(1e11) / kaplan_loss_data(1e10)) * 100:.0f}% lower")
# -> 20% lower


# --------------------------------------------------------------------------
# S8 · SOLUTION: Chinchilla (Hoffmann et al. 2022)
# Double the compute -> grow parameters AND tokens equally (~20 tokens / param)
# C = 6 * N * D and D = 20 * N  ->  C = 120 * N**2  ->  N = sqrt(C / 120)
# --------------------------------------------------------------------------
def chinchilla_plan(budget_flops, tokens_per_param=20):
    n = math.sqrt(budget_flops / (6 * tokens_per_param))
    return n, tokens_per_param * n


N_OPT, D_OPT = chinchilla_plan(budget)
print(f"S8 Chinchilla plan: {N_OPT / 1e9:.1f}B params on {D_OPT / 1e9:.0f}B tokens")
# -> 4.8B params on 95B tokens


def chinchilla_loss(n, d, E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28):
    """The fitted loss formula from the Chinchilla paper (approach 3)."""
    return E + A / n ** alpha + B / d ** beta


print(f"S8 loss  13B on 35B tokens : {chinchilla_loss(N_BIG, D_BIG):.3f}")
print(f"S8 loss 4.8B on 95B tokens : {chinchilla_loss(N_OPT, D_OPT):.3f}")
# -> 2.296 vs 2.244 : smaller model, lower loss, SAME compute

# The opening story checked with the same formula:
print(f"S8 Gopher     280B on 300B : loss {chinchilla_loss(280e9, 300e9):.3f}")
print(f"S8 Chinchilla  70B on 1.4T : loss {chinchilla_loss(70e9, 1.4e12):.3f}")
# -> 1.993 vs 1.937 : the 4x smaller model wins


# --------------------------------------------------------------------------
# S9 · Hidden detail: Chinchilla saves TRAINING compute, not SERVING compute
# Inference costs about 2 * N FLOPs per generated token, for every user, forever.
# --------------------------------------------------------------------------
def infer_flops_per_token(n_params):
    return 2 * n_params


print("S9 Llama 3 8B tokens per param:", 15e12 / 8e9,
      "| vs Chinchilla's 20:", round(15e12 / 8e9 / 20), "x more")
# -> 1875.0 | 94 x more   (Meta: "over 15T tokens")
print("S9 FLOPs per token  70B:", sci(infer_flops_per_token(70e9)),
      " 8B:", sci(infer_flops_per_token(8e9)),
      " ->", infer_flops_per_token(70e9) / infer_flops_per_token(8e9), "x cheaper")
# -> 1.40e+11  vs 1.60e+10  -> 8.75 x cheaper per token

# Near the optimum the loss curve is FLAT, so going smaller costs very little:
for n in (13e9, 7e9, N_OPT, 3e9, 1e9):
    d = tokens_for(budget, n)
    print(f"S9 {n / 1e9:>4.1f}B on {d / 1e9:>4.0f}B tokens -> loss {chinchilla_loss(n, d):.3f}")
# -> 13.0B on   35B tokens -> loss 2.296
# ->  7.0B on   65B tokens -> loss 2.258
# ->  4.8B on   95B tokens -> loss 2.244
# ->  3.0B on  152B tokens -> loss 2.237
# ->  1.0B on  456B tokens -> loss 2.267
# 3B..7B are within 1% of each other. Rohan picks 3B for cheap serving:
print("S9 serving 3B vs 4.8B:", round(N_OPT / 3e9, 1), "x cheaper per token")
# -> 1.6 x cheaper per token

# Data is a budget too: Rohan has only 40B tokens of clean Hindi + science text.
UNIQUE_TOKENS = 40e9
epochs = tokens_for(budget, 3e9) / UNIQUE_TOKENS
print(f"S9 epochs over his data: {epochs:.1f}  (<= ~4 is almost as good as fresh data)")
# -> 3.8  (Muennighoff et al. 2023: up to ~4 epochs of repeats ~= unique data)


# --------------------------------------------------------------------------
# S10 · Emergent abilities: real jump, or a metric effect?
# PROBLEM: Rohan's eval uses exact match on a 5-digit answer (all right = 1, else 0)
# Toy, illustrative per-digit accuracy that rises SMOOTHLY with model size:
# --------------------------------------------------------------------------
sizes_b = [0.1, 0.3, 1, 3, 10, 30, 100]                    # billions of params
per_digit = [0.30, 0.42, 0.55, 0.68, 0.80, 0.89, 0.95]     # smooth

for s, p in zip(sizes_b, per_digit):
    exact = p ** 5                                         # all 5 digits right
    print(f"S10 {s:>5}B  per-digit {p:.0%}  exact-match {exact:6.1%}")
# -> 0.1B per-digit 30% exact-match 0.2%   ... 100B per-digit 95% exact-match 77.4%
# Exact match looks like "zero, zero, zero, JUMP"; per-digit was smooth all along.
# SOLUTION: track a continuous metric (per-digit / per-token accuracy, log-prob)
# next to exact match, so the next size can be predicted.


# --------------------------------------------------------------------------
# Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
n1, d1 = chinchilla_plan(1e21)
n4, d4 = chinchilla_plan(4e21)
print("Q1 4x compute -> params x", round(n4 / n1, 2), ", tokens x", round(d4 / d1, 2))
print("Q2 1B params on 20B tokens:", sci(train_flops(1e9, 20e9)), "FLOPs")
print("Q3 per-token 90%, 10-token answer, exact match:", f"{0.9 ** 10:.1%}")
