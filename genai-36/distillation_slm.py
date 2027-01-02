"""
Gen AI Masterclass Ep 36 (Hindi) · Knowledge distillation and small models
Every code snippet from the video, in video order: PROBLEM first, then SOLUTION.

1. The size problem: why a big model is hard to ship (parameters, memory, speed).
2. Hard labels throw information away: the teacher's soft targets ("dark knowledge").
3. Temperature: softmax(z / T), and what it reveals.
4. The distillation loss  alpha*CE(hard) + (1-alpha)*T^2*KL(teacher_T || student_T),
   with a numerical gradient check and the T^2 "hidden detail".
5. Experiment: tiny student with hard labels vs distilled student (same inputs),
   then distilled from teacher's soft outputs on lots of unlabeled data,
   then black-box distillation (only the teacher's final answers, like an API).
6. Student size sweep, and temperature sweep.
7. Small language models: train small models on MORE tokens (tokens per parameter).
8. On-device AI: weights memory, and tokens/s ceiling from memory bandwidth.
9. The real Hugging Face distillation loss (commented, not run here).

Only dependency: NumPy (pip install numpy). Runs on a laptop CPU in about a minute.
Seeds are fixed, so numbers are repeatable on one machine (they can move by a point
on another CPU); timings depend on your machine.
The toy "teacher" and "student" are small MLPs on synthetic data: they show the
behaviour with real numbers, not LLM-scale quality.
"""
import time
import numpy as np

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()
GB = 1e9


# --------------------------------------------------------------------------
# S1 · PROBLEM: the best model is too big to ship
# --------------------------------------------------------------------------
def weights_gb(params, bits):
    return params * bits / 8 / GB


print("S1 7B model in 16-bit :", round(weights_gb(7e9, 16), 1), "GB of weights")      # 14.0 GB
print("S1 phone RAM (typical flagship):  8 GB, and the OS + apps already use half")
print("S1 fits? ->", weights_gb(7e9, 16) < 4)                                          # False


# --------------------------------------------------------------------------
# A tiny world for the experiments: 8 classes in two families
#   animals : cat, dog, fox, wolf      vehicles: car, truck, bus, van
# Each class has 3 different "looks" (so a tiny model cannot just draw 8 straight lines).
# Classes inside a family are close to each other, so a good teacher "knows" that
# a dog looks a bit like a wolf, and nothing like a truck.
# --------------------------------------------------------------------------
CLASSES = ["cat", "dog", "fox", "wolf", "car", "truck", "bus", "van"]
FAMILY = np.array([0, 0, 0, 0, 1, 1, 1, 1])
D = 32                                           # input features

_proto_rng = np.random.default_rng(7)
_center = _proto_rng.standard_normal((2, D)) * 1.2          # one centre per family
_class_c = _center[FAMILY] + _proto_rng.standard_normal((8, D)) * 0.55   # class = family centre + small offset
PROTO = _class_c[:, None, :] + _proto_rng.standard_normal((8, 3, D)) * 1.1     # each class has 3 "looks" (modes)
NOISE = 2.2


def make_data(n, seed):
    r = np.random.default_rng(seed)
    y = r.integers(0, 8, n)
    mode = r.integers(0, 3, n)
    x = PROTO[y, mode] + r.standard_normal((n, D)) * NOISE
    return x, y


# --------------------------------------------------------------------------
# A small MLP with manual backprop and Adam (so no framework is needed)
# --------------------------------------------------------------------------
def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes, seed):
        r = np.random.default_rng(seed)
        self.W = [r.standard_normal((a, b)) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    def forward(self, x, keep=False):
        acts = [x]
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = x @ w + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return (x, acts) if keep else x

    def backward(self, acts, dz):
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.append(acts[i].T @ dz)
            gb.append(dz.sum(0))
            if i > 0:
                dz = (dz @ self.W[i].T) * (acts[i] > 0)
        return gW[::-1], gb[::-1]


def onehot(y, k=8):
    o = np.zeros((len(y), k))
    o[np.arange(len(y)), y] = 1
    return o


# --------------------------------------------------------------------------
# S2 · PROBLEM in code: a hard label says WHICH class is right and nothing else
# --------------------------------------------------------------------------
def train(model, x, loss_grad, epochs=60, lr=3e-3, bs=64, seed=0):
    """Generic Adam loop. loss_grad(logits, idx) -> d(loss)/d(logits) for the batch."""
    r = np.random.default_rng(seed)
    params = model.W + model.b
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = len(x)
    for _ in range(epochs):
        order = r.permutation(n)
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            z, acts = model.forward(x[idx], keep=True)
            dz = loss_grad(z, idx) / len(idx)
            gW, gb = model.backward(acts, dz)
            for k, g in enumerate(gW + gb):
                t += 1
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                mh = m[k] / (1 - 0.9 ** t)
                vh = v[k] / (1 - 0.999 ** t)
                params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return model


def accuracy(model, x, y):
    return float((model.forward(x).argmax(1) == y).mean())


# ---- the big teacher: 32 -> 256 -> 256 -> 8, trained on plenty of labeled data
Xbig, Ybig = make_data(200000, seed=1)
Xtest, Ytest = make_data(5000, seed=99)
teacher = MLP([D, 256, 256, 8], seed=0)
Ybig_oh = onehot(Ybig)
teacher = train(teacher, Xbig, lambda z, idx: softmax(z) - Ybig_oh[idx], epochs=10, lr=1e-3, bs=256, seed=0)
print("\nS2 teacher params:", f"{teacher.n_params():,}", "| test accuracy:", round(accuracy(teacher, Xtest, Ytest) * 100, 1), "%")

# what does the teacher say about one test "dog"?
_p = softmax(teacher.forward(Xtest))
i_dog = int([i for i in np.where(Ytest == 1)[0] if 0.6 < _p[i, 1] < 0.85][0])   # a correct but not-so-sure "dog"
z_dog = teacher.forward(Xtest[i_dog:i_dog + 1])
p1 = softmax(z_dog)[0]
print("\nS2 PROBLEM: the hard label for this image is just:  ", onehot(Ytest[i_dog:i_dog + 1])[0].astype(int))
print("S2 SOLUTION: the teacher's soft target (T=1) says more:")
for c, p in sorted(zip(CLASSES, p1), key=lambda t: -t[1]):
    print(f"      {c:6s} {p:.4f}")

# how much probability does the teacher put on a wrong class of the SAME family vs the OTHER family?
P = softmax(teacher.forward(Xtest))
same, other = [], []
for p, y in zip(P, Ytest):
    wrong = np.arange(8) != y
    same.append(p[wrong & (FAMILY == FAMILY[y])].mean())
    other.append(p[wrong & (FAMILY != FAMILY[y])].mean())
print("S2 average probability on a wrong class: same family", f"{np.mean(same):.4f}",
      "| other family", f"{np.mean(other):.6f}", "| ratio", round(np.mean(same) / np.mean(other)))


# --------------------------------------------------------------------------
# S3 · Temperature: softmax(z / T)
# --------------------------------------------------------------------------
print("\nS3 same teacher logits, different temperature (dog image):")
for T in (1, 2, 4, 8):
    p = softmax(z_dog, T)[0]
    print(f"   T={T}: dog {p[1]:.3f} | wolf {p[3]:.3f} | fox {p[2]:.3f} | truck {p[5]:.4f}")


# --------------------------------------------------------------------------
# S4 · The distillation loss, written out, with a numerical gradient check
#      loss = alpha * CE(student, hard label) + (1 - alpha) * T^2 * KL(teacher_T || student_T)
# --------------------------------------------------------------------------
def kl(p, q):
    return float((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum(1).mean())


def distill_loss(zs, zt, y, T=4.0, alpha=0.1):
    ce = float(-np.log(softmax(zs)[np.arange(len(y)), y] + 1e-12).mean())
    soft = kl(softmax(zt, T), softmax(zs, T))
    return alpha * ce + (1 - alpha) * (T ** 2) * soft


def distill_grad(zs, zt, y, T=4.0, alpha=0.1):
    """d loss / d student logits (before dividing by batch size)."""
    hard = softmax(zs) - onehot(y)
    soft = T * (softmax(zs, T) - softmax(zt, T))        # the T^2 turns 1/T into T
    return alpha * hard + (1 - alpha) * soft


rg = np.random.default_rng(3)
zs, zt = rg.standard_normal((4, 8)), rg.standard_normal((4, 8)) * 2
yy = rg.integers(0, 8, 4)
num = np.zeros_like(zs)
for i in range(4):
    for j in range(8):
        e = np.zeros_like(zs); e[i, j] = 1e-5
        num[i, j] = (distill_loss(zs + e, zt, yy) - distill_loss(zs - e, zt, yy)) / 2e-5 * 4   # x4: loss is a batch mean
print("\nS4 gradient check (analytic vs numerical), max abs diff:", f"{np.abs(distill_grad(zs, zt, yy) - num).max():.1e}")

# chhupi baat: why multiply by T^2? Without it the soft part shrinks as T grows.
print("S4 gradient size of the SOFT term only (same student, same teacher):")
for T in (1, 2, 4, 8):
    g = T * (softmax(zs, T) - softmax(zt, T)) / T ** 2          # soft gradient WITHOUT the T^2 factor
    g2 = T * (softmax(zs, T) - softmax(zt, T))                  # WITH the T^2 factor
    print(f"   T={T}: without T^2 {np.linalg.norm(g):.3f} | with T^2 {np.linalg.norm(g2):.3f}")


# --------------------------------------------------------------------------
# S5 · Experiment: tiny student (32 -> 16 -> 8)
# --------------------------------------------------------------------------
N_LAB, N_UNLAB = 300, 6000
Xlab, Ylab = make_data(N_LAB, seed=11)
Xun, Yun_secret = make_data(N_UNLAB, seed=12)          # we pretend we do NOT have these labels
Xall = np.vstack([Xlab, Xun])


def student(seed):
    return MLP([D, 16, 8], seed=seed)


def run_all(seed):
    out = {}
    # A. PROBLEM: only 300 labeled examples, hard labels
    Y = onehot(Ylab)
    s = train(student(seed), Xlab, lambda z, idx: softmax(z) - Y[idx], epochs=120, seed=seed)
    out["A hard labels, 300 examples"] = accuracy(s, Xtest, Ytest)

    # B. SOLUTION 1: same 300 inputs, but learn from the teacher's soft targets
    ZT = teacher.forward(Xlab)
    s = train(student(seed), Xlab, lambda z, idx: distill_grad(z, ZT[idx], Ylab[idx]), epochs=120, seed=seed)
    out["B soft targets, same 300"] = accuracy(s, Xtest, Ytest)

    # C. SOLUTION 2: teacher also labels 6,000 UNLABELED inputs (we only need x, not y)
    ZT = teacher.forward(Xall)
    Yall_hard = np.concatenate([Ylab, np.full(N_UNLAB, -1)])
    def g(z, idx):
        has = Yall_hard[idx] >= 0
        hard = np.where(has[:, None], softmax(z) - onehot(np.maximum(Yall_hard[idx], 0)), 0)
        soft = 4.0 * (softmax(z, 4.0) - softmax(ZT[idx], 4.0))
        return 0.1 * hard + 0.9 * soft
    s = train(student(seed), Xall, g, epochs=40, seed=seed)
    out["C soft targets, + 6,000 unlabeled"] = accuracy(s, Xtest, Ytest)

    # D. BLACK-BOX: only the teacher's final answer (argmax), like calling an API
    Yt = onehot(teacher.forward(Xall).argmax(1))
    s = train(student(seed), Xall, lambda z, idx: softmax(z) - Yt[idx], epochs=40, seed=seed)
    out["D teacher answers only, 6,300"] = accuracy(s, Xtest, Ytest)

    # E. reference: IF you could pay for true labels on all 6,300
    Ytrue = onehot(np.concatenate([Ylab, Yun_secret]))
    s = train(student(seed), Xall, lambda z, idx: softmax(z) - Ytrue[idx], epochs=40, seed=seed)
    out["E true labels, 6,300 (costly)"] = accuracy(s, Xtest, Ytest)
    return out


print("\nS5 teacher:", f"{teacher.n_params():,}", "params | student:", f"{student(0).n_params():,}", "params |",
      round(teacher.n_params() / student(0).n_params()), "x smaller")
runs = [run_all(s) for s in (0, 1, 2)]
print("S5 test accuracy, mean of 3 seeds (teacher:", round(accuracy(teacher, Xtest, Ytest) * 100, 1), "%):")
for k in runs[0]:
    print(f"   {k:36s} {100 * np.mean([r[k] for r in runs]):5.1f} %")

# chhupi baat: the student also inherits the teacher's MISTAKES
ZT_all = teacher.forward(Xall)
def g_c(z, idx):
    has = Yall_hard_c[idx] >= 0
    hard = np.where(has[:, None], softmax(z) - onehot(np.maximum(Yall_hard_c[idx], 0)), 0)
    return 0.1 * hard + 0.9 * 4.0 * (softmax(z, 4.0) - softmax(ZT_all[idx], 4.0))
Yall_hard_c = np.concatenate([Ylab, np.full(N_UNLAB, -1)])
s_c = train(student(0), Xall, g_c, epochs=40, seed=0)
t_pred, s_pred = teacher.forward(Xtest).argmax(1), s_c.forward(Xtest).argmax(1)
t_wrong = t_pred != Ytest
print("S5 student agrees with teacher on", round(100 * (t_pred == s_pred).mean(), 1), "% of test inputs")
print("S5 where the TEACHER is wrong, the student is wrong too on", round(100 * (s_pred != Ytest)[t_wrong].mean(), 1), "% (teacher's mistakes are inherited)")
print("S5 where the teacher is right, the student is wrong on", round(100 * (s_pred != Ytest)[~t_wrong].mean(), 1), "%")

# speed: same 10,000 inputs through each model
Xspeed = np.random.default_rng(0).standard_normal((10000, D))
def per_10k(m):
    t = time.time()
    for _ in range(20):
        m.forward(Xspeed)
    return (time.time() - t) / 20 * 1000
tt, ts = per_10k(teacher), per_10k(student(0))
print(f"S5 time for 10,000 inputs: teacher {tt:.1f} ms | student {ts:.2f} ms | {tt / ts:.0f}x faster (your CPU will differ)")


# --------------------------------------------------------------------------
# S6 · Sweeps: how small can the student be, and which temperature?
# --------------------------------------------------------------------------
print("\nS6 student hidden size: hard labels (300) vs distilled (300 + 6,000 unlabeled)")
ZTall = teacher.forward(Xall)
Yall_hard_cache = np.concatenate([Ylab, np.full(N_UNLAB, -1)])      # -1 = "no true label, teacher only"
for h in (4, 8, 16, 32, 64):
    Y = onehot(Ylab)
    a = train(MLP([D, h, 8], seed=0), Xlab, lambda z, idx: softmax(z) - Y[idx], epochs=120, seed=0)
    def g(z, idx, T=4.0):
        has = Yall_hard_cache[idx] >= 0
        hard = np.where(has[:, None], softmax(z) - onehot(np.maximum(Yall_hard_cache[idx], 0)), 0)
        return 0.1 * hard + 0.9 * T * (softmax(z, T) - softmax(ZTall[idx], T))
    b = train(MLP([D, h, 8], seed=0), Xall, g, epochs=40, seed=0)
    print(f"   hidden {h:3d} ({a.n_params():5,} params): hard {100 * accuracy(a, Xtest, Ytest):5.1f} %"
          f" | distilled {100 * accuracy(b, Xtest, Ytest):5.1f} %")

print("S6 temperature sweep (hidden 16, same data):")
for T in (1, 2, 4, 8, 16):
    def g(z, idx, T=T):
        has = Yall_hard_cache[idx] >= 0
        hard = np.where(has[:, None], softmax(z) - onehot(np.maximum(Yall_hard_cache[idx], 0)), 0)
        return 0.1 * hard + 0.9 * T * (softmax(z, T) - softmax(ZTall[idx], T))
    b = train(MLP([D, 16, 8], seed=0), Xall, g, epochs=40, seed=0)
    print(f"   T={T:2d}: {100 * accuracy(b, Xtest, Ytest):5.1f} %")


# --------------------------------------------------------------------------
# S7 · DistilBERT's recipe in one line: start the student from every 2nd teacher layer
# --------------------------------------------------------------------------
teacher_layers = [f"layer_{i}" for i in range(12)]            # BERT-base: 12 transformer layers
student_layers = teacher_layers[::2]                          # DistilBERT: 6 layers, initialised from the teacher
print("\nS7 student starts from:", student_layers)
print("S7 DistilBERT paper: 110M -> 66M params:", round(100 * (1 - 66 / 110)), "% smaller")


# --------------------------------------------------------------------------
# S8 · Small language models: train small models on MORE tokens
# --------------------------------------------------------------------------
def tokens_per_param(tokens, params):
    return tokens / params


CHINCHILLA = 20                                               # ~20 tokens per parameter (compute-optimal)
phi3_params, phi3_tokens = 3.8e9, 3.3e12                      # Phi-3-mini technical report
tpp = tokens_per_param(phi3_tokens, phi3_params)
print("\nS8 Phi-3-mini tokens per parameter:", round(tpp), "| Chinchilla-optimal:", CHINCHILLA,
      "| trained", round(tpp / CHINCHILLA), "x longer than 'optimal'")
print("S8 tokens a 'compute-optimal' 3.8B model would see:", f"{CHINCHILLA * phi3_params / 1e9:.0f}", "billion (vs 3,300 billion)")


# --------------------------------------------------------------------------
# S9 · On-device AI: does it fit, and how fast can it go?
# --------------------------------------------------------------------------
PHONE_FREE_RAM_GB = 4.0                  # assumption: 8 GB phone, about half free for one app
PHONE_BANDWIDTH_GBPS = 50.0              # assumption: typical flagship memory bandwidth (GB/s)


def tokens_per_sec_ceiling(model_gb, bandwidth=PHONE_BANDWIDTH_GBPS):
    return bandwidth / model_gb          # decode reads ALL weights once per token: memory-bound


print("\nS9 model         bits  weights  fits phone?  tokens/s ceiling")
for name, params, bits in [("7B  16-bit", 7e9, 16), ("7B  4-bit ", 7e9, 4), ("3.8B 16-bit", 3.8e9, 16), ("3.8B 4-bit ", 3.8e9, 4), ("1B  4-bit ", 1e9, 4)]:
    gb = weights_gb(params, bits)
    print(f"   {name}  {bits:2d}  {gb:5.1f} GB  {str(gb < PHONE_FREE_RAM_GB):5s}        {tokens_per_sec_ceiling(gb):5.1f}")
print("S9 3.8B at 4-bit =", round(3.8e9 * 0.5 / 2 ** 30, 2), "GiB  (the Phi-3 report says about 1.8 GB)")
print("S9 Phi-3 report: more than 12 tokens/s on an iPhone 14. Our ceiling (50 GB/s assumed):",
      round(tokens_per_sec_ceiling(weights_gb(3.8e9, 4)), 1))


# --------------------------------------------------------------------------
# Quiz checks (answers go in the pinned comment)
# --------------------------------------------------------------------------
print("\nQuiz 1: soft target T=4 on logits [4, 2, 0]:", np.round(softmax(np.array([[4.0, 2.0, 0.0]]), 4)[0], 3))
print("Quiz 2: 1B model in 4-bit:", weights_gb(1e9, 4), "GB")
print("Quiz 3: scale kept with T=4 for the soft term: T^2 =", 4 ** 2)

print("\nTotal run time:", round(time.time() - T0, 1), "s")


# --------------------------------------------------------------------------
# S10 · The real thing with Hugging Face (NOT run here: needs torch, transformers,
#       a GPU and two models that share one tokenizer). Shown for reference.
# --------------------------------------------------------------------------
# import torch, torch.nn.functional as F
# from transformers import AutoModelForCausalLM, Trainer
#
# teacher = AutoModelForCausalLM.from_pretrained("big-model").eval()      # frozen
# student = AutoModelForCausalLM.from_pretrained("small-model")           # same tokenizer / vocab!
#
# class DistillTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False, **kw):
#         T, alpha = 2.0, 0.5
#         out = model(**inputs)                                           # student forward
#         with torch.no_grad():
#             t_logits = teacher(**inputs).logits                         # teacher forward
#         soft = F.kl_div(F.log_softmax(out.logits / T, dim=-1),
#                         F.softmax(t_logits / T, dim=-1), reduction="batchmean") * T * T
#         return alpha * out.loss + (1 - alpha) * soft                    # out.loss = hard-label CE
