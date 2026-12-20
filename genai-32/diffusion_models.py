"""
Gen AI Masterclass Ep 32 (Hindi) · Diffusion models deep dive
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.

A tiny diffusion model on 8x8 "doubt diagrams" (circle, square, triangle), written
from scratch in NumPy: forward noise, the noise-prediction training loss, DDPM and
DDIM sampling, text conditioning with classifier-free guidance, latent-size maths
and the same-seed check. Real Stable Diffusion does the same steps with a big U-Net,
a CLIP text encoder and a VAE (see the commented diffusers snippet at the end).

Only dependency: NumPy (pip install numpy). Runs on a laptop CPU in about a minute
(most of it is training). Counts, losses and percentages in the comments are the
outputs of this file (seeds set); timings depend on your CPU.
"""
import time
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)
S = 8                                     # our "images" are 8 x 8 pixels, values -1 (paper) .. +1 (ink)


def shape_img(kind, dx=0, dy=0):
    """Draw one 8x8 outline diagram, shifted by (dx, dy) pixels."""
    yy, xx = np.mgrid[0:S, 0:S]
    cx, cy = 3.5 + dx, 3.5 + dy
    if kind == "circle":
        r = np.hypot(xx - cx, yy - cy)
        m = (r > 1.6) & (r < 3.0)
    elif kind == "square":
        d = np.maximum(abs(xx - cx), abs(yy - cy))
        m = (d > 2.0) & (d < 3.0)
    else:                                 # triangle, apex on top
        m = np.zeros((S, S), bool)
        top, bot = int(round(cy - 2.5)), int(round(cy + 2.5))
        for y in range(top, bot + 1):
            half = (y - top) * 2.5 / (bot - top)
            left, right = int(round(cx - half)), int(round(cx + half))
            xs = range(left, right + 1) if y == bot else (left, right)
            for x in xs:
                if 0 <= x < S and 0 <= y < S:
                    m[y, x] = True
    return np.where(m, 1.0, -1.0)


CLASSES = ["circle", "square", "triangle"]
X, Y = [], []
for ci, kind in enumerate(CLASSES):       # 3 shapes x 9 positions = 27 training diagrams
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            X.append(shape_img(kind, dx, dy).ravel())
            Y.append(ci)
X, Y = np.array(X, np.float32), np.array(Y)


def show(v):
    """ASCII picture: '#' ink, '+' unsure, '.' paper."""
    return "\n".join("".join("#" if p > 0.3 else "+" if p > -0.3 else "." for p in row)
                     for row in np.asarray(v).reshape(S, S))


def side_by_side(imgs, titles):
    rows = [show(i).split("\n") for i in imgs]
    out = ["   ".join(f"{t:<8}" for t in titles)]
    out += ["   ".join(r[k] for r in rows) for k in range(S)]
    return "\n".join(out)


print("Training data:", X.shape, "->", len(X), "diagrams of", S * S, "pixels")
print(side_by_side([X[4], X[13], X[22]], CLASSES))


# --------------------------------------------------------------------------
# S1 · The opening numbers (web-checked facts, the maths is done here)
# --------------------------------------------------------------------------
sd15_file_bytes = 4.27e9                  # v1-5-pruned-emaonly.safetensors (Hugging Face)
laion2b_en_pairs = 2.32e9                 # LAION-2B-en, English image-text pairs (LAION-5B paper)
print("\nS1 bytes in the model file per training image:",
      round(sd15_file_bytes / laion2b_en_pairs, 2))
print("S1 bytes for ONE RGB pixel:", 3)
# -> 1.84 bytes per image < 3 bytes per pixel: the file cannot be storing the pictures.


# --------------------------------------------------------------------------
# A tiny denoiser: MLP(x_t, time embedding, prompt embedding) -> predicted noise
# (real Stable Diffusion: a U-Net of ~860M parameters; same inputs, same output)
# --------------------------------------------------------------------------
def temb(t):
    k = np.arange(16)
    a = np.asarray(t)[:, None] * np.exp(-np.log(10000) * k / 16)[None]
    return np.concatenate([np.sin(a), np.cos(a)], 1).astype(np.float32)


def prompt_vec(y):
    """Toy 'text encoder': one-hot for circle/square/triangle, last slot = empty prompt."""
    c = np.zeros((len(y), 4), np.float32)
    c[np.arange(len(y)), y] = 1
    return c


def empty_prompt(n):
    c = np.zeros((n, 4), np.float32)
    c[:, 3] = 1
    return c


class MLP:
    """3-layer ReLU network with hand-written backprop and Adam."""

    def __init__(self, din=100, h=256, dout=64, seed=1):
        r = np.random.default_rng(seed)
        self.p = {"W1": r.normal(0, 1 / np.sqrt(din), (din, h)), "b1": np.zeros(h),
                  "W2": r.normal(0, 1 / np.sqrt(h), (h, h)), "b2": np.zeros(h),
                  "W3": r.normal(0, 1 / np.sqrt(h), (h, dout)) * 0.1, "b3": np.zeros(dout)}
        self.p = {k: v.astype(np.float32) for k, v in self.p.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.n, self.calls = 0, 0

    def __call__(self, inp):
        p = self.p
        self.calls += 1
        self.inp = inp
        self.a1 = inp @ p["W1"] + p["b1"]; self.h1 = np.maximum(self.a1, 0)
        self.a2 = self.h1 @ p["W2"] + p["b2"]; self.h2 = np.maximum(self.a2, 0)
        return self.h2 @ p["W3"] + p["b3"]

    def step(self, gout, lr):
        p, g = self.p, {}
        g["W3"], g["b3"] = self.h2.T @ gout, gout.sum(0)
        d = (gout @ p["W3"].T) * (self.a2 > 0)
        g["W2"], g["b2"] = self.h1.T @ d, d.sum(0)
        d = (d @ p["W2"].T) * (self.a1 > 0)
        g["W1"], g["b1"] = self.inp.T @ d, d.sum(0)
        self.n += 1
        for k in p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh, vh = self.m[k] / (1 - 0.9 ** self.n), self.v[k] / (1 - 0.999 ** self.n)
            p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)


def model(net, x, t, c):
    return net(np.concatenate([x.astype(np.float32), temb(t), c], 1))


# --------------------------------------------------------------------------
# S3 · PROBLEM: Rohan's first try, "noise in, diagram out" in ONE step
# --------------------------------------------------------------------------
oneshot = MLP(seed=3)
r = np.random.default_rng(3)
for it in range(2001):
    i = r.integers(0, len(X), 256)
    z = r.standard_normal((256, 64)).astype(np.float32)        # pure noise in
    pred = model(oneshot, z, np.full(256, 999), empty_prompt(256))
    oneshot.step(2 * (pred - X[i]) / pred.size, lr=1e-3)      # target = the clean diagram
out = model(oneshot, r.standard_normal((1, 64)), np.array([999]), empty_prompt(1))[0]
print("\nS3 one-step output vs the AVERAGE of all diagrams, mean abs diff:",
      round(float(np.abs(out - X.mean(0)).mean()), 3))
print(side_by_side([out, X.mean(0)], ["one-shot", "average"]))
# -> it learns the blurry average: pure noise carries no information about WHICH diagram


# --------------------------------------------------------------------------
# S5 · Forward noise. PROBLEM: adding noise step by step is a loop of t steps
# --------------------------------------------------------------------------
T = 1000
betas = np.linspace(1e-4, 0.02, T)        # DDPM linear schedule (Ho et al. 2020)
alphas = 1.0 - betas
abar = np.cumprod(alphas)                 # "alpha bar": how much signal survives up to step t


def noise_loop(x0, t, r):
    x = x0.copy()
    for s in range(t + 1):                # t+1 small steps: slow when t is large
        x = np.sqrt(1 - betas[s]) * x + np.sqrt(betas[s]) * r.standard_normal(x.shape)
    return x


# SOLUTION: jump straight to any step t in ONE line (closed form)
def noise_closed(x0, t, eps):
    return np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps


x0 = np.tile(X[4], (4000, 1))             # the same circle, 4,000 times
t = 499                                   # step 500 of 1000
r = np.random.default_rng(1)
t0 = time.perf_counter(); xl = noise_loop(x0, t, r); tl = time.perf_counter() - t0
t0 = time.perf_counter(); xc = noise_closed(x0, t, r.standard_normal(x0.shape)); tc = time.perf_counter() - t0
print("\nS5 step 500, noise std  loop:", round(float((xl - np.sqrt(abar[t]) * x0).std()), 3),
      " closed form:", round(float((xc - np.sqrt(abar[t]) * x0).std()), 3),
      " theory:", round(float(np.sqrt(1 - abar[t])), 3))
print(f"S5 time  loop: {tl*1000:.0f} ms   closed form: {tc*1000:.1f} ms")
for step in (1, 250, 500, 750, 1000):
    print(f"S5 after {step:4d} steps: signal left sqrt(abar) = {np.sqrt(abar[step-1]):.3f}")
# signal goes 1.000 -> ~0.006: at step 1000 the picture is pure static
r = np.random.default_rng(2)
e = r.standard_normal(64)
print(side_by_side([noise_closed(X[4], s - 1, e) for s in (1, 100, 250, 500, 1000)],
                   ["t=1", "t=100", "t=250", "t=500", "t=1000"]))


# --------------------------------------------------------------------------
# S6 · SOLUTION: train the model to predict the NOISE at a random step t
# --------------------------------------------------------------------------
net = MLP(seed=1)
STEPS, B = 15000, 256
r = np.random.default_rng(0)
t0 = time.perf_counter()
for it in range(STEPS + 1):
    i = r.integers(0, len(X), B)
    x0b, c = X[i], prompt_vec(Y[i])
    drop = r.random(B) < 0.1                  # 10% of the time: empty prompt (needed for guidance)
    c[drop] = empty_prompt(drop.sum())
    tb = r.integers(0, T, B)                  # a random noise level for every example
    eps = r.standard_normal(x0b.shape).astype(np.float32)
    xt = np.sqrt(abar[tb])[:, None] * x0b + np.sqrt(1 - abar[tb])[:, None] * eps
    pred = model(net, xt, tb, c)
    loss = ((pred - eps) ** 2).mean()         # THE diffusion loss: MSE(predicted noise, real noise)
    net.step(2 * (pred - eps) / pred.size, lr=2e-3 * 0.5 * (1 + np.cos(np.pi * it / STEPS)) + 1e-5)
    if it % 3000 == 0:
        print(f"S6 step {it:5d}  loss {loss:.4f}")
print(f"S6 training time: {time.perf_counter() - t0:.0f} s")
# loss starts near 1.0 (= guessing zero noise) and falls to a few hundredths


# --------------------------------------------------------------------------
# Samplers. guided() = classifier-free guidance: eps_u + w * (eps_c - eps_u)
# --------------------------------------------------------------------------
def guided(x, t, y, w):
    n = len(x)
    tt = np.full(n, t)
    eps_c = model(net, x, tt, prompt_vec(y))          # with the prompt
    if w == 1.0:
        return eps_c
    eps_u = model(net, x, tt, empty_prompt(n))        # with an empty prompt
    return eps_u + w * (eps_c - eps_u)


def ddpm_sample(y, w=1.0, seed=0, keep=()):
    """DDPM: all 1000 steps, a little fresh noise added back at each step."""
    r = np.random.default_rng(seed)
    x = r.standard_normal((len(y), 64))               # every image starts as pure static
    frames = {}
    for t in range(T - 1, -1, -1):
        if t + 1 in keep:
            frames[t + 1] = x.copy()
        eps = guided(x, t, y, w)
        x0 = np.clip((x - np.sqrt(1 - abar[t]) * eps) / np.sqrt(abar[t]), -1, 1)
        ap = abar[t - 1] if t > 0 else 1.0
        x = np.sqrt(ap) * betas[t] / (1 - abar[t]) * x0 + np.sqrt(alphas[t]) * (1 - ap) / (1 - abar[t]) * x
        if t > 0:
            x += np.sqrt(betas[t] * (1 - ap) / (1 - abar[t])) * r.standard_normal(x.shape)
    frames[0] = x
    return x, frames


def ddim_sample(y, steps=50, w=1.0, seed=0):
    """DDIM: same trained model, only `steps` big jumps, no fresh noise."""
    r = np.random.default_rng(seed)
    x = r.standard_normal((len(y), 64))
    ts = np.linspace(T - 1, 0, steps).round().astype(int)
    for k, t in enumerate(ts):
        eps = guided(x, t, y, w)
        x0 = np.clip((x - np.sqrt(1 - abar[t]) * eps) / np.sqrt(abar[t]), -1, 1)
        eps = (x - np.sqrt(abar[t]) * x0) / np.sqrt(1 - abar[t])
        ap = abar[ts[k + 1]] if k + 1 < len(ts) else 1.0
        x = np.sqrt(ap) * x0 + np.sqrt(1 - ap) * eps
    return x


def score(samples, y):
    """% of samples that are a clean diagram (<= 3 pixels off a real one) of the ASKED shape."""
    b = np.sign(samples)
    diff = (b[:, None, :] != X[None]).sum(-1)
    j = diff.argmin(1)
    return round(100 * float(((diff.min(1) <= 3) & (Y[j] == y)).mean()))


ask = np.repeat([0, 1, 2], 100)                       # 100 circles, 100 squares, 100 triangles


# --------------------------------------------------------------------------
# S7 · Reverse: DDPM, 1000 small denoising steps (with guidance 3, see S10)
# --------------------------------------------------------------------------
_, frames = ddpm_sample(np.array([0]), w=3.0, seed=7, keep=(1000, 750, 500, 250))
print("\nS7 DDPM, prompt 'circle', seed 7:")
print(side_by_side([frames[k][0] for k in (1000, 750, 500, 250, 0)],
                   ["t=1000", "t=750", "t=500", "t=250", "t=0"]))
net.calls = 0
t0 = time.perf_counter(); s = ddpm_sample(ask, w=3.0)[0]; tt_ddpm = time.perf_counter() - t0
print(f"S7 DDPM 1000 steps: {score(s, ask)}% correct clean diagrams, "
      f"{net.calls} model calls, {tt_ddpm:.2f} s for 300 images")


# --------------------------------------------------------------------------
# S8 · PROBLEM: 1000 steps is slow. SOLUTION: DDIM, the same model in fewer jumps
# --------------------------------------------------------------------------
for steps in (50, 10, 2):
    net.calls = 0
    t0 = time.perf_counter(); s = ddim_sample(ask, steps, w=3.0); tt = time.perf_counter() - t0
    print(f"S8 DDIM {steps:3d} steps: {score(s, ask):3d}% correct, {net.calls:4d} model calls, {tt:.2f} s")
# 50 jumps: ~20x fewer calls than 1000, quality close; 2 jumps: not enough


# --------------------------------------------------------------------------
# S9 · Text conditioning: text encoder -> cross-attention
# PROBLEM: the prompt encoder reads at most 77 tokens; Rohan sent the whole doubt
# --------------------------------------------------------------------------
doubt = ("sir mera doubt yeh hai ki jab hum class mein area aur perimeter padh rahe the "
         "tab teacher ne bola ki har shape ka formula alag hota hai lekin mujhe samajh nahi "
         "aaya ki kab kaunsa formula lagana hai aur exam mein agar question ghuma ke pucha "
         "jaye to kaise pehchanein ki kaunsi shape hai aur kaunsa formula lagega please "
         "simple tarike se samjhaiye aur ek diagram bhi dikhaiye kyunki diagram se jaldi "
         "samajh aata hai mujhe aur yeh question pichle saal ke paper mein bhi aaya tha "
         "jismein ek right angle triangle ka area nikalna tha")
tokens = doubt.split()                    # toy: 1 word ~ 1 token (real BPE usually gives MORE tokens)
kept = tokens[:77]                        # CLIP text encoder: max 77 tokens, the rest is cut
print("\nS9 doubt tokens:", len(tokens), "| kept:", len(kept), "| 'triangle' kept?", "triangle" in kept)
# SOLUTION: a short prompt with the key words first
prompt = "simple line diagram of a right angle triangle, white background"
print("S9 short prompt tokens:", len(prompt.split()), "| 'triangle' kept?", "triangle" in prompt.replace(",", "").split()[:77])

# cross-attention: every latent position (query) looks at every prompt token (key, value)
img = rng.standard_normal((64 * 64, 64))          # 4,096 latent positions (toy feature size 64)
txt = rng.standard_normal((77, 768))              # text encoder output: 77 tokens x 768
Wq = rng.standard_normal((64, 64)) / 8
Wk, Wv = rng.standard_normal((768, 64)) / 28, rng.standard_normal((768, 64)) / 28
scores = (img @ Wq) @ (txt @ Wk).T / np.sqrt(64)
A = np.exp(scores - scores.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
out = A @ (txt @ Wv)
print("S9 cross-attention map:", A.shape, "rows sum to 1:", bool(np.allclose(A.sum(1), 1)),
      "| output:", out.shape)


# --------------------------------------------------------------------------
# S10 · PROBLEM: prompt ignored (guidance off). SOLUTION: classifier-free guidance
# --------------------------------------------------------------------------
for w in (0.0, 1.0, 3.0, 7.5, 30.0):
    s = ddim_sample(ask, 50, w=w)
    print(f"S10 guidance scale {w:4}: {score(s, ask):3d}% correct clean diagrams")
# 0 = no prompt at all, 1 = prompt but no extra push, 3 = best for THIS toy,
# 30 = pushed too hard, pictures break. Stable Diffusion's default is 7.5.
net.calls = 0
ddim_sample(np.array([0]), 50, w=3.0)
print("S10 model calls for 1 image, 50 steps WITH guidance:", net.calls)   # 2 per step


# --------------------------------------------------------------------------
# S11 · Latent diffusion: why Stable Diffusion denoises 64x64x4, not 512x512x3
# --------------------------------------------------------------------------
pixels = 512 * 512 * 3
latent = 64 * 64 * 4                      # VAE: downsample factor 8, 4 channels
print("\nS11 pixel values:", f"{pixels:,}", "| latent values:", f"{latent:,}",
      "| ratio:", pixels / latent)
pix_tokens, lat_tokens = 512 * 512, 64 * 64
print("S11 attention pairs on pixels:", f"{pix_tokens**2:,}", "| on latent:", f"{lat_tokens**2:,}",
      "| ratio:", pix_tokens**2 // lat_tokens**2)
# loop runs on the small latent; the VAE decoder turns it into 512x512x3 ONCE at the end


# --------------------------------------------------------------------------
# S12 · Practical: same seed -> same image; why small text/fingers fail
# --------------------------------------------------------------------------
a = ddim_sample(np.array([2]), 50, w=3.0, seed=42)
b = ddim_sample(np.array([2]), 50, w=3.0, seed=42)
c2 = ddim_sample(np.array([2]), 50, w=3.0, seed=43)
print("\nS12 same prompt + same seed 42 -> identical:", bool(np.array_equal(a, b)))
print("S12 same prompt + seed 43     -> identical:", bool(np.array_equal(a, c2)))
print("S12 a 16-pixel letter covers", 16 // 8, "x", 16 // 8, "latent cells (factor 8)")


# --------------------------------------------------------------------------
# Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
print("\nQ1 latent shape for 768x768:", (768 // 8, 768 // 8, 4))
eps_u, eps_c, w = 0.2, 0.5, 7.5
print("Q2 guided noise:", round(eps_u + w * (eps_c - eps_u), 2))
net.calls = 0
ddim_sample(np.array([1]), 25, w=7.5)
print("Q3 model calls, 25 steps with guidance:", net.calls)


# --------------------------------------------------------------------------
# The real thing with Hugging Face diffusers (NOT run here: needs a GPU + ~4 GB download)
# --------------------------------------------------------------------------
# import torch
# from diffusers import StableDiffusionPipeline, DDIMScheduler
# pipe = StableDiffusionPipeline.from_pretrained(
#     "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")
# pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)   # fewer steps
# g = torch.Generator("cuda").manual_seed(42)                         # same seed -> same image
# image = pipe("simple line diagram of a right angle triangle, white background",
#              num_inference_steps=50, guidance_scale=7.5, generator=g).images[0]
# image.save("triangle.png")
