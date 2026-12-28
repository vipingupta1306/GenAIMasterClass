"""
Gen AI Masterclass Ep 33 (Hindi) · The training pipeline
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.

From a raw "web" to a chat assistant, written from scratch in NumPy + pure Python:
  pretraining  -> next-token loss (self-supervised), data cleaning (dedup + filters),
                  base model behaviour
  post-training -> SFT with the loss only on assistant tokens, a reward model with the
                  Bradley-Terry preference loss, reward hacking (a length-biased reward
                  gets gamed) and the KL solution, and DPO.

The "language model" here is tiny on purpose: it predicts the next word from the last
two words plus the last shape word it saw (a stand-in for attention). Real LLMs do the
same next-token job with a transformer and trillions of tokens.

Only dependency: NumPy (pip install numpy). Runs on a laptop CPU in well under a minute.
Seeds are set, so the numbers printed are the numbers quoted in the video.
"""
import hashlib
import re
import time
import numpy as np

np.set_printoptions(precision=3, suppress=True)
T0 = time.time()
rng = np.random.default_rng(33)

SHAPES = ["triangle", "circle", "square", "rectangle"]
FACT = {
    "triangle": "half into base into height",
    "circle": "pi into r into r",
    "square": "side into side",
    "rectangle": "length into breadth",
}
STEPS = {
    "triangle": "step 1 base lo step 2 height lo step 3 dono ko multiply karke half karo",
    "circle": "step 1 radius lo step 2 usko khud se multiply karo step 3 pi se multiply karo",
    "square": "step 1 side lo step 2 side ko side se multiply karo",
    "rectangle": "step 1 length lo step 2 breadth lo step 3 dono ko multiply karo",
}


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------
# S1 · The opening numbers (web-checked facts, the maths is done here)
# --------------------------------------------------------------------------
gpt3, instruct = 175e9, 1.3e9          # InstructGPT paper (Ouyang et al., 2022)
print(f"GPT-3 / InstructGPT size: {gpt3 / instruct:.0f}x  (paper rounds it to '100x fewer parameters')")
llama3_tokens = 15e12                  # Llama 3: 'over 15T tokens' (Meta, 2024)
words = llama3_tokens * 0.75           # rule of thumb: 1 token ~ 0.75 English words
per_year = 300 * 60 * 8 * 365          # a person reading 300 words/min, 8 hours a day
print(f"Reading 15T tokens at 300 words/min, 8 h/day: ~{words / per_year:,.0f} years")


# --------------------------------------------------------------------------
# S4 · Data: collect a raw web dump -> exact dedup -> near dedup -> quality filters
# --------------------------------------------------------------------------
def example(x):
    a, b = rng.integers(2, 20, 2)
    area = {"triangle": a * b / 2, "circle": round(3.14 * a * a, 1), "square": a * a, "rectangle": a * b}[x]
    return f"example : {x} with {a} and {b} ka area {area:g} hoga ."


def textbook_doc():
    s = rng.choice(SHAPES, 2, replace=False)
    return " ".join(f"{x} ka area {FACT[x]} hota hai . {example(x)}" for x in s)


def quiz_doc():
    s = rng.choice(SHAPES, 6)                          # an exam paper: question after question
    return " ".join(f"Q{k + 1} {x} ka area kaise nikalein ?" for k, x in enumerate(s))


AD = ("best coaching classes in your city call now admission open for class 10 and class 12 "
      "hurry limited seats free demo")
raw_web = []
for _ in range(120):
    raw_web.append(textbook_doc())
for _ in range(80):
    raw_web.append(quiz_doc())
for _ in range(150):                                   # the same ad copied across sites
    raw_web.append(AD)
for _ in range(40):                                    # near-duplicates: one word changed
    w = AD.split()
    w[rng.integers(len(w))] = rng.choice(["today", "fast", "now", "free"])
    raw_web.append(" ".join(w))
for _ in range(30):
    raw_web.append("home | login | contact | privacy")  # menu boilerplate
for _ in range(20):
    raw_web.append("$$$ ### @@@ !!! $$$ ###")           # junk
rng.shuffle(raw_web)


def ad_share(docs):
    tok = sum(len(d.split()) for d in docs)
    ad = sum(len(d.split()) for d in docs if "coaching" in d)
    return ad / tok


print(f"raw web docs: {len(raw_web)} | share of tokens that are the coaching ad: {ad_share(raw_web):.0%}")

# PROBLEM: train on the raw dump as it is (S5 checks what that model writes)
# SOLUTION: exact dedup (hash) -> near dedup (shingles + Jaccard) -> quality filters


def norm(d):
    return re.sub(r"\s+", " ", d.lower()).strip()


seen, step1 = set(), []
for d in raw_web:                                       # 1) exact duplicates: hash the text
    h = hashlib.md5(norm(d).encode()).hexdigest()
    if h not in seen:
        seen.add(h)
        step1.append(d)


def shingles(d, n=3):
    w = norm(d).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


step2 = []
for d in step1:                                         # 2) near duplicates: Jaccard >= 0.6
    s = shingles(d)
    if all(len(s & t) / len(s | t) < 0.6 for t in map(shingles, step2)):
        step2.append(d)


def good(d):                                            # 3) heuristic quality filters
    w = d.split()
    alpha = sum(c.isalpha() for c in d) / max(1, len(d.replace(" ", "")))
    return len(w) >= 8 and alpha >= 0.8


clean_web = [d for d in step2 if good(d)]
print(f"after exact dedup: {len(step1)} | after near dedup: {len(step2)} | after filters: {len(clean_web)}")
print(f"coaching-ad share of tokens: raw {ad_share(raw_web):.0%} -> clean {ad_share(clean_web):.1%}")


# --------------------------------------------------------------------------
# S5 (helpers) · The tiny LM used everywhere: next word from (last shape word, prev2, prev1)
# --------------------------------------------------------------------------
SFT_DATA = []
for x in SHAPES:
    for q in (f"{x} ka area kaise nikalein ?", f"{x} ka area batao ?"):
        SFT_DATA.append((q, f"{x} ka area {FACT[x]} hota hai . {STEPS[x]} . <end>"))

ALL_TEXT = raw_web + [f"<user> {q} <assistant> {a}" for q, a in SFT_DATA]
VOCAB = sorted({w for d in ALL_TEXT for w in d.split()} | {"<doc>", "</doc>"})
ID = {w: i for i, w in enumerate(VOCAB)}
V = len(VOCAB)


def contexts(words):
    """(last shape word, prev2, prev1) for every position."""
    out, shape = [], "-"
    p2, p1 = "<doc>", "<doc>"
    for w in words:
        out.append((shape, p2, p1))
        if w in SHAPES:
            shape = w
        p2, p1 = p1, w
    return out


CTX = {}


def ctx_ids(words):
    return np.array([CTX.setdefault(c, len(CTX)) for c in contexts(words)])


for d in ALL_TEXT:                                       # register every context once
    ctx_ids(d.split() + ["</doc>"])
for c in list(CTX):                                      # + a back-off row per previous word
    CTX.setdefault(("*", "*", c[2]), len(CTX))
BACK = np.array([CTX[("*", "*", c[2])] for c in CTX])   # full context -> back-off context
N_CTX = len(CTX)


def make_xy(docs):
    xs, ys = [], []
    for d in docs:
        w = d.split() + ["</doc>"]
        xs.append(ctx_ids(w))
        ys.append(np.array([ID[t] for t in w]))
    return np.concatenate(xs), np.concatenate(ys)


def train_lm(W, x, y, weight=None, steps=150, lr=1.0):
    """Gradient descent on the next-token cross-entropy (weighted for SFT masking)."""
    weight = np.ones(len(y)) if weight is None else weight
    x, y, weight = np.r_[x, BACK[x]], np.r_[y, y], np.r_[weight, weight]   # train back-off rows too
    cnt = np.bincount(x, weights=weight, minlength=N_CTX)[:, None]
    for _ in range(steps):
        p = softmax(W[x])
        g = p.copy()
        g[np.arange(len(y)), y] -= 1
        G = np.zeros_like(W)
        np.add.at(G, x, g * weight[:, None])
        W -= lr * G / np.maximum(cnt, 1)
    return W


def lm_loss(W, x, y, weight=None):
    weight = np.ones(len(y)) if weight is None else weight
    p = softmax(W[x])[np.arange(len(y)), y]
    return float((-np.log(p) * weight).sum() / weight.sum())


def generate(W, prompt, n=30, seed=0, stop=("</doc>", "<end>")):
    r = np.random.default_rng(seed)
    words = prompt.split()
    for _ in range(n):
        c = contexts(words + ["?"])[-1]                  # context for the NEXT word
        row = W[CTX[c]] if c in CTX else np.zeros(V)
        if not row.any():                                # never seen in training: back off
            row = W[CTX[("*", "*", c[2])]]
        w = VOCAB[r.choice(V, p=softmax(row))]
        words.append(w)
        if w in stop:
            break
    return " ".join(words[len(prompt.split()):])


# --------------------------------------------------------------------------
# S5 · Pretraining: the label is the next token (self-supervised), raw vs clean data
# --------------------------------------------------------------------------
tokens = "triangle ka area half into base into height hota hai .".split()
inputs, targets = tokens[:-1], tokens[1:]                # shift by one: free labels
for a, b in list(zip(inputs, targets))[:4]:
    print(f"  input ...{a:<9} -> target {b}")
print(f"  one sentence = {len(targets)} training examples, no human labelling")

x_raw, y_raw = make_xy(raw_web)
x_cln, y_cln = make_xy(clean_web)
W_raw = train_lm(np.zeros((N_CTX, V)), x_raw, y_raw)
W0 = np.zeros((N_CTX, V))
print(f"loss before training: {lm_loss(W0, x_cln, y_cln):.2f}  (= ln {V} = {np.log(V):.2f}, pure guessing)")
W_base = train_lm(np.zeros((N_CTX, V)), x_cln, y_cln)
print(f"loss after pretraining on the clean corpus: {lm_loss(W_base, x_cln, y_cln):.2f}")

# S4's PROBLEM in code: what does each model write when it starts a new document?
def ads_written(W, n=200):
    return sum("coaching" in generate(W, "", n=12, seed=s) for s in range(n)) / n


print(f"new documents that are the coaching ad: raw-trained {ads_written(W_raw):.0%} | clean-trained {ads_written(W_base):.0%}")


# --------------------------------------------------------------------------
# S6 · Base model vs chat model: the base model completes documents, it does not answer
# --------------------------------------------------------------------------
q = "triangle ka area kaise nikalein ?"
print("BASE MODEL  :", q, "->", generate(W_base, q, n=14, seed=2))
outs = [generate(W_base, q, n=14, seed=s) for s in range(100)]
next_q = sum(o.startswith("Q") for o in outs)
answered = sum(o.startswith("triangle ka area half") for o in outs)
print(f"100 samples: starts the NEXT exam question {next_q} | answers straight away {answered} | stops {100 - next_q - answered}")


# --------------------------------------------------------------------------
# S7 · SFT / instruction tuning: chat template + loss only on assistant tokens
# --------------------------------------------------------------------------
def sft_example(q, a):
    words = f"<user> {q} <assistant> {a}".split()
    k = words.index("<assistant>")
    mask = np.array([0.0] * (k + 1) + [1.0] * (len(words) - k - 1))
    return words, mask


xs, ys, ms = [], [], []
for qq, aa in SFT_DATA:
    words, mask = sft_example(qq, aa)
    xs.append(ctx_ids(words))
    ys.append(np.array([ID[t] for t in words]))
    ms.append(mask)
x_sft, y_sft, m_sft = map(np.concatenate, (xs, ys, ms))
print(f"SFT pairs: {len(SFT_DATA)} | tokens: {len(y_sft)} | in the loss with the mask: {int(m_sft.sum())}")

W_full = train_lm(W_base.copy(), x_sft, y_sft)                   # PROBLEM: loss on every token
W_sft = train_lm(W_base.copy(), x_sft, y_sft, weight=m_sft)      # SOLUTION: assistant tokens only


def user_echo(W, n=100):                                         # does it also learn to WRITE the question?
    return sum(generate(W, "<user>", n=6, seed=s).split()[0] in SHAPES for s in range(n))


print(f"model writes a student question after '<user>': full loss {user_echo(W_full)}/100 | masked {user_echo(W_sft)}/100")
chat = f"<user> {q} <assistant>"
print("AFTER SFT   :", chat, "->", generate(W_sft, chat, n=40, seed=1))
ok = sum(generate(W_sft, chat, n=40, seed=s).startswith("triangle ka area half") for s in range(100))
print(f"after SFT, 100 samples: answers straight away {ok}")


# --------------------------------------------------------------------------
# S8 · Reward model: learn "which answer do people prefer?" (Bradley-Terry)
# --------------------------------------------------------------------------
def answers(n):
    correct = rng.random(n) < 0.6
    steps = rng.random(n) < 0.5
    pad = rng.integers(0, 6, n)                      # a few filler words
    n_words = 12 + 25 * steps + pad                  # answers with steps are LONGER
    true_q = 2.0 * correct + 1.5 * steps - 0.1 * pad # what a teacher really values
    return correct, n_words, true_q


def features(correct, n_words):                      # what OUR reward model sees
    return np.stack([correct.astype(float), n_words / 10, np.ones_like(n_words, float)], 1)


n = 3000
ca, wa, qa = answers(n)
cb, wb, qb = answers(n)
a_wins = rng.random(n) < sigmoid(qa - qb)            # labellers pick the better one (noisy)
f_ch = np.where(a_wins[:, None], features(ca, wa), features(cb, wb))
f_rj = np.where(a_wins[:, None], features(cb, wb), features(ca, wa))

w = np.zeros(3)
for _ in range(2000):
    margin = (f_ch - f_rj) @ w                       # r(chosen) - r(rejected)
    loss = -np.log(sigmoid(margin)).mean()           # Bradley-Terry preference loss
    w -= 0.5 * (-(1 - sigmoid(margin))[:, None] * (f_ch - f_rj)).mean(0)
acc = ((f_ch - f_rj) @ w > 0).mean()
print(f"reward model: loss {loss:.3f} | agrees with labellers {acc:.0%} | weight correct {w[0]:.2f}, per 10 words {w[1]:.2f}")


# --------------------------------------------------------------------------
# S9 · RLHF and reward hacking: a length-biased reward gets gamed
# --------------------------------------------------------------------------
pad = np.arange(0, 81)                               # policy's choice: add k filler words
reward = features(np.ones(81, bool), 12 + pad) @ w   # a correct answer WITHOUT steps, padded
true_q = 2.0 - 0.1 * pad
k = int(pad[reward.argmax()])                        # PROBLEM: maximise the reward alone
print(f"no penalty   : picks {k} filler words | reward {reward[0]:.2f} -> {reward[k]:.2f} | true quality {true_q[0]:.1f} -> {true_q[k]:.1f}")

ref = 0.7 ** pad
ref /= ref.sum()                                     # SFT model: short answers are likely


def kl_policy(beta):                                 # best policy for reward - beta * KL(pi || ref)
    pi = ref * np.exp((reward - reward.max()) / beta)
    return pi / pi.sum()


for beta in (0.05, 1.0):
    pi = kl_policy(beta)
    kl = float((pi * np.log(pi / ref + 1e-300)).sum())
    print(f"KL beta={beta:<4}: avg filler words {pi @ pad:5.1f} | true quality {pi @ true_q:.2f} | KL {kl:.2f}")


# --------------------------------------------------------------------------
# S10 · DPO: learn straight from the preference pairs, no reward model, no RL loop
# --------------------------------------------------------------------------
CANDS = [(c, s, p) for c in (0, 1) for s in (0, 1) for p in (0, 30)]   # 8 possible answers
names = [f"{'correct' if c else 'wrong'}{'+steps' if s else ''}{'+padding' if p else ''}" for c, s, p in CANDS]
quality = np.array([2.0 * c + 1.5 * s - 0.1 * p for c, s, p in CANDS])
logp_ref = np.log(np.full(8, 1 / 8))                 # SFT model: no preference yet
theta = np.zeros(8)                                  # policy logits (the model we train)
beta = 0.1
i = rng.integers(0, 8, 4000)
j = rng.integers(0, 8, 4000)
keep = i != j
i, j = i[keep], j[keep]
i_wins = rng.random(len(i)) < sigmoid(quality[i] - quality[j])
yw, yl = np.where(i_wins, i, j), np.where(i_wins, j, i)
print(f"DPO pairs: {len(yw)}")
for step in range(300):
    logp = np.log(softmax(theta))
    h = beta * ((logp[yw] - logp_ref[yw]) - (logp[yl] - logp_ref[yl]))
    loss = -np.log(sigmoid(h)).mean()                # THE DPO loss
    gh = -(1 - sigmoid(h)) * beta / len(h)
    g = np.zeros(8)
    np.add.at(g, yw, gh)
    np.add.at(g, yl, -gh)
    theta -= 5.0 * (g - softmax(theta) * g.sum())    # chain rule through log-softmax
    if step in (0, 299):
        print(f"  step {step:3d}  DPO loss {loss:.3f}")
p = softmax(theta)
for k in np.argsort(-p)[:3]:
    print(f"  {names[k]:<24} {p[k]:.0%}")
print(f"  probability on 'correct+steps' (no padding): {p[names.index('correct+steps')]:.0%} (was 12.5%)")


# --------------------------------------------------------------------------
# S12 · Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
doc = list(range(1000))                               # any document of 1,000 tokens
print("Q1 next-token training examples from a 1,000-token document:", len(doc[1:]))
print("Q2 Bradley-Terry P(A preferred) when r_A - r_B = 2:", round(float(sigmoid(2.0)), 2))
print("Q3 DPO loss when the policy equals the reference (h = 0):", round(float(-np.log(sigmoid(0.0))), 3))

print(f"done in {time.time() - T0:.1f} s")

# --------------------------------------------------------------------------
# Real-world equivalent (commented, NOT run here: needs GPUs and model downloads)
# --------------------------------------------------------------------------
# Hugging Face TRL runs the same post-training steps on real models (untested here):
#   from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig
#   SFTTrainer(model, train_dataset=chats, args=SFTConfig(assistant_only_loss=True)).train()
#   DPOTrainer(model, ref_model, train_dataset=pairs, args=DPOConfig(beta=0.1)).train()
