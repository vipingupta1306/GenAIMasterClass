"""
Gen AI Masterclass, Episode 27 (Hindi) - The transformer block
Why did adding more layers make the model worse?
(Transformer Block: FFN, Residual Connections & LayerNorm with Code)
Channel: @DecodeWithVipin1306

Every code snippet shown in the video, in video order.
Each scene shows the PROBLEM in code first, then the SOLUTION in code.

Run (CPU is enough, no GPU, no API key):
    pip install torch
    python transformer_block.py
Total runtime: about 1 minute on a laptop CPU (the post-LN vs pre-LN training in
Scene 12 takes most of it). All weights are random (seeds fixed), so the numbers
show the BEHAVIOUR of each design, not a trained LLM. Exact decimals can differ a
little between PyTorch versions and CPUs; the direction of every result does not.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)
d, T = 64, 4           # toy model width (GPT-2 small uses 768), 4 tokens: "divide 5 by 2"
TOKENS = ["divide", "5", "by", "2"]


def token_similarity(h):
    """Average cosine similarity between DIFFERENT tokens of one sentence.
    0 = every token has its own vector, 1.0 = all tokens became the same vector."""
    h = F.normalize(h[0], dim=-1)
    sim = h @ h.T
    off_diag = ~torch.eye(h.shape[0], dtype=torch.bool)
    return sim[off_diag].mean().item()


def self_attn(layer, x):
    """Multi-head self-attention (Ep 25): query, key and value all come from x."""
    return layer(x, x, x, need_weights=False)[0]


def section(title):
    print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72)


# ---------------------------------------------------------------------------
# Scene 3 - PROBLEM: Rohan stacks 12 attention layers, nothing else
# ---------------------------------------------------------------------------
section("S3 PROBLEM: 12 attention-only layers -> every token becomes the same")
torch.manual_seed(0)
x = torch.randn(1, T, d)                                    # 4 token vectors
layers = [nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(12)]

h = x
print(f"input            token similarity = {token_similarity(h):.4f}")
with torch.no_grad():
    for i, layer in enumerate(layers, start=1):
        h = self_attn(layer, h)                             # attention, and nothing else
        if i in (1, 2, 12):
            print(f"after layer {i:2d}   token similarity = {token_similarity(h):.4f}")
# Every output row of attention is a weighted AVERAGE of value vectors.
# Average an average an average ... and all rows end up the same vector.
# Rohan's "tap a word" feature: tapping "divide" or "2" now gives the same vector.

# Training cannot rescue it: the gradient that reaches layer 1 is practically zero.
def first_layer_grad(residual):
    torch.manual_seed(0)
    stack = [nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(12)]
    h = x
    for layer in stack:
        a = self_attn(layer, h)
        h = h + a if residual else a
    h.pow(2).mean().backward()
    return stack[0].in_proj_weight.grad.norm().item()

print(f"gradient at layer 1, no residual : {first_layer_grad(False):.10f}")


# ---------------------------------------------------------------------------
# Scene 7 - SOLUTION 1: residual connection  (x = x + attn(x))
# ---------------------------------------------------------------------------
section("S7 SOLUTION: residual connection, x = x + attention(x)")
h = x
with torch.no_grad():
    for i, layer in enumerate(layers, start=1):
        h = h + self_attn(layer, h)                         # keep x, ADD what attention found
        if i in (1, 2, 12):
            print(f"after layer {i:2d}   token similarity = {token_similarity(h):.4f}")
print(f"gradient at layer 1, with residual: {first_layer_grad(True):.4f}")
# The "+ x" is a straight highway: the gradient of (x + f(x)) w.r.t. x is 1 + f'(x),
# so even when f'(x) is tiny, a 1 always flows back to the early layers.


# ---------------------------------------------------------------------------
# Scenes 8-9 - SOLUTION 2: the feed-forward network (FFN), per token
# ---------------------------------------------------------------------------
section("S8 FFN: expand 4x, GELU, shrink back - applied to every token separately")

class FFN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up = nn.Linear(d, 4 * d)                       # 64 -> 256 (768 -> 3072 in GPT-2)
        self.down = nn.Linear(4 * d, d)                     # 256 -> 64
    def forward(self, x):
        return self.down(F.gelu(self.up(x)))                # no token looks at another token

torch.manual_seed(0)
ffn = FFN(d)
batch = torch.randn(2, 5, d)                                # [B, T, d]
print("shapes:", tuple(batch.shape), "->", tuple(ffn.up(batch).shape), "->", tuple(ffn(batch).shape))
one_token = ffn(batch[0, 3])                                # token 3 of sentence 0, ALONE
print("same result for a token alone or inside the sequence:",
      torch.allclose(ffn(batch)[0, 3], one_token, atol=1e-6))

# PROBLEM: forget the activation and two Linear layers collapse into ONE Linear layer.
W = ffn.down.weight @ ffn.up.weight
b = ffn.down.weight @ ffn.up.bias + ffn.down.bias
no_gelu = ffn.down(ffn.up(batch))
print("without GELU, FFN == one Linear layer:", torch.allclose(no_gelu, batch @ W.T + b, atol=1e-5))
print("with GELU,    FFN == one Linear layer:", torch.allclose(ffn(batch), batch @ W.T + b, atol=1e-5))

# Scene 9 - hidden detail: at GPT-2 size, the FFN holds 2/3 of the block's weights.
D = 768
attn_768 = nn.MultiheadAttention(D, 12)
ffn_768 = FFN(D)
n_attn = sum(p.numel() for p in attn_768.parameters())
n_ffn = sum(p.numel() for p in ffn_768.parameters())
print(f"attention params: {n_attn:,}   FFN params: {n_ffn:,}   FFN share: {n_ffn / (n_attn + n_ffn):.3f}")


# ---------------------------------------------------------------------------
# Scenes 10-11 - PROBLEM: the residual stream keeps growing -> SOLUTION 3: LayerNorm
# ---------------------------------------------------------------------------
section("S10 PROBLEM: 48 blocks with residual + FFN but NO normalization")

torch.manual_seed(0)
x8 = torch.randn(1, 8, d)
attns = [nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(48)]
ffns = [FFN(d) for _ in range(48)]
lns = [nn.LayerNorm(d) for _ in range(48)]

with torch.no_grad():
    h = x8
    for i in range(48):
        if i + 1 in (1, 12, 24, 48):
            print(f"no norm  : input std of layer {i+1:2d} = {h.std().item():7.3f}")
        h = h + self_attn(attns[i], h)                      # residual keeps ADDING ...
        h = h + ffns[i](h)                                  # ... so the numbers keep growing

    # SOLUTION: LayerNorm before each sub-layer -> it always sees mean 0, std 1
    h = x8
    for i in range(48):
        a_in = lns[i](h)
        if i + 1 in (1, 48):
            print(f"LayerNorm: input std of layer {i+1:2d} = {a_in.std().item():7.3f}")
        h = h + self_attn(attns[i], a_in)
        h = h + ffns[i](lns[i](h))
# Layer 1 learns on numbers of size ~1, layer 48 on numbers ~45x bigger:
# one learning rate cannot suit both, so deep training becomes unstable.

ln = nn.LayerNorm(d)
v = torch.randn(1, 1, d) * 50 + 7                           # a huge, shifted token vector
out = ln(v)
print(f"LayerNorm on one token: mean {out.mean().item():.4f}, std {out.std(unbiased=False).item():.4f}")

section("S11 BUG: BatchNorm instead of LayerNorm")
torch.manual_seed(0)
question = torch.randn(1, 4, d) * 3 + 2                     # Rohan's question, 4 tokens
padding = torch.zeros(1, 4, d)                              # another request in the batch: all padding
bn = nn.BatchNorm1d(d).train()
def batchnorm(t):                                           # BatchNorm1d wants [B, d, T]
    return bn(t.transpose(1, 2)).transpose(1, 2)
alone = batchnorm(question)
in_batch = batchnorm(torch.cat([question, padding]))[0:1]
print("BatchNorm: same question, alone vs with a padded request ->",
      "same output:", torch.allclose(alone, in_batch, atol=1e-5),
      f"(max difference {(alone - in_batch).abs().max().item():.2f})")
print("LayerNorm: same question, alone vs with a padded request ->",
      "same output:", torch.allclose(ln(question), ln(torch.cat([question, padding]))[0:1]))
try:
    bn(torch.randn(1, d))                                   # one request, one token, training mode
except ValueError as e:
    print("BatchNorm with a single example:", type(e).__name__ + ":", e)
# LayerNorm normalizes each token over its OWN 64 features: other requests,
# batch size and padding cannot change it.


# ---------------------------------------------------------------------------
# Scene 12 - Hidden detail: WHERE does LayerNorm go? post-LN (2017) vs pre-LN
# ---------------------------------------------------------------------------
section("S12 post-LN vs pre-LN")

class Block(nn.Module):
    """One transformer block: attention + FFN, each wrapped in residual + LayerNorm."""
    def __init__(self, d, n_heads, pre_ln=True):
        super().__init__()
        self.pre_ln = pre_ln
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        if self.pre_ln:      # GPT-2, GPT-3, Llama style: normalize the INPUT of each sub-layer
            x = x + self_attn(self.attn, self.ln1(x))
            x = x + self.ffn(self.ln2(x))
        else:                # 2017 paper: normalize AFTER the add (post-LN)
            x = self.ln1(x + self_attn(self.attn, x))
            x = self.ln2(x + self.ffn(x))
        return x

# 1) The clean highway: if a block has nothing to add, does x pass through unchanged?
for pre in (False, True):
    torch.manual_seed(0)
    blk = Block(d, 4, pre_ln=pre)
    with torch.no_grad():                                   # make both sub-layers output zero
        for p in (blk.attn.out_proj.weight, blk.attn.out_proj.bias, blk.ffn[2].weight, blk.ffn[2].bias):
            p.zero_()
    xin = torch.randn(1, T, d) * 5 + 3
    print(f"{'pre-LN ' if pre else 'post-LN'}: block with nothing to add returns x unchanged:",
          torch.allclose(blk(xin), xin))

# 2) Train 24 blocks on a toy task, same learning rate, 300 steps, Adam.
def toy_batch(g, bs=32, t=8):
    xb = torch.randn(bs, t, d, generator=g)
    yb = torch.tanh(xb.mean(1, keepdim=True)).expand(-1, t, -1) * 2 + 0.5 * xb.roll(1, 1)
    return xb, yb                                           # needs mixing (attention) + per-token work (FFN)

def train(pre_ln, warmup_steps, steps=300, lr=1e-3, n_layers=24, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = nn.Sequential(*[Block(d, 4, pre_ln) for _ in range(n_layers)], nn.Linear(d, d))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) if warmup_steps else 1.0)
    losses = []
    for _ in range(steps):
        xb, yb = toy_batch(g)
        loss = F.mse_loss(model(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
    return sum(losses[-20:]) / 20                           # average of the last 20 steps

print("training 24 blocks x 3 runs (about a minute on CPU)...")
print(f"post-LN, no warmup : final loss {train(False, 0):.3f}")
print(f"post-LN, warmup 150: final loss {train(False, 150):.3f}")
print(f"pre-LN,  no warmup : final loss {train(True, 0):.3f}")


# ---------------------------------------------------------------------------
# Scene 13 - Stacking N blocks, the GPT-2 parameter count, PyTorch built-in
# ---------------------------------------------------------------------------
section("S13 stacking N blocks")

class Encoder(nn.Module):
    def __init__(self, d, n_heads, n_layers):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)                         # pre-LN models add one final LayerNorm
    def forward(self, x):
        for block in self.blocks:                           # [B, T, d] in -> [B, T, d] out, so blocks stack
            x = block(x)
        return self.ln_f(x)

torch.manual_seed(0)
enc = Encoder(d, 4, 12)
with torch.no_grad():
    out = enc(x)
print("shape in:", tuple(x.shape), " shape out:", tuple(out.shape))
print(f"12 full blocks: token similarity = {token_similarity(out):.4f}  (attention-only stack: 1.0000)")

block_768 = Block(768, 12)
per_block = sum(p.numel() for p in block_768.parameters())
embeddings = 50257 * 768 + 1024 * 768                       # GPT-2 token + position tables
total = 12 * per_block + embeddings + 2 * 768               # + final LayerNorm
print(f"one GPT-2 small block: {per_block:,} params;  12 blocks + embeddings + ln_f = {total:,}")

# PyTorch already solves this with a built-in layer (norm_first=True -> pre-LN)
builtin = nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072,
                                     activation="gelu", norm_first=True, batch_first=True)
print("nn.TransformerEncoderLayer params:", f"{sum(p.numel() for p in builtin.parameters()):,}",
      "| same as our Block:", sum(p.numel() for p in builtin.parameters()) == per_block)
stack = nn.TransformerEncoder(builtin, num_layers=12, enable_nested_tensor=False)
print("nn.TransformerEncoder(12 layers) output shape:", tuple(stack(torch.randn(1, T, 768)).shape))


# ---------------------------------------------------------------------------
# Scene 15 - Quiz checks (answers go in the pinned comment)
# ---------------------------------------------------------------------------
section("S15 quiz checks")
q1 = FFN(1024)
print("Q1: d_model 1024 -> FFN hidden size:", q1.up.out_features)
q3 = Block(1024, 16)
print(f"Q3: params of one block at d_model 1024: {sum(p.numel() for p in q3.parameters()):,}"
      f"  (about 12 x 1024^2 = {12 * 1024**2:,})")
