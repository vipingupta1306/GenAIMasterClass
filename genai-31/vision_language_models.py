"""
Gen AI Masterclass Ep 31 (Hindi) · Vision-language models: from pixels to image tokens
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.
Runs on a normal laptop CPU in a few seconds. Only dependency: NumPy (pip install numpy)
Sizes follow LLaVA-1.5 (CLIP ViT-L/14 at 336 px + a 2-layer MLP projector + a 7B LLM).
The weights here are RANDOM, so numbers show shapes, counts and behaviour, not a trained model.
Counts in the comments are exact outputs of this file (seed 0).
"""
import math
import numpy as np

rng = np.random.default_rng(0)

# --------------------------------------------------------------------------
# Sizes (LLaVA-1.5)
# --------------------------------------------------------------------------
IMG = 336          # the vision encoder takes a 336 x 336 image
PATCH = 14         # ViT-L/14: 14 x 14 pixel patches
GRID = IMG // PATCH            # 24 patches per side
N_PATCH = GRID * GRID          # 576
D_VIS = 1024       # vision encoder width
D_LLM = 4096       # LLM (7B) embedding width


# --------------------------------------------------------------------------
# S4 · PROBLEM: treat every pixel as a token
# --------------------------------------------------------------------------
n_pixels = IMG * IMG
print("S4 pixels as tokens:", n_pixels)                       # 112896
print("S4 attention scores :", f"{n_pixels ** 2:,}")          # 12,745,506,816 (one head, one layer)
print("S4 fp16 memory (GB) :", round(n_pixels ** 2 * 2 / 1e9, 1))  # 25.5
print("S4 same for 576     :", f"{N_PATCH ** 2:,}")           # 331,776


# --------------------------------------------------------------------------
# S5 · SOLUTION: cut the image into patches (a reshape, nothing more)
# --------------------------------------------------------------------------
def patchify(img, p=PATCH):
    h, w, c = img.shape
    g = h // p
    x = img.reshape(g, p, w // p, p, c)        # split rows and columns into blocks
    x = x.transpose(0, 2, 1, 3, 4)             # (row_block, col_block, p, p, c)
    return x.reshape(g * (w // p), p * p * c)  # one flat row per patch


photo = rng.integers(0, 256, size=(IMG, IMG, 3)).astype(np.float32)
patches = patchify(photo)
print("S5 patches shape    :", patches.shape)                          # (576, 588)
print("S5 patch 0 is the top-left 14x14:", np.array_equal(patches[0], photo[:14, :14].reshape(-1)))   # True
print("S5 patch 25 = row 1, col 1      :", np.array_equal(patches[25], photo[14:28, 14:28].reshape(-1)))  # True

blank = np.full((IMG, IMG, 3), 255, dtype=np.float32)       # a completely white image
print("S5 blank image patches:", patchify(blank).shape[0], "| busy photo patches:", patches.shape[0])  # 576 | 576


# --------------------------------------------------------------------------
# S6 · Patch embedding = one matrix multiply (the same thing as a stride-14 convolution)
# --------------------------------------------------------------------------
W_patch = rng.normal(0, 0.02, size=(PATCH * PATCH * 3, D_VIS)).astype(np.float32)   # 588 x 1024
tokens = (patches / 255.0) @ W_patch                                               # (576, 1024)
print("S6 patch embeddings :", tokens.shape)                                       # (576, 1024)
print("S6 patch-embed params:", f"{W_patch.size + D_VIS:,}")                        # 603,136

# the same numbers through a sliding window with stride 14 (what a Conv2d(kernel=14, stride=14) does)
win = np.lib.stride_tricks.sliding_window_view(photo / 255.0, (PATCH, PATCH, 3))[::PATCH, ::PATCH, 0]
conv_out = win.reshape(N_PATCH, -1) @ W_patch
print("S6 linear == conv   :", np.allclose(tokens, conv_out, atol=1e-4))            # True


# --------------------------------------------------------------------------
# S6 · HIDDEN DETAIL: attention has no idea where a patch sits, so we add positions
# --------------------------------------------------------------------------
def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


d = 32
Wq, Wk, Wv = (rng.normal(0, 0.2, size=(d, d)) for _ in range(3))


def attn(X):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    return softmax(Q @ K.T / math.sqrt(d)) @ V


X = rng.normal(size=(16, d))                   # 16 patch vectors
perm = rng.permutation(16)                     # shuffle the patches like a jigsaw
print("S6 shuffle, no positions  : outputs just shuffled ->",
      np.allclose(attn(X)[perm], attn(X[perm])))                                     # True  (order is invisible)
pos = rng.normal(size=(16, d))                 # one learned vector per grid position
print("S6 shuffle, with positions: outputs just shuffled ->",
      np.allclose(attn(X + pos)[perm], attn(X[perm] + pos)))                         # False (order now matters)

# cost: the encoder attends over 576 patches (+1 CLS), not 112,896 pixels
n_vit = N_PATCH + 1
print("S6 ViT scores / layer:", f"{n_vit ** 2:,}")                                   # 332,929
print("S6 fewer than pixels :", f"{(n_pixels ** 2) // (n_vit ** 2):,}x")              # 38,282x


# --------------------------------------------------------------------------
# S8 · PROBLEM: the vision encoder speaks 1024 numbers, the LLM expects 4096
# --------------------------------------------------------------------------
vision_feats = rng.normal(size=(N_PATCH, D_VIS)).astype(np.float32)    # what the encoder hands over
text_embeds = rng.normal(size=(30, D_LLM)).astype(np.float32)           # 30 text tokens in the LLM's space
try:
    np.concatenate([vision_feats, text_embeds])
except ValueError as e:
    print("S8 BUG: ValueError, widths 1024 vs 4096 cannot be stacked into one sequence")


# --------------------------------------------------------------------------
# S8 · SOLUTION: a small projector (2-layer MLP) maps patch vectors into the LLM's space
# --------------------------------------------------------------------------
def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


W1 = rng.normal(0, 0.02, size=(D_VIS, D_LLM)).astype(np.float32)
b1 = np.zeros(D_LLM, dtype=np.float32)
W2 = rng.normal(0, 0.02, size=(D_LLM, D_LLM)).astype(np.float32)
b2 = np.zeros(D_LLM, dtype=np.float32)


def projector(x):
    return gelu(x @ W1 + b1) @ W2 + b2


image_tokens = projector(vision_feats)
proj_params = W1.size + b1.size + W2.size + b2.size
print("S8 image tokens     :", image_tokens.shape)                       # (576, 4096)
print("S8 projector params :", f"{proj_params:,}")                       # 20,979,712
print("S8 vs a 7B LLM      :", f"{proj_params / 7e9:.2%}")                # 0.30%

# build ONE sequence: [text] [576 image tokens] [text]; the LLM just sees 606 positions
before, after = text_embeds[:10], text_embeds[10:]       # "USER:" ...  <image>  ... "What is R1?"
sequence = np.concatenate([before, image_tokens, after[:20]])
print("S8 LLM input        :", sequence.shape)                           # (606, 4096)


# --------------------------------------------------------------------------
# S9 · Every image eats the context window (Ep 29): how many fit?
# --------------------------------------------------------------------------
def images_that_fit(n_ctx, text_tokens, max_new, tokens_per_image=N_PATCH):
    return (n_ctx - text_tokens - max_new) // tokens_per_image


print("S9 images in 4,096 window:", images_that_fit(4096, 100, 512))     # 6
print("S9 images in 8,192 window:", images_that_fit(8192, 100, 512))     # 13


# --------------------------------------------------------------------------
# S10 · PROBLEM: resolution. Rohan's circuit photo is 1344 x 1008, the encoder takes 336 x 336
# --------------------------------------------------------------------------
def text_height_after_resize(text_px, w, h, size=IMG):
    return text_px * min(size / w, size / h)


label_px = 12                                      # a resistor label is 12 px tall in the photo
print("S10 label height after resize:", text_height_after_resize(label_px, 1344, 1008), "px")   # 3.0
print("S10 one patch is", PATCH, "px wide -> the label is a smudge inside a single patch")


# SOLUTION: AnyRes tiling (LLaVA-NeXT idea): cut the photo into 336 x 336 tiles + one small overview
GRIDS = [(1, 2), (2, 1), (2, 2), (1, 3), (3, 1)]           # (cols, rows) of 336 px tiles


def anyres_tokens(w, h):
    def quality(g):
        cols, rows = g
        return min(cols * IMG / w, rows * IMG / h, 1.0)     # 1.0 = no shrinking at all
    best = max(GRIDS, key=lambda g: (quality(g), -g[0] * g[1]))
    tiles = best[0] * best[1]
    return best, tiles + 1, (tiles + 1) * N_PATCH           # +1 for the overview image


grid, n_img, n_tok = anyres_tokens(672, 672)
print("S10 AnyRes 672x672  :", grid, f"{n_img} images ->", f"{n_tok:,}", "tokens")   # (2, 2) 5 images -> 2,880 tokens
print("S10 label height with tiles:", text_height_after_resize(label_px, 672, 672, size=672), "px")  # 12.0: readable
print("S10 LLM attention cost vs one image:",
      f"{((n_tok + 100) / (N_PATCH + 100)) ** 2:.1f}x")                              # 19.4x  ((2980/676)^2)


# --------------------------------------------------------------------------
# S11 · What APIs charge: tiles (published GPT-4o-class formula, detail="high")
#        Other models count differently (Anthropic: 28 px patches), check the docs of YOUR model.
# --------------------------------------------------------------------------
def gpt4o_high_detail_tokens(w, h):
    s = min(1.0, 2048 / max(w, h))                  # 1) fit inside 2048 x 2048
    w, h = w * s, h * s
    s = 768 / min(w, h)                             # 2) shortest side -> 768
    w, h = w * s, h * s
    tiles = math.ceil(w / 512) * math.ceil(h / 512)  # 3) 512 px tiles
    return 85 + 170 * tiles                          # base + 170 per tile


print("S11 1024x1024 high  :", gpt4o_high_detail_tokens(1024, 1024))        # 765
print("S11 2048x4096 high  :", gpt4o_high_detail_tokens(2048, 4096))        # 1105
print("S11 4032x3024 phone :", gpt4o_high_detail_tokens(4032, 3024))        # 765  (same as 1024x768: the API shrinks it anyway)
print("S11 detail='low'    : 85 (fixed, any size)")
print("S11 1536x1024 high  :", gpt4o_high_detail_tokens(1536, 1024))        # 1105


# --------------------------------------------------------------------------
# S12 · How the projector learns: LLaVA's two stages (who is trainable?)
# --------------------------------------------------------------------------
params = {"vision_encoder": 0.3e9, "projector": proj_params, "llm": 7e9}   # ~sizes
stages = {
    "stage 1 · align   (558K image-caption pairs)": {"vision_encoder": False, "projector": True, "llm": False},
    "stage 2 · instruct(665K image-instruction examples)": {"vision_encoder": False, "projector": True, "llm": True},
}
total = sum(params.values())
for name, flags in stages.items():
    trainable = sum(params[k] for k, on in flags.items() if on)
    print(f"S12 {name}: trainable {trainable / 1e6:,.0f}M ({trainable / total:.1%} of all weights)")
# stage 1: 21M (0.3%)   stage 2: 7,021M (95.9%)


# --------------------------------------------------------------------------
# S13 · Using it. These two only BUILD the request (no key needed); run them with your own key.
# --------------------------------------------------------------------------
import base64


def openai_request(png_bytes, question, detail="high"):
    b64 = base64.b64encode(png_bytes).decode()
    return {"model": "gpt-4o",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": detail}}]}]}


def anthropic_request(png_bytes, question):
    b64 = base64.b64encode(png_bytes).decode()
    return {"model": "claude-sonnet-4-5", "max_tokens": 512,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": question}]}]}


req = openai_request(b"\x89PNG...", "Read every resistor label in this circuit.")
print("S13 request keys    :", list(req["messages"][0]["content"][1]["image_url"].keys()))   # ['url', 'detail']
# Open model on your own machine (needs transformers + a GPU):
#   from transformers import LlavaForConditionalGeneration, AutoProcessor
#   model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf")
#   proc  = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
#   inputs = proc(images=image, text="USER: <image>\nRead every label. ASSISTANT:", return_tensors="pt")
#   inputs["input_ids"] contains 576 <image> placeholders for the one picture


# --------------------------------------------------------------------------
# Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
print("Q1 448x448, 14 px patches:", (448 // 14) ** 2)                       # 1024
print("Q2 GPT-4o high 1536x1024 :", gpt4o_high_detail_tokens(1536, 1024))   # 1105
print("Q3 336px images in 4,096 window, 100 text, 512 answer:", images_that_fit(4096, 100, 512))  # 6
