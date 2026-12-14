"""
Gen AI Masterclass Ep 28 (Hindi) · Encoder vs decoder: BERT, GPT, T5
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
# Toy model: one embedding per word, one attention layer (same as Ep 24)
# --------------------------------------------------------------------------
words = ("the bank approved my loan was flooded by river "
         "thank you for inviting me to your party last week").split()
vocab = {w: rng.normal(size=d) for w in dict.fromkeys(words)}
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))


def embed(text):
    return np.stack([vocab[w] for w in text.split()])           # [n_tokens, d]


def attention(X, mask=None):
    """Scaled dot-product attention. mask[i, j] = True means token i may look at token j."""
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(d)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)                   # blocked cells -> weight 0
    w = softmax(scores)
    return w @ V, w                                             # output [n, d], weights [n, n]


def causal_mask(n):
    return np.tril(np.ones((n, n), dtype=bool))                 # lower triangle = past only


A = embed("the bank approved my loan")                          # bank = money
B = embed("the bank was flooded by the river")                  # bank = river side

# --------------------------------------------------------------------------
# S3 · PROBLEM 1: a causal (decoder) mask cannot understand a word from its right side
# --------------------------------------------------------------------------
outA, _ = attention(A, causal_mask(len(A)))
outB, _ = attention(B, causal_mask(len(B)))
print("S3 causal: 'bank' vector same in both sentences:", np.allclose(outA[1], outB[1]))
# -> True   ('bank' only sees 'the bank', so river-bank and money-bank look identical)

# --------------------------------------------------------------------------
# S3 · PROBLEM 2: a full (encoder) mask cannot be used to generate: it sees the answer
# --------------------------------------------------------------------------
_, w_full = attention(A)                                        # no mask: everyone sees everyone
_, w_causal = attention(A, causal_mask(len(A)))
print("S3 full   : attention of 'bank' on the words AFTER it =", round(float(w_full[1, 2:].sum()), 4))
print("S3 causal : attention of 'bank' on the words AFTER it =", round(float(w_causal[1, 2:].sum()), 4))
# -> 0.517 vs 0.0   (with a full mask, a next-word predictor can just copy the answer)

# --------------------------------------------------------------------------
# S5/S6 · SOLUTION: the only difference is the mask
# --------------------------------------------------------------------------
n = 5
full = np.ones((n, n), dtype=bool)                              # ENCODER: every token sees every token
causal = np.tril(np.ones((n, n), dtype=bool))                   # DECODER: token i sees tokens 0..i
print("S5 causal mask for 5 tokens:\n", causal.astype(int))

outA_full, _ = attention(A)                                     # encoder style (mask=None)
outB_full, _ = attention(B)
print("S5 encoder: 'bank' vector same in both sentences:", np.allclose(outA_full[1], outB_full[1]))
print("S5 cos('bank' in A, 'bank' in B) with full mask  :", round(cos_sim(outA_full[1], outB_full[1]), 4))
# -> False, cosine 0.692: the two 'bank' vectors now differ, so they can be tagged separately

# --------------------------------------------------------------------------
# S6 · ENCODER (BERT): masked-language-model training sees only ~15% of tokens
# --------------------------------------------------------------------------
n_tokens = 1000
chosen = rng.random(n_tokens) < 0.15                            # BERT picks ~15% of positions
kind = rng.random(chosen.sum())                                 # of those: 80% [MASK], 10% random, 10% unchanged
print("S6 BERT : positions that give a loss =", int(chosen.sum()), "of", n_tokens)
print("S6 BERT : [MASK] / random / unchanged =",
      int((kind < .8).sum()), "/", int(((kind >= .8) & (kind < .9)).sum()), "/", int((kind >= .9).sum()))

# --------------------------------------------------------------------------
# S7 · DECODER (GPT): causal mask + next-token loss gives a loss at EVERY position
# --------------------------------------------------------------------------
print("S7 GPT  : positions that give a loss =", n_tokens - 1, "of", n_tokens)

# why generating one token at a time works: old tokens never change when a new one is added
x5 = embed("the bank approved my loan")
o4, _ = attention(x5[:4], causal_mask(4))
o5, _ = attention(x5, causal_mask(5))
print("S7 causal: adding a word leaves earlier vectors unchanged:", np.allclose(o4, o5[:4]))
f4, _ = attention(x5[:4])
f5, _ = attention(x5)
print("S7 full  : adding a word leaves earlier vectors unchanged:", np.allclose(f4, f5[:4]))
# -> True for causal, False for full

# --------------------------------------------------------------------------
# S8 · ENCODER-DECODER (T5): the decoder needs the source -> cross-attention
# --------------------------------------------------------------------------
src1 = embed("thank you for inviting me")                       # source sentence, 5 tokens
src2 = embed("the bank approved my loan")                       # a completely different source
tgt = embed("you to your")[:3]                                  # 3 tokens the decoder has produced so far


def decoder_without_source(T):
    return attention(T, causal_mask(len(T)))[0]                 # only masked self-attention


def decoder_block(T):                                           # PROBLEM: look at the signature,
    return attention(T, causal_mask(len(T)))[0]                 # there is no argument for the source!


print("S8 decoder_block(tgt) shape:", decoder_block(tgt).shape, "-> the source sentence cannot get in")

Wq2, Wk2, Wv2 = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))


def cross_attention(T, E):
    Q = T @ Wq2                                                 # queries come from the DECODER  [3, d]
    K, V = E @ Wk2, E @ Wv2                                     # keys, values come from the ENCODER [5, d]
    w = softmax(Q @ K.T / np.sqrt(d))                           # [3, 5]: each target token looks at the source
    return w @ V, w


def run_encoder(S):
    return attention(S)[0]                                      # encoder = full mask


ca1, w1 = cross_attention(tgt, run_encoder(src1))
ca2, w2 = cross_attention(tgt, run_encoder(src2))
print("S8 cross-attention weights shape:", w1.shape, " rows sum to 1:", np.allclose(w1.sum(1), 1))
print("S8 cross-attention, source 1 vs source 2 -> same output:", np.allclose(ca1, ca2))
# -> shape (3, 5), rows sum to 1: True ; same output: False (now the decoder reads the source)


# T5 pre-training: "span corruption" with sentinel tokens (Raffel et al. 2019, Figure 2)
def span_corrupt(tokens, spans):
    """spans = [(start, end), ...]; returns (encoder input, decoder target)."""
    inp, tgt_out, i, s = [], [], 0, 0
    for (a, b) in spans:
        inp += tokens[i:a] + [f"<extra_id_{s}>"]
        tgt_out += [f"<extra_id_{s}>"] + tokens[a:b]
        i, s = b, s + 1
    inp += tokens[i:]
    tgt_out += [f"<extra_id_{s}>"]
    return " ".join(inp), " ".join(tgt_out)


sent = "Thank you for inviting me to your party last week .".split()
enc_in, dec_out = span_corrupt(sent, [(2, 4), (8, 9)])
print("S8 T5 encoder input :", enc_in)
print("S8 T5 decoder target:", dec_out)
# -> Thank you <extra_id_0> me to your party <extra_id_1> week .
# -> <extra_id_0> for inviting <extra_id_1> last <extra_id_2>

# T5 treats every task as text -> text, just add a prefix
print('S8 T5 task prefix: "translate English to German: That is good."  ->  "Das ist gut."')

# --------------------------------------------------------------------------
# S9 · hidden details + picking the right model (Hugging Face class names; needs
#      `pip install transformers torch` and a download, so NOT run here)
# --------------------------------------------------------------------------
# from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoModelForSeq2SeqLM
# AutoModelForMaskedLM.from_pretrained("bert-base-uncased")   # encoder only  (understand)
# AutoModelForCausalLM.from_pretrained("gpt2")                # decoder only  (generate)
# AutoModelForSeq2SeqLM.from_pretrained("t5-small")           # encoder + decoder (transform)

PICK = {
    "classify / tag every word / embeddings / search": "encoder  (BERT family)",
    "chat / write / code / reason":                    "decoder  (GPT, Llama, Qwen family)",
    "translate / summarise / speech-to-text":          "encoder-decoder  (T5, Whisper)",
}
for task, model in PICK.items():
    print(f"S9 {task:<50} -> {model}")

# --------------------------------------------------------------------------
# S12 · quiz checks (answers are in the pinned comment)
# --------------------------------------------------------------------------
m = causal_mask(4).astype(int)
print("Q1 causal mask, row 2 (token 3 of 4):", m[2])          # [1 1 1 0]
print("Q2 cross-attention weights for 6 target and 9 source tokens -> shape", (6, 9))
print("Q3 BERT loss positions in a 512-token text ~", round(512 * 0.15), "; GPT:", 511)
