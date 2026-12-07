# Query, Key, Value: scaled dot-product attention · code + architecture (Gen AI Masterclass Ep 24, Hindi)

Companion files for the video "Why Does Every LLM Divide by 8? (Query, Key, Value & Scaled Dot-Product Attention with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `qkv_attention.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `qkv_attention.ipynb` | The same code as a Jupyter notebook, one section per scene |
| `qkv-attention-architecture.png` / `.svg` | Architecture diagram: one "tap a word" request through the attention layer with tensor shapes, the 4-stage formula with code on each stage, the √d_k before/after, and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key)
```bash
conda create -n attention python=3.11 -y
conda activate attention
pip install torch numpy jupyter
python qkv_attention.py      # or: jupyter notebook qkv_attention.ipynb
```
The word vectors and the W_Q, W_K, W_V weights are tiny and hand-written (4 features: geography, money, noun, ambiguous) so you can follow every number. Real models learn these weights in training.

## What is inside
1. Problem: a static word vector for "bank" is the same in "river bank erosion" and "bank interest rate".
2. Attention as a soft dictionary: a Python dict needs the exact key, softmax gives a weighted match.
3. Problem: `scores = X @ X.T` (no Q/K/V) makes every word look mostly at itself.
4. Solution: three `nn.Linear` projections, W_Q, W_K, W_V.
5. The formula `softmax(Q Kᵀ / √d_k) V` step by step: "bank" becomes geography 0.95 or money 0.95 by context.
6. Why divide by √d_k: the spread of q·k grows like √d_k; without scaling softmax gives one word 1.0 and the gradient is 0.
7. Production bug: `softmax(dim=0)` on a batch mixes different questions. Solution: `dim=-1` plus an assert.
8. Hidden details: padding mask with `masked_fill(-inf)`, and n tokens → n² scores.
9. PyTorch already solves this: `F.scaled_dot_product_attention` (boolean mask: True = keep, the opposite of `masked_fill`).
