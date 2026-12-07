# Multi-head attention: code + architecture (Gen AI Masterclass Ep 25, Hindi)

Companion files for the video "Why Did Cutting Attention Into 8 Pieces Make It Smarter? (Multi-Head Attention, Concat & Projection with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `multi_head_attention.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `multi_head_attention.ipynb` | The same code as a Jupyter notebook, one section per scene |
| `multi-head-attention-architecture.png` / `.svg` | Architecture diagram: the tensor flow with shapes (split → 8 heads in parallel → concat → W_O), one head vs two heads on the Ram/Shyam sentence, and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key)
```bash
conda create -n mha python=3.11 -y
conda activate mha
pip install torch numpy jupyter
python multi_head_attention.py      # or: jupyter notebook multi_head_attention.ipynb
```
Everything is toy-sized (6 tokens, synthetic data), so the whole file runs in about 10-20 seconds.

## What is inside
1. Problem: one head = one softmax = one weighted average. "Ram ने Shyam को letter लिखा" and the swapped sentence give the same output (`allclose` → True).
2. Solution: two smaller heads, each with its own W_Q, W_K, W_V; swapped sentences now differ. A trained demo: 1 head 68% vs 4 heads 100% with the same 1,088 parameters.
3. Splitting d_model into heads: `view(B, T, h, d_head).transpose(1, 2)`; problem: a direct `view(B, h, T, d_head)` has the right shape but mixes tokens.
4. All heads in one batched matmul (`[B, h, T, T]`); scale by √d_head, not √d_model.
5. Concat: problem `view` after `transpose` crashes; solution `.contiguous().view(...)`. Why the W_O output projection is needed (without it a head's change stays in its own 64 dims).
6. Same parameters for 1 or 8 heads (1,050,624 at 512 dims); `embed_dim` must divide by `num_heads`.
7. PyTorch built-ins: `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, and grouped-query attention with `repeat_interleave`.
