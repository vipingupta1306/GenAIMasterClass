# The transformer block: FFN, residuals, LayerNorm, stacking · code + architecture (Gen AI Masterclass Ep 27, Hindi)

Companion files for the video "Why Did Adding More Layers Make the Model Worse? (Transformer Block: FFN, Residual Connections & LayerNorm with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `transformer_block.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `transformer_block.ipynb` | The same code as a Jupyter notebook, one section per scene |
| `transformer-block-architecture.png` / `.svg` | Architecture diagram: one tap-a-word request through N pre-LN transformer blocks (LayerNorm → attention → + → LayerNorm → FFN → +, the residual highway), real "remove a part → what breaks" outputs, where the weights live (GPT-2 small = 124,439,808), and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n block python=3.11 -y
conda activate block
pip install torch jupyter
python transformer_block.py      # or: jupyter notebook transformer_block.ipynb
```
Runs in about a minute on a laptop CPU (the post-LN vs pre-LN training in Scene 12 takes most of it). Weights are random with fixed seeds, toy width d = 64, so the numbers show how each design behaves, not a trained LLM. Exact decimals can differ slightly between PyTorch versions; the direction of every result stays the same.

## What is inside
1. Problem: 12 attention-only layers make all 4 tokens of "divide 5 by 2" the same vector (similarity 1.0) and the gradient at layer 1 practically zero.
2. Solution 1: residual connection `h = h + attn(h)`: tokens stay distinct, the gradient reaches layer 1.
3. Solution 2: the feed-forward network (per token, d → 4d → GELU → d); without GELU it collapses into one Linear layer; at GPT-2 size it holds 2/3 of the block's weights.
4. Problem: with residual + FFN and no normalization the numbers grow (std 1 → 45 by layer 48). Solution 3: LayerNorm before every sub-layer.
5. Bug: BatchNorm instead of LayerNorm (output depends on the rest of the batch and padding; a single example raises ValueError).
6. Hidden detail: post-LN (2017) vs pre-LN (GPT-2, Llama): identity path, and 24-block training with and without warmup.
7. Stacking N blocks, the exact GPT-2 small parameter count, and PyTorch's `nn.TransformerEncoderLayer(norm_first=True)` with the same parameters.
8. Quiz checks (answers in the pinned comment).
