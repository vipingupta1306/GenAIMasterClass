# Positional encoding and RoPE: code + architecture (Gen AI Masterclass Ep 26, Hindi)

Companion files for the video "How Did Dividing by 4 Make Llama Read 4× More? (Positional Encoding, Sinusoidal & RoPE with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `positional_encoding_rope.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `positional-encoding-rope-architecture.png` / `.svg` | Architecture diagram: one question through the encoder (tokens + positions → attention with RoPE on Q/K → answer cache), the sinusoidal heatmap, a RoPE rotation pair, and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n rope python=3.11 -y
conda activate rope
pip install numpy
python positional_encoding_rope.py
```
Everything is NumPy with tiny random vectors (seed 0), so it runs in under a second and prints the same numbers you see in the video.

## What is inside
1. Problem: attention alone ignores word order: "divide 5 by 2" and "divide 2 by 5" get similarity 1.0; "dog" gets the same output in "dog bites man" and "man bites dog".
2. Naive ideas that fail: adding the raw position number (meaning drowns at position 1000); a learned table with 1,024 rows (`IndexError` at position 1024).
3. Solution 1: sinusoidal positional encoding (bounded, unique, any length; dot product depends only on distance).
4. Problem: adding position mixes word and absolute position, so the same pair at the same distance gets different scores.
5. Solution 2: RoPE, rotating q and k so the score depends only on m − n (and length is preserved).
6. Hidden detail: rotate after the Q/K projection, inside every attention layer; V is not rotated.
7. Context extension: angles never seen in training, position interpolation (positions ÷ 4), Hugging Face `rope_scaling`, a bigger RoPE base.
8. Quiz checks (answers in the pinned comment).
