# Encoder vs decoder: BERT, GPT, T5: code + architecture (Gen AI Masterclass Ep 28, Hindi)

Companion files for the video "Why Does Google Search Use an AI That Can't Write a Sentence? (Encoder vs Decoder: BERT, GPT & T5 with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `encoder_vs_decoder.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `encoder_vs_decoder.ipynb` | The same code as a Jupyter notebook, one cell per scene |
| `encoder-vs-decoder-architecture.png` / `.svg` | Architecture diagram: a doubt through tokens and one attention layer, the full (encoder) and causal (decoder) masks side by side, T5's cross-attention bridge, and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n encdec python=3.11 -y
conda activate encdec
pip install numpy
python encoder_vs_decoder.py
```
Everything is NumPy with tiny random vectors (seed 0), so it runs in under a second and prints the same numbers you see in the video. The Hugging Face lines (`AutoModelForMaskedLM`, `AutoModelForCausalLM`, `AutoModelForSeq2SeqLM`) are commented out: they need `pip install transformers torch` and a model download.

## What is inside
1. Problem: a causal (decoder) mask cannot see words on its right, so "bank" gets the same vector in "the bank approved my loan" and "the bank was flooded by the river".
2. Problem: a full (encoder) mask lets a next-word predictor see the answer (attention on later words 0.517 vs 0.0).
3. Solution: the mask is the difference: `np.ones` (encoder) vs `np.tril` (decoder).
4. Encoder-only (BERT): masked-language-model training, ~15% of positions give a loss (150 of 1,000).
5. Decoder-only (GPT): a loss at every position (999 of 1,000); old tokens never change when a new one arrives.
6. Encoder-decoder (T5): a decoder block has no input for the source; cross-attention (weights [3, 5]) is the solution; span corruption with sentinel tokens; text-to-text prefixes.
7. Picking the right family, and the Hugging Face `Auto…` classes.
8. Quiz checks (answers in the pinned comment).
