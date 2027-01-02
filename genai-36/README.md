# Knowledge distillation and small models: code + architecture (Gen AI Masterclass Ep 36, Hindi)

Companion files for the video "How Can a 3.8B Phone Model Rival a 47B One? (Knowledge Distillation & Small Models with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `distillation_slm.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `distillation_slm.ipynb` | The same code as a Jupyter notebook, one cell per scene (already executed, outputs saved) |
| `distillation-slm-architecture.png` / `.svg` | Architecture diagram: inputs → frozen teacher → soft targets (temperature T) → distillation loss ← student (trained), plus accuracy results, student size and temperature sweeps, the on-device memory table, the three kinds of distillation and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n distill python=3.11 -y
conda activate distill
pip install numpy jupyter
python distillation_slm.py        # or: jupyter notebook distillation_slm.ipynb
```
Everything is NumPy. A big teacher network (32 → 256 → 256 → 8, 76,296 parameters) is trained on a synthetic 8-class problem (cat, dog, fox, wolf, car, truck, bus, van; classes in the same family look alike). A tiny student (32 → 16 → 8, 664 parameters) then learns from hard labels, from the teacher's soft targets, and from the teacher's answers only. The whole file runs in about 30 seconds on a laptop CPU. Seeds are set in the code, so the numbers are repeatable; they can move by a point on a different CPU, and timings depend on your machine.

## What is inside
1. The size problem: weights GB = params × bits / 8 (a 7B model in 16-bit is 14 GB, a phone has about 4 GB free).
2. Hard labels vs the teacher's soft targets (dark knowledge): one dog image, and the whole test set (same-family wrong classes get about 8× more probability).
3. Temperature: `softmax(z / T)` at T = 1, 2, 4, 8.
4. The distillation loss `alpha*CE + (1-alpha)*T^2*KL`, a numerical gradient check, and why the T² factor is needed (the soft gradient shrinks as T grows without it).
5. The experiment: hard labels (300), soft targets on the same 300, soft targets + 6,000 unlabeled inputs, black-box (teacher answers only), true labels on all 6,300 (the costly reference), mean of 3 seeds; speed; the student inherits the teacher's mistakes.
6. Student size sweep (hidden 4 … 64) and temperature sweep (T = 1 … 16).
7. DistilBERT's layer-initialisation idea in one line (`teacher_layers[::2]`).
8. Small language models: tokens per parameter for Phi-3-mini (868) vs Chinchilla's about 20.
9. On-device AI: weights memory, fits-on-phone check, and the tokens-per-second ceiling from memory bandwidth (50 GB/s and 4 GB free RAM are stated assumptions).
10. Quiz checks (answers in the pinned comment).
11. The real Hugging Face distillation loss (`Trainer.compute_loss` with `F.kl_div`), commented out, not tested here: needs torch, a GPU and two models with the same tokenizer.

Papers and reports: Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network" (2015, arXiv 1503.02531) · Sanh et al., "DistilBERT" (2019, arXiv 1910.01108) · Abdin et al., "Phi-3 Technical Report" (2024, arXiv 2404.14219).
