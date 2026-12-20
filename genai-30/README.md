# Scaling laws: code + architecture (Gen AI Masterclass Ep 30, Hindi)

Companion files for the video "Why Did a 4× Smaller AI Model Win? (Scaling Laws, Chinchilla, FLOPs & Emergent Abilities with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `scaling_laws.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `scaling_laws.ipynb` | The same code as a Jupyter notebook, one cell per scene |
| `scaling-laws-architecture.png` / `.svg` | Architecture diagram: a training plan from GPU budget → MFU → C = 6ND → Chinchilla split → serving check → data check → eval, plus four panels (GPUs and FLOPs, power law, Chinchilla + serving, emergent or metric?) and a "what breaks → why → solution in code" table |

## Run it (plain Python 3, no installs, no GPU, no API key)
```bash
python scaling_laws.py                     # or: pip install jupyter && jupyter notebook scaling_laws.ipynb
```
Only the standard `math` module is used, so it runs instantly. Every number printed is exact; the comments show the expected output.

## What is inside
1. GPUs and FLOPs: planning with the H100 spec-sheet peak (989 TFLOPS) is a bug; multiply by MFU (about 40% assumed) and measure MFU from a trial run.
2. Training compute: C ≈ 6 × N × D (forward 2 + backward 4 FLOPs per parameter per token), checked on GPT-3 (3.15e23; paper: 3.14e23).
3. "Biggest model that fits the budget": 13B gets only 35B tokens (2.7 tokens per parameter).
4. Kaplan power law: every 10× parameters ≈ 16% lower loss, every 10× tokens ≈ 20% lower.
5. Chinchilla: about 20 tokens per parameter, N = √(C/120); the paper's fitted loss formula compares plans at the same compute (13B: 2.296 vs 4.8B: 2.244; Gopher 1.993 vs Chinchilla 1.937).
6. Hidden detail: Chinchilla optimises training, not serving (inference ≈ 2N FLOPs per token); the loss valley is flat, so a smaller model on more tokens is cheaper to serve; data is a budget too (≤ about 4 epochs of repeats).
7. Emergent abilities: exact match = p^k makes smooth per-digit progress look like a sudden jump (toy numbers); track a continuous metric too.
8. Quiz checks (answers in the pinned comment).

## Sources
Kaplan et al. 2020 (Scaling Laws for Neural Language Models) · Hoffmann et al. 2022 (Training Compute-Optimal Large Language Models, "Chinchilla") · Brown et al. 2020 (GPT-3) · Meta Llama 3 (15T+ training tokens) · Muennighoff et al. 2023 (Scaling Data-Constrained Language Models) · Wei et al. 2022 (Emergent Abilities of LLMs) · Schaeffer et al. 2023 (Are Emergent Abilities of LLMs a Mirage?) · NVIDIA H100 spec sheet. The fitted Chinchilla constants are the published ones; a 2024 replication argues they are rounded, so use them for comparisons, not exact optima.
