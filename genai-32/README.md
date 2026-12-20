# Diffusion models: code + architecture (Gen AI Masterclass Ep 32, Hindi)

Companion files for the video "How Does AI Draw a Picture From Pure Noise? (Diffusion Models & Latent Diffusion with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `diffusion_models.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `diffusion_models.ipynb` | The same code as a Jupyter notebook, one cell per scene (already executed, outputs saved) |
| `diffusion-models-architecture.png` / `.svg` | Architecture diagram: prompt → text encoder → noise latent → denoising loop (cross-attention, guidance) → VAE decoder → image, plus four panels (forward noise, steps vs quality, classifier-free guidance, latent size) and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n diffusion python=3.11 -y
conda activate diffusion
pip install numpy jupyter
python diffusion_models.py        # or: jupyter notebook diffusion_models.ipynb
```
Everything is NumPy: a tiny diffusion model (a 3-layer MLP) is trained from scratch on 27 diagrams of 8×8 pixels (circle, square, triangle). Training takes about 30-60 seconds; the whole file runs in about a minute. Seeds are set in the code, so counts are exact; the percentages can move by 1-2 points on a different CPU, and timings depend on your machine.

## What is inside
1. The opening maths: a 4.27 GB model file ÷ 2.32 billion LAION-2B-en images = 1.84 bytes per image.
2. Why "noise in, image out" in one step fails: the network learns the blurry average of all diagrams.
3. Forward noise: DDPM linear schedule (β 0.0001 → 0.02, 1,000 steps); slow loop vs the one-line closed form `sqrt(abar[t])*x0 + sqrt(1-abar[t])*eps`.
4. Training: pick a random step t, add noise, the model predicts the noise; loss = MSE(predicted noise, real noise); 10% of prompts left empty for guidance.
5. Reverse process: DDPM 1,000 steps (ASCII frames from static to a circle), then DDIM with 50 / 10 / 2 steps: quality vs model calls.
6. Text conditioning: the 77-token limit of the CLIP text encoder (a long prompt loses its last words) and cross-attention shapes (4,096 latent positions × 77 tokens).
7. Classifier-free guidance: `eps_u + w * (eps_c - eps_u)` at w = 0, 1, 3, 7.5, 30.
8. Latent diffusion: 512×512×3 = 786,432 values vs 64×64×4 = 16,384 (48× fewer), attention pairs 4,096× fewer.
9. Practical: same prompt + same seed = identical image; why a 16-pixel letter gets only 2×2 latent cells.
10. Quiz checks (answers in the pinned comment).
11. The real Stable Diffusion call with Hugging Face `diffusers` (commented out, not tested here: needs a GPU and a ~4 GB download).
