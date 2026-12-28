# LoRA and QLoRA: code + architecture (Gen AI Masterclass Ep 35, Hindi)

Companion files for the video "How Did a 780 GB Fine-Tune Fit on One GPU? (LoRA & QLoRA Explained with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `lora_qlora.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `lora_qlora.ipynb` | The same code as a Jupyter notebook, one cell per scene (already executed, outputs saved) |
| `lora-qlora-architecture.png` / `.svg` | Architecture diagram: input x → frozen W (4-bit NF4) + LoRA adapter A → B (scaled by α/r) → sum → output, the adapter shelf (merge or swap), four panels (memory for a 7B fine-tune, low rank, rank sweep, catastrophic forgetting) and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n lora python=3.11 -y
conda activate lora
pip install numpy jupyter
python lora_qlora.py        # or: jupyter notebook lora_qlora.ipynb
```
Everything is NumPy. A tiny network (32 → 128 → 128 → 6) is "pretrained" on one task and then fine-tuned on a new one, with full fine-tuning, LoRA and QLoRA. The whole file runs in about 25-70 seconds on a laptop CPU. Seeds are set in the code, so the numbers are repeatable; they can move by a point on a different CPU, and timings depend on your machine.

## What is inside
1. Full fine-tuning memory: 12 bytes per parameter (16-bit weights + 16-bit grads + Adam's two fp32 states). LLaMA-65B → 780 GB; Llama-2-7B (6,738,415,616 params) → 80.9 GB before activations; 13.5 GB per saved copy.
2. Low rank: `W_eff = W + (alpha / r) * B @ A` with B initialised to zeros; a 4096×4096 update (16,777,216 numbers) vs r=8 (65,536, 256× fewer); SVD shows a real full-fine-tuning update is nearly low-rank.
3. Exact LoRA counts for Llama-2-7B: r=8 on q,v = 4,194,304 (0.0622%); r=16 on all 7 linear layers = 39,976,960 (0.593%); adapter file 8.4 MB.
4. Catastrophic forgetting: full fine-tuning vs LoRA, detaching the adapter (base untouched), and mixing 25% old data back in.
5. Rank sweep r = 1 … 32 with alpha = 2r.
6. Merging an adapter into W (identical outputs, no extra inference cost) and unmerging it.
7. QLoRA pieces: blockwise 4-bit NF4 vs plain INT4 error, double quantization (0.5 → 0.127 bits per parameter), 4-bit base memory for 7B and 65B, and LoRA trained on top of a frozen 4-bit base.
8. Quiz checks (answers in the pinned comment).
9. The real Hugging Face code (`transformers` + `peft` + `bitsandbytes`: `BitsAndBytesConfig(nf4, double quant)`, `LoraConfig`, `optim="paged_adamw_8bit"`, `merge_and_unload()`), commented out, not tested here: needs an NVIDIA GPU and a model download.

Papers: LoRA, Hu et al. 2021 (arXiv 2106.09685) · QLoRA, Dettmers et al. 2023 (arXiv 2305.14314).
