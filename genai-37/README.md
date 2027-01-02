# Running models locally: code + architecture (Gen AI Masterclass Ep 37, Hindi)

Companion files for the video "Delete 75% of a Model's Bits and It Still Works? (Quantization, Ollama & vLLM Explained)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `run_models_locally.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `run_models_locally.ipynb` | The same code as a Jupyter notebook, one cell per scene (already executed, outputs saved) |
| `models-locally-architecture.png` / `.svg` | Architecture diagram: FP16 weights → block-wise quantization → GGUF → Ollama (laptop, 1-5 users) or vLLM (GPU, many users), with panels for memory maths, KV cache naive vs paged, static vs continuous batching, and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n local-llm python=3.11 -y
conda activate local-llm
pip install numpy jupyter
python run_models_locally.py        # or: jupyter notebook run_models_locally.ipynb
```
Only NumPy is needed. The whole file runs in a few seconds. Seeds are fixed, so the numbers are repeatable; they can move a little on a different CPU.

## What is inside
1. Memory maths: Llama-2-7B (6,738,415,616 params) and 70B (68,976,648,192) in FP32 / FP16 / INT8 / INT4, and the bandwidth bound `tokens/s <= bandwidth / model bytes`.
2. Quantization from scratch: absmax INT8/INT4, the outlier problem (error 99.9%), block-wise scales as the solution (11.5%), FP16 overflow vs BF16.
3. A toy network quantized to 8 / 6 / 4 / 3 / 2 bits (the 2-bit cliff).
4. GGUF: bits per weight of Q8_0 / Q4_0 / Q4_K, Llama-2-7B file sizes, reading a GGUF header.
5. Ollama: the local `/api/chat` call and tokens per second (skipped automatically if Ollama is not running), plus the one-line `base_url` switch from a cloud client.
6. Serving many users: KV-cache bytes per token, naive "reserve max length" vs a PagedAttention-style `BlockAllocator` (block table, prefix sharing), static vs continuous batching.
7. The real vLLM code (`vllm serve`, `LLM(...)`, AWQ), commented out: needs an NVIDIA GPU, not tested here.
8. Quiz checks (answers in the pinned comment).

Honest limits: the toy network is not an LLM, and the serving simulation counts only KV-cache memory (not compute or activations), so its gain is bigger than the 2-4x throughput reported in the vLLM paper. The Ollama call and the vLLM snippets were not run in the build container.

Papers: PagedAttention / vLLM, Kwon et al. 2023 (arXiv 2309.06180) · LLM.int8(), Dettmers et al. 2022 (arXiv 2208.07339).
