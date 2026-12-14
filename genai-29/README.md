# Context window and KV cache: code + architecture (Gen AI Masterclass Ep 29, Hindi)

Companion files for the video "Why Does One Long Chat Eat 16 GB of GPU? (Context Window, KV Cache & Lost in the Middle with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `context_window_kv_cache.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `context_window_kv_cache.ipynb` | The same code as a Jupyter notebook, one cell per scene |
| `context-window-kv-cache-architecture.png` / `.svg` | Architecture diagram: one request from the prompt builder through prompt cache, prefill, KV cache and the decode loop, plus four panels (context budget, n² cost, KV cache memory, lost in the middle) and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n kvcache python=3.11 -y
conda activate kvcache
pip install numpy jupyter
python context_window_kv_cache.py        # or: jupyter notebook context_window_kv_cache.ipynb
```
Everything is NumPy with a tiny random 2-layer decoder (seed 0), so it runs in a few seconds. Counts and memory numbers are exact; timings depend on your CPU (the ratios are what matter).

## What is inside
1. Context window = one budget for prompt + answer: 8,922 tokens > 8,192 → error; trimming history is not enough; sending top-4 chunks fits.
2. Quadratic cost: attention builds an n × n score matrix, 2× tokens ≈ 4× time; 128K tokens = 17.2 billion scores per head per layer.
3. Generation without a cache: K and V recomputed for every old token (439,800 rows for a 1,000-token prompt + 200-token answer).
4. KV cache: prefill once, then append one k, v per step (2,398 rows, 183× fewer, identical tokens).
5. Hidden detail: caching is only correct because the decoder is causal (with no mask, old keys change: False).
6. KV cache memory: `2 × layers × kv_heads × head_dim × tokens × bytes`; Llama 3.1 8B at 128K = 16 GiB (64 GiB without grouped-query attention).
7. Prompt caching: a timestamp at the top kills prefix reuse (0 tokens); stable prefix first reuses 7,750 tokens. Real API shape for Anthropic `cache_control` and OpenAI `cached_tokens` in comments.
8. Lost in the middle: reorder chunks so the best sit at the start and end (same idea as LangChain's `LongContextReorder`).
9. Quiz checks (answers in the pinned comment).
