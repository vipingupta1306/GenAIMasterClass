# Vision-language models: code + architecture (Gen AI Masterclass Ep 31, Hindi)

Companion files for the video "Why Does a Blank Image Cost the Same Tokens as a Photo? (Patches, Vision Encoder & Projector)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `vision_language_models.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `vision_language_models.ipynb` | The same code as a Jupyter notebook, one cell per scene |
| `vision-language-models-architecture.png` / `.svg` | Architecture diagram: one photo from Rohan's app through resize/tiles, patchify, vision encoder, projector and the LLM sequence, plus four panels (pixels vs patches, positions, resolution + tiles, cost + context) and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n vlm python=3.11 -y
conda activate vlm
pip install numpy jupyter
python vision_language_models.py        # or: jupyter notebook vision_language_models.ipynb
```
Everything is NumPy with random weights (seed 0), so it runs in a few seconds. Shapes, counts and token numbers are exact; answers of a real model are not simulated.

## What is inside
1. Pixels as tokens: 336 × 336 = 112,896 tokens, 12.7 billion attention scores, 25.5 GB in fp16.
2. Patches: `patchify()` cuts the photo into 576 patches of 588 numbers; a blank image has the same count.
3. Patch embedding: one matrix multiply, identical to a stride-14 convolution (`allclose` True).
4. Positions: shuffle test, order is invisible to attention without position vectors (True) and visible with them (False); 332,929 scores instead of 12.7 billion.
5. The projector: a 1,024 vs 4,096 width mismatch (ValueError), solved by a 2-layer MLP (20,979,712 parameters, 0.3% of a 7B LLM); one sequence of 606 positions.
6. Context window: each image costs 576 tokens, 6 images fit a 4,096 window.
7. Resolution: a 12 px label becomes 3 px after resizing; tiling (AnyRes) gives 5 images, 2,880 tokens, 19.4× the attention work.
8. API cost: the published GPT-4o-class tile formula (765 tokens for 1,024 × 1,024 at high detail, 85 at low). Other models count differently, so check your model's documentation.
9. Two training stages: only the projector trains first (0.3% of weights), then projector + LLM.
10. Request builders for the OpenAI and Anthropic image APIs (no key needed to run) and the Hugging Face LLaVA loading lines (comments).
11. Quiz checks (answers in the pinned comment).
