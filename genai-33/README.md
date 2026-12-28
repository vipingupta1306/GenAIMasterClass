# The training pipeline: code + architecture (Gen AI Masterclass Ep 33, Hindi)

Companion files for the video "Why Did a 100× Smaller Model Win? (Pretraining, SFT, RLHF & DPO Explained)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `training_pipeline.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `training_pipeline.ipynb` | The same code as a Jupyter notebook, one cell per scene (already executed, outputs saved) |
| `training-pipeline-architecture.png` / `.svg` | Architecture diagram: raw web → clean + dedup → pretraining (base model) → SFT → preference pairs → RLHF or DPO → chat model, plus four panels (data cleaning, next-token pretraining, SFT loss masking, reward model / reward hacking / DPO) and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU, no downloads)
```bash
conda create -n trainpipe python=3.11 -y
conda activate trainpipe
pip install numpy jupyter
python training_pipeline.py          # or: jupyter notebook training_pipeline.ipynb
```
Requirements: Python 3.9+ and NumPy (tested with NumPy 2.2 and 2.5). Everything else is the standard library (`hashlib`, `re`, `time`). The whole file runs in about 25-40 seconds on a laptop CPU. Seeds are set, so the numbers it prints are the numbers in the video; only the timing line depends on your machine.

## What is inside
1. The opening maths: 175B ÷ 1.3B (InstructGPT vs GPT-3), and how long a person would need to read Llama 3's 15T+ tokens.
2. Data: a toy web dump of 440 pages (textbook pages, exam papers, one coaching ad copied everywhere, menus, junk). Exact dedup with an MD5 hash, near dedup with 3-word shingles and Jaccard similarity, then quality filters: 440 → 235 → 136 → 134 pages, ad share 30% → 0.4%.
3. Pretraining: inputs = tokens, targets = the same tokens shifted by one (self-supervised). A tiny next-word model (last two words + the last shape word, trained by gradient descent on cross-entropy): loss 5.26 → 0.57. Raw-trained model writes the ad in 39% of new documents, clean-trained in 1%.
4. Base model vs chat model: asked "triangle ka area kaise nikalein ?", the base model starts the next exam question 84/100 times and answers 0 times.
5. SFT / instruction tuning: chat template (`<user> ... <assistant> ... <end>`) and the loss mask (0 on user tokens, 1 on assistant tokens). Full loss: the model writes the student's question 98/100 times; masked: 2/100. After SFT it answers 98/100 times.
6. Reward model: 3,000 preference pairs, Bradley-Terry loss `-log(sigmoid(r_chosen - r_rejected))`. It agrees with the (noisy) labellers 71% of the time and also learns "longer = better" (+0.59 per 10 words).
7. RLHF and reward hacking: maximising that reward alone pads the answer with 80 filler words (reward 2.69 → 7.43, true quality 2.0 → −6.0). With a KL penalty to the SFT model (β = 1): 2.9 filler words, quality 1.71. The toy uses the exact optimum of "reward − β·KL" instead of running PPO.
8. DPO: one loss on the preference pairs, no reward model, no RL loop. Loss 0.693 → 0.431; probability of the "correct + steps" answer 12.5% → 97%.
9. Quiz checks (answers in the pinned comment).
10. The Hugging Face TRL equivalents (`SFTTrainer` with `assistant_only_loss=True`, `DPOTrainer`), commented out and not tested here: they need GPUs and model downloads.

The model here is a toy on purpose. Real LLMs do the same steps with transformers, trillions of tokens and thousands of GPUs; the behaviour (base model completes documents, masking, reward hacking, DPO) is the same idea.
