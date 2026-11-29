# The neuron, training vs inference: code + architecture (Gen AI Masterclass Ep 23, Hindi)

Companion files for the video "Why Couldn't the First AI Learn a Pattern a Child Gets? (Neuron, Activation & Training vs Inference with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `neuron_training_inference.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `neuron_training_inference.ipynb` | The same code as a Jupyter notebook, one section per scene |
| `neuron-training-inference-architecture.png` / `.svg` | Architecture diagram: one request through serve.py (JSON in, tensor shapes, JSON out), one neuron zoomed in, the training loop, and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key)
```bash
conda create -n neuron python=3.11 -y
conda activate neuron
pip install torch numpy jupyter
python neuron_training_inference.py      # or: jupyter notebook neuron_training_inference.ipynb
```
The data is synthetic (random 384-number "question embeddings"), so every step runs in a few seconds.

## What is inside
1. One neuron: inputs × weights + bias, then ReLU (plain Python and NumPy).
2. A layer = one matrix multiply; counting the parameters of `nn.Linear`.
3. Problem: two linear layers collapse into one; a linear-only model can't learn XOR. Solution: `nn.ReLU()` between layers.
4. The 5-line training loop; problem: a missing `zero_grad()` doubles the gradient.
5. Problem: a freshly built model is in train mode, so dropout gives a different subject every run. Solution: `model.eval()`.
6. Problem: outputs still carry the autograd graph. Solution: `torch.inference_mode()` / `torch.no_grad()`.
7. Frozen weights: `requires_grad = False`, train only a new last layer (903 of 50,183 parameters).
8. Hidden details: same-value initialisation makes all neurons identical; call `model.train()` again after validation.
