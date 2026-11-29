"""
Gen AI Masterclass Ep 23 (Hindi) - @DecodeWithVipin1306
"Why Can't One Neuron Learn XOR? (Neuron, Layers, Activation & Training vs Inference with Code)"

Every snippet from the video, in video order. PROBLEM first, then SOLUTION.
Runs on CPU in a few seconds:
    pip install torch numpy
    python neuron_training_inference.py

Story: Rohan's doubt-solving app gets a small "subject router": the question's
embedding (384 numbers) goes into a tiny neural network that says
Maths / Science / English / Hindi / History / Geography.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)


def section(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)


# ---------------------------------------------------------------------------
section("S6 · One neuron = inputs x weights + bias, then an activation")
# ---------------------------------------------------------------------------
# Plain Python: one neuron with 3 inputs
x = [0.9, 0.2, 0.5]          # inputs  (e.g. three features of a question)
w = [0.8, -0.4, 0.3]         # weights (how much each input matters)
b = -0.2                     # bias    (the neuron's own starting push)

z = sum(xi * wi for xi, wi in zip(x, w)) + b
print("z    =", round(z, 2))                     # 0.59
print("relu =", round(max(0.0, z), 2))           # 0.59  (a negative z would become 0)

# Same neuron with NumPy: one dot product
x, w = np.array(x), np.array(w)
print("np   =", round(float(w @ x + b), 2))      # 0.59


# ---------------------------------------------------------------------------
section("S7 · A layer = many neurons = one matrix multiply")
# ---------------------------------------------------------------------------
layer = nn.Linear(384, 128)        # 128 neurons, each sees all 384 numbers
print("W shape:", tuple(layer.weight.shape), " b shape:", tuple(layer.bias.shape))
print("params :", sum(p.numel() for p in layer.parameters()))   # 384*128 + 128 = 49,280

q = torch.randn(1, 384)            # one question embedding
h = layer(q)                       # same as q @ W.T + b
print("output :", tuple(h.shape))  # (1, 128)
print("same as q @ W.T + b ?", torch.allclose(h, q @ layer.weight.T + layer.bias))


# ---------------------------------------------------------------------------
section("S8 · PROBLEM: layers without activation collapse into ONE layer")
# ---------------------------------------------------------------------------
W1, b1 = np.random.randn(4, 2), np.random.randn(4)
W2, b2 = np.random.randn(1, 4), np.random.randn(1)
pts = np.random.randn(5, 2)

two_layers = (pts @ W1.T + b1) @ W2.T + b2
W, b_ = W2 @ W1, W2 @ b1 + b2          # one single layer
one_layer = pts @ W.T + b_
print("2 linear layers == 1 linear layer ?", np.allclose(two_layers, one_layer))   # True

# XOR: output 1 only when exactly one input is 1
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
Y = torch.tensor([[0.], [1.], [1.], [0.]])


def train_xor(model, steps=2000):
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (torch.sigmoid(model(X)) > 0.5).int().flatten().tolist()


torch.manual_seed(0)
linear_only = nn.Sequential(nn.Linear(2, 4), nn.Linear(4, 1))            # PROBLEM
print("XOR target          :", [0, 1, 1, 0])
print("linear only predicts:", train_xor(linear_only))                     # never [0,1,1,0]

torch.manual_seed(0)
with_relu = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1))  # SOLUTION
print("with ReLU predicts  :", train_xor(with_relu))                       # [0, 1, 1, 0]


# ---------------------------------------------------------------------------
section("Rohan's subject router (used in the rest of the file)")
# ---------------------------------------------------------------------------
SUBJECTS = ["Maths", "Science", "English", "Hindi", "History", "Geography"]


class SubjectRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.2),          # randomly switches off 20% of neurons while TRAINING
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.net(x)            # logits; no softmax here (cross_entropy adds it)


router = SubjectRouter()
print("router params:", sum(p.numel() for p in router.parameters()))  # 49,280 + 774 = 50,054

# toy training data: 600 "question embeddings" whose subject depends on the numbers
N = 600
emb = torch.randn(N, 384)
labels = (emb[:, :6] * emb[:, 6:12]).argmax(dim=1)   # a non-linear rule (products)


# ---------------------------------------------------------------------------
section("S9 · Training loop. PROBLEM: forgetting zero_grad() adds up gradients")
# ---------------------------------------------------------------------------
probe = nn.Linear(3, 1)
xb, yb = torch.randn(4, 3), torch.randn(4, 1)
for step in range(2):
    loss = F.mse_loss(probe(xb), yb)
    loss.backward()                                   # no zero_grad -> += every step
    print(f"step {step}: grad[0,0] = {probe.weight.grad[0, 0].item():+.4f}")
# step 1 shows exactly 2x step 0: the old gradient was never cleared

# SOLUTION: the standard 5-line loop
opt = torch.optim.Adam(router.parameters(), lr=1e-3)
router.train()                                         # training mode: dropout ON
for epoch in range(30):
    for i in range(0, N, 32):
        logits = router(emb[i:i + 32])                 # 1 forward
        loss = F.cross_entropy(logits, labels[i:i + 32])   # 2 loss
        opt.zero_grad()                                # 3 clear old gradients
        loss.backward()                                # 4 backprop: gradient of every weight
        opt.step()                                     # 5 update weights
print("final train loss:", round(loss.item(), 3))


# ---------------------------------------------------------------------------
section("S10 · PROBLEM: same question, different answers -> model still in train mode")
# ---------------------------------------------------------------------------
fresh = SubjectRouter()                     # a new nn.Module starts in TRAIN mode
fresh.load_state_dict(router.state_dict())  # load the trained weights
print("fresh.training =", fresh.training)   # True  <- the bug
torch.manual_seed(5)
question = torch.randn(200, 384)[5:6]       # a NEW question the router never saw


def route(model, q):
    with torch.no_grad():
        probs = F.softmax(model(q), dim=1)[0]
    return SUBJECTS[probs.argmax().item()], round(probs.max().item(), 2)


torch.manual_seed(0)
for _ in range(4):
    print("train mode ->", route(fresh, question))   # subject and confidence keep changing
# e.g. ('English', 0.5) ('Geography', 0.7) ('Maths', 0.4) ('English', 0.7)

# What dropout does in train mode
d = nn.Dropout(0.2)
d.train()
print("dropout train:", d(torch.ones(10)).tolist())   # ~2 zeros, survivors = 1/0.8 = 1.25
d.eval()
print("dropout eval :", d(torch.ones(10)).tolist())   # all 1.0, dropout does nothing

# SOLUTION
fresh.eval()                                 # inference mode for layers: dropout OFF
for _ in range(4):
    print("eval mode  ->", route(fresh, question))   # identical every time


# ---------------------------------------------------------------------------
section("S11 · PROBLEM: inference without no_grad keeps the autograd graph")
# ---------------------------------------------------------------------------
logs = []
out = fresh(question)                        # eval() is ON, but gradients are still tracked
print("requires_grad:", out.requires_grad, "| grad_fn:", type(out.grad_fn).__name__)
logs.append(out)                             # keeping it keeps the whole graph in memory

# SOLUTION: eval() changes LAYERS, inference_mode() stops GRADIENT tracking. Use both.
with torch.inference_mode():
    out = fresh(question)
print("requires_grad:", out.requires_grad, "| grad_fn:", out.grad_fn)   # False | None


# ---------------------------------------------------------------------------
section("S12 · Frozen weights: train only the last layer for a new subject")
# ---------------------------------------------------------------------------
router7 = SubjectRouter()
router7.load_state_dict(router.state_dict())
router7.net[3] = nn.Linear(128, 7)           # new head: 7 subjects (Computer Science added)

for p in router7.net[0].parameters():        # freeze the first layer
    p.requires_grad = False

trainable = sum(p.numel() for p in router7.parameters() if p.requires_grad)
total = sum(p.numel() for p in router7.parameters())
print(f"trainable {trainable:,} of {total:,}")   # 903 of 50,183
opt7 = torch.optim.Adam([p for p in router7.parameters() if p.requires_grad], lr=1e-3)

before = router7.net[0].weight.clone()
router7.train()
loss = F.cross_entropy(router7(emb[:32]), torch.randint(0, 7, (32,)))
opt7.zero_grad()
loss.backward()
opt7.step()
print("frozen layer changed?", not torch.equal(before, router7.net[0].weight))   # False


# ---------------------------------------------------------------------------
section("S13 · Hidden detail 1: all-zero weights -> every neuron learns the same thing")
# ---------------------------------------------------------------------------
def hidden_rows_after_training(init_zero):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
    if init_zero:
        for p in m.parameters():
            nn.init.constant_(p, 0.5)        # PROBLEM: same value everywhere (all zeros: same story)
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    for _ in range(200):
        loss = F.binary_cross_entropy_with_logits(m(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m[0].weight.detach().numpy().round(2)


print("same start  ->\n", hidden_rows_after_training(True))    # 4 identical rows = 1 neuron
print("random start->\n", hidden_rows_after_training(False))   # 4 different rows


# ---------------------------------------------------------------------------
section("S13 · Hidden detail 2: after validation, switch back to train()")
# ---------------------------------------------------------------------------
def validate(model):
    model.eval()
    with torch.inference_mode():
        acc = (model(emb).argmax(1) == labels).float().mean().item()
    return acc


for epoch in range(2):
    router.train()                           # SOLUTION: set the mode at the start of every epoch
    # ... training steps ...
    print(f"epoch {epoch} start: training={router.training}")     # True
    acc = validate(router)                   # this leaves the model in eval mode
    print(f"epoch {epoch} after validate: training={router.training}, val acc {acc:.2f}")
# Without the router.train() line, epoch 1 would train with dropout OFF.

# Hugging Face already solves this with this solution:
#   AutoModel.from_pretrained(...) returns the model in eval() mode,
#   and model.generate(...) runs under torch.no_grad().
print("\nDone.")
