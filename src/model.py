"""A controlled MLP experiment with only the final hidden activation varied."""
import copy
import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, act, n=16):
        super().__init__()
        self.first = nn.Linear(2048, 128)
        self.last = nn.Linear(128, n)
        self.activation = {"relu": nn.ReLU(), "swish": nn.SiLU(), "tanh": nn.Tanh()}[act]
        self.head = nn.Linear(n, 50)

    def hidden(self, x):
        return self.activation(self.last(self.first(x).relu()))

    def forward(self, x):
        return self.head(self.hidden(x))


def train(x, y, tr, va, act, seed, epochs=50):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    m = MLP(act)
    optim = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001)
    criterion = nn.CrossEntropyLoss()
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    best, budget, state, hist = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        m.train()
        order = tr[torch.randperm(len(tr)).numpy()]
        for ix in np.array_split(order, int(np.ceil(len(order) / 512))):
            optim.zero_grad(set_to_none=True)
            loss = criterion(m(x[ix]), y[ix])
            loss.backward()
            optim.step()
        m.eval()
        with torch.no_grad():
            vs = m(x[va])
            vl = criterion(vs, y[va]).item()
            acc = (vs.argmax(1) == y[va]).float().mean().item()
        hist.append({"epoch": epoch, "val_loss": vl, "val_accuracy": acc})
        if vl < best - 1e-5:
            best, budget, state, best_epoch = vl, 0, copy.deepcopy(m.state_dict()), epoch
        else:
            budget += 1
            if budget == 8:
                break
    m.load_state_dict(state)
    return m, best_epoch, hist


@torch.no_grad()
def infer(m, x):
    o = torch.cat([m.hidden(torch.from_numpy(chunk)) for chunk in np.array_split(x, max(1, len(x)//1024))]).numpy()
    w = m.head.weight.detach().numpy()
    b = m.head.bias.detach().numpy()
    return o, w, b, (o @ w.T + b).argmax(1)
