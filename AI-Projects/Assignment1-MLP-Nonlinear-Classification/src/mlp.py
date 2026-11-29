"""Model, data loading and training used by the extension (same steps as the submitted notebook)."""
import copy
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


def data_dir():
    """Folder holding train.csv and test.csv (course material, not stored in this repository)."""
    return Path(os.environ.get("A1_DATA", ROOT / "data"))


def load():
    tr, te = pd.read_csv(data_dir() / "train.csv"), pd.read_csv(data_dir() / "test.csv")
    return (tr[["x1", "x2"]].to_numpy(np.float32), tr["label"].to_numpy(np.int64),
            te[["x1", "x2"]].to_numpy(np.float32))


class MLP(nn.Module):
    """Network with one logit output. hidden=() is a linear classifier."""

    def __init__(self, hidden=(64, 64), activation=nn.ReLU, inputs=2):
        super().__init__()
        layers, width = [], inputs
        for h in hidden:
            layers.append(nn.Linear(width, h))
            if activation is not None:
                layers.append(activation())
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def standardise(fit_on, *arrays):
    mu, sd = fit_on.mean(0), fit_on.std(0) + 1e-8
    return [(a - mu) / sd for a in arrays]


def train(model, xtr, ytr, xva, yva, epochs=100, lr=1e-2, batch=64, loader=None):
    """Adam, ReduceLROnPlateau and best-validation checkpoint. Returns history."""
    xtr, xva = torch.as_tensor(np.asarray(xtr, np.float32)), torch.as_tensor(np.asarray(xva, np.float32))
    ytr, yva = torch.as_tensor(np.asarray(ytr, np.float32)), torch.as_tensor(np.asarray(yva, np.float32))
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=8)
    hist = {"train_loss": [], "val_acc": []}
    best, state, best_epoch = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        if loader is None:
            batches = [(xtr[i], ytr[i]) for i in torch.randperm(len(xtr)).split(batch)]
        else:
            batches = loader
        losses = []
        for xb, yb in batches:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            acc = ((torch.sigmoid(model(xva)) > 0.5).float() == yva).float().mean().item()
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_acc"].append(acc)
        sched.step(acc)
        if acc > best:
            best, best_epoch, state = acc, epoch, copy.deepcopy(model.state_dict())
    hist.update(best=best, best_epoch=best_epoch, final=hist["val_acc"][-1])
    model.load_state_dict(state)
    return hist


def proba(model, x):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(np.asarray(x, np.float32)))).numpy()


def reproduce():
    """Run the data, model and training cells of the submitted notebook, unchanged."""
    import contextlib
    import io
    import json
    import random

    nb = json.loads((ROOT / "submission/assignment1_manidipdeb_notebook.ipynb").read_text())
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    g = {"torch": torch, "np": np, "pd": pd, "device": torch.device("cpu"),
         "train_df": pd.read_csv(data_dir() / "train.csv"), "test_df": pd.read_csv(data_dir() / "test.csv")}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in (9, 11, 13):
            exec("".join(nb["cells"][i]["source"]), g)
    return dict(model=g["model"], history=g["history"], best_epoch=g["best_epoch"], mu=g["mu"], sd=g["sigma"],
                x=g["X_all"], y=g["y_all"], xte=g["X_test_raw"],
                val_idx=np.array(g["val_ds"].indices), train_idx=np.array(g["train_ds"].indices))
