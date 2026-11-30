"""Check the submission's statements against its own logs and against its code on a CPU. Writes results/checks.json."""
import json
import math
import statistics as st
import sys
import types

import torch
from scipy import stats

import extract
import model

ROOT = extract.ROOT
SETTINGS = {  # name -> (config changes, batch size, steps)
    "default": ({}, 32, 3000), "T128 bs32": ({}, 32, 8495), "T256 bs8": ({"block_size": 256}, 8, 14715),
    "T256 bs8 d96": ({"block_size": 256, "n_embd": 96}, 8, 23887), "T256 bs8 L6": ({"block_size": 256, "n_layer": 6}, 8, 9946),
    "T256 bs8 d192": ({"block_size": 256, "n_embd": 192}, 8, 7227)}


def build():
    ns = model.load()
    # dataclass() looks the module up by name
    sys.modules.setdefault("submitted_notebook", types.ModuleType("submitted_notebook"))
    return ns


def welch(a, b):
    r = stats.ttest_ind(a, b, equal_var=False)
    return {"mean_a": st.mean(a), "sd_a": st.stdev(a), "mean_b": st.mean(b), "sd_b": st.stdev(b), "p": float(r.pvalue)}


def main():
    sys.modules.setdefault("submitted_notebook", types.ModuleType("submitted_notebook"))
    runs = extract.main()
    ns = build()
    torch.manual_seed(0)
    compute = {}
    for name, (changes, batch, steps) in SETTINGS.items():
        cfg = ns["GPTConfig"](**changes)
        n = ns["GPT"](cfg).num_params()
        compute[name] = {"params": n, "params_logged": runs["curves"][name]["params"],
                         "flops": float(ns["training_flops"](cfg, n, steps, batch)),
                         "flops_logged": runs["curves"][name]["flops"], "steps": steps}
    rope_params = ns["RoPEGPT"](ns["GPTConfig"]()).num_params()

    net = ns["GPT"](ns["GPTConfig"]()).eval()
    x = torch.randint(96, (1, 64))
    y = x.clone()
    y[0, 40:] = torch.randint(96, (24,))
    with torch.no_grad():
        a, b = net(x)[0], net(y)[0]
        first = float(torch.nn.functional.cross_entropy(net(x)[0][0, :-1], x[0, 1:]))
    causal = {"earlier_positions_max_change": float((a[:, :40] - b[:, :40]).abs().max()),
              "later_positions_changed": bool((a[:, 40:] - b[:, 40:]).abs().max() > 1e-3)}

    w = runs["window"]
    base = next(v for k, v in w.items() if "baseline" in k)
    win = next(v for k, v in w.items() if "winner" in k)
    window = {"reported_gain": win[3] - base[2], "from_scoring": win[3] - win[2], "from_model": win[2] - base[2]}
    out = {"compute": compute, "rope_params": rope_params, "causality": causal, "initial_loss": first,
           "uniform_loss": math.log(96), "window": window,
           "seeds": welch(runs["seeds"]["T128 bs32 (baseline)"], runs["seeds"]["T256 bs8"]),
           "rope35": welch(runs["rope35"]["learned"], runs["rope35"]["rope"]),
           "ropefull": welch(runs["ropefull"]["learned"], runs["ropefull"]["rope"]),
           "bits_per_char": runs["final"]["T256 bs8"] / math.log(2), "perplexity": math.exp(runs["final"]["T256 bs8"])}
    (ROOT / "results/checks.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
