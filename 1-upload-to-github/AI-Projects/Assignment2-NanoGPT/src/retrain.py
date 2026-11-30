"""Retrain the baseline and final GPT and score them fairly. Needs a GPU for the full run.

The held-out text is bytes 40-45 MB of the TinyStories training file. The submitted notebook only
downloaded the first 40 MB for training, and chose settings on the validation file, so this slice
was not used for either.

    python src/retrain.py                 # full run: 2 settings x 3 seeds
    python src/retrain.py --quick         # a tiny run to check that everything works

Model, schedule and optimiser come from the submitted notebook's own cells. Finished runs are saved,
so running the command again continues where it stopped.
"""
import argparse
import base64
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from extract import CELLS
from model import load

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
EOT = "<|endoftext|>"
VOCAB = ["\n"] + [chr(i) for i in range(32, 127)]
STOI = {c: i for i, c in enumerate(VOCAB)}
REPLACE = {"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "…": "..."}
TRAIN_BYTES, HELD_BYTES = 40_000_000, 5_000_000
# name: (context length, batch size, steps in the 2e14 FLOPs budget), as in the submitted notebook
SETTINGS = {"baseline": (128, 32, 8495), "final": (256, 8, 14715)}
SEEDS = (1337, 1, 2)
REPLAY_STEPS = (0, 100, 250, 500, 1000, 2000, 4000, 8000)
PROMPT = "Once upon a time"


def fetch(path, url, start, length):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request) as response:
        if response.status != 206:
            raise RuntimeError("The server ignored the byte range, so the held-out slice cannot be trusted.")
        data = response.read()
    path.write_bytes(data)


def clean(path):
    """Same cleaning as the notebook; the first and last stories are cut off by the byte range, so drop them."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    for a, b in REPLACE.items():
        raw = raw.replace(a, b)
    raw = "".join(c for c in raw if c in STOI)
    return [s.strip() for s in raw.split(EOT) if s.strip()]


def tokens(stories):
    text = "".join(s + "\n" + EOT + "\n" for s in stories)
    return torch.tensor([STOI[c] for c in text], dtype=torch.long)


def load_data(folder):
    url = BASE_URL + "TinyStoriesV2-GPT4-train.txt"
    train_path, held_path = folder / "train_first40MB.txt", folder / "train_40to45MB.txt"
    fetch(train_path, url, 0, TRAIN_BYTES)
    fetch(held_path, url, TRAIN_BYTES, HELD_BYTES)
    train = clean(train_path)[:-1]
    held = clean(held_path)[1:-1]
    seen = set(train)
    unseen = [s for s in held if s not in seen]   # drop any story repeated from the training text
    return tokens(train), tokens(unseen), {"held_stories": len(unseen), "dropped_as_repeats": len(held) - len(unseen)}


@torch.no_grad()
def score(model, data, window, device, n_chars=1_000_000, batch=32):
    """Mean loss (nats per character) over consecutive windows of the held-out text."""
    model.eval()
    n = min(n_chars, len(data) - 1) // window
    x, y = data[: n * window].view(n, window), data[1: n * window + 1].view(n, window)
    total = 0.0
    for i in range(0, n, batch):
        xb, yb = x[i:i + batch].to(device), y[i:i + batch].to(device)
        total += model(xb, yb)[1].item() * len(xb)
    model.train()
    return total / n


@torch.no_grad()
def sample(space, model, device, prompt=PROMPT, length=240, seed=0):
    torch.manual_seed(seed)
    idx = torch.tensor([[STOI[c] for c in prompt]], device=device)
    model.eval()
    for _ in range(length):
        logits = model(idx[:, -model.config.block_size:])[0][:, -1, :] / 0.8
        idx = torch.cat((idx, torch.multinomial(logits.softmax(-1), 1)), 1)
    model.train()
    return "".join(VOCAB[i] for i in idx[0].tolist())


def train_one(space, name, seed, data, device, out, steps, size):
    """One training run. Returns the model; saves weights, and samples along the way for the replay."""
    block, batch, _ = SETTINGS[name]
    config = space["GPTConfig"](block_size=block, **size)
    torch.manual_seed(seed)
    model = space["GPT"](config).to(device)
    weights = out / f"{name}_seed{seed}.pt"
    if weights.exists():
        model.load_state_dict(torch.load(weights, map_location=device))
        return model
    tc = space["TrainConfig"](batch_size=batch, max_steps=steps, warmup_steps=min(200, steps // 4))
    opt = space["configure_optimizer"](model, tc)
    keep_replay = name == "final" and seed == SEEDS[0]
    replay, started = [], time.time()
    for step in range(steps + 1):
        if keep_replay and (step in REPLAY_STEPS or step == steps):
            state = torch.get_rng_state()
            cuda = torch.cuda.get_rng_state() if device == "cuda" else None
            replay.append({"step": step, "text": sample(space, model, device)})
            torch.set_rng_state(state)
            if cuda is not None:
                torch.cuda.set_rng_state(cuda)
        if step == steps:
            break
        for group in opt.param_groups:
            group["lr"] = space["get_lr"](step, tc.learning_rate, tc.min_lr, tc.warmup_steps, tc.max_steps)
        ix = torch.randint(len(data) - block - 1, (batch,))
        x = torch.stack([data[i:i + block] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + block + 1] for i in ix]).to(device)
        loss = model(x, y)[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        if step % 500 == 0:
            print(f"{name} seed {seed} step {step}/{steps} loss {loss.item():.4f} {time.time() - started:.0f}s", flush=True)
    torch.save(model.state_dict(), weights)
    if keep_replay:
        (out / "replay.json").write_text(json.dumps({"prompt": PROMPT, "samples": replay}, indent=2))
    return model


def export(model, path, replay=None):
    """Write the playground page with this model's weights inside it."""
    tensors, blobs, offset = {}, [], 0
    for key, value in model.state_dict().items():
        if key == "lm_head.weight":   # tied to the token embedding
            continue
        array = value.detach().cpu().numpy().astype("<f4")
        tensors[key] = [offset, list(array.shape)]
        offset += array.size
        blobs.append(array.tobytes())
    c = model.config
    payload = {"config": {"block": c.block_size, "layers": c.n_layer, "heads": c.n_head, "width": c.n_embd},
               "vocab": VOCAB, "replay": replay, "tensors": tensors, "data": base64.b64encode(b"".join(blobs)).decode()}
    page = (ROOT / "src/playground_template.html").read_text(encoding="utf-8")
    path.write_text(page.replace("/*MODEL*/null", json.dumps(payload).replace("</", "<\\/")), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny model and few steps, to check the code")
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out or ROOT / ("results/retrain_quick" if args.quick else "results/retrain"))
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.quick:
        print("No GPU found. The full run is very slow on a CPU; in Colab choose Runtime > Change runtime type > GPU.")
    space = load()
    space["device"] = device
    exec("".join(CELLS[53]["source"]), space)          # TrainConfig and configure_optimizer
    train_data, held, info = load_data(Path(args.data))
    seeds = SEEDS[:1] if args.quick else SEEDS
    size = {"n_layer": 1, "n_head": 2, "n_embd": 32} if args.quick else {}

    runs = {}
    for seed in seeds:
        for name, (block, _, steps) in SETTINGS.items():
            model = train_one(space, name, seed, train_data, device, out, 20 if args.quick else steps, size)
            n_chars = 20_000 if args.quick else 1_000_000
            runs.setdefault(name, {})[str(seed)] = {
                "window_128": score(model, held, 128, device, n_chars),
                "own_window": score(model, held, block, device, n_chars)}
            print(name, seed, runs[name][str(seed)], flush=True)
            if name == "final" and seed == seeds[0]:
                replay = out / "replay.json"
                export(model, out / "playground.html", json.loads(replay.read_text()) if replay.exists() else None)

    summary = {}
    for metric in ("window_128", "own_window"):
        values = {n: np.array([r[metric] for r in runs[n].values()]) for n in SETTINGS}
        gap = values["final"] - values["baseline"]     # paired by seed; negative means the final model is better
        summary[metric] = {n: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
                           for n, v in values.items()}
        summary[metric]["final_minus_baseline_by_seed"] = [float(g) for g in gap]
    report = {"quick_check_only": args.quick, "held_out": info, "runs": runs, "summary": summary}
    (out / "scores.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    if args.quick:
        print("This was a code check on a tiny model. The numbers mean nothing.")
    print("Saved to", out)


if __name__ == "__main__":
    main()
