"""Read every logged number from the saved outputs of the submitted notebook into results/runs.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = next((ROOT / "submission/notebook").glob("*.ipynb"))
CELLS = json.loads(NOTEBOOK.read_text())["cells"]

# cell index -> (key, label)
RUNS = {57: "default", 74: "screen base", 75: "screen lr2e-3", 76: "screen context256", 77: "screen wd0.01",
        82: "T128 bs32", 83: "T256 bs16", 84: "T256 bs8", 85: "T256 bs16 lr4e-3", 86: "T384 bs8", 87: "T512 bs8",
        92: "T128 bs32 seed1", 93: "T256 bs8 seed1", 94: "T128 bs32 seed2", 95: "T256 bs8 seed2",
        123: "RoPE 35% seed1337", 131: "learned 35% seed1", 132: "RoPE 35% seed1", 133: "learned 35% seed2",
        134: "RoPE 35% seed2", 140: "T128 bs8", 141: "T256 bs8 d96", 142: "T256 bs8 L6", 143: "T256 bs8 d192",
        145: "T256 bs8 drop0.1", 148: "RoPE full seed1337", 149: "RoPE full seed1", 150: "RoPE full seed2"}


def text(i):
    return "".join("".join(o.get("text", [])) for o in CELLS[i].get("outputs", []))


def curve(i):
    rows = re.findall(r"step\s+(\d+) \| train loss ([\d.]+) \| val loss ([\d.]+)", text(i))
    head = re.search(r"([\d,]+) parameters \| compute: ([\d.e+]+) FLOPs", text(i))
    return {"step": [int(r[0]) for r in rows], "train": [float(r[1]) for r in rows], "val": [float(r[2]) for r in rows],
            "params": int(head[1].replace(",", "")), "flops": float(head[2])}


def table(i, pattern):
    return re.findall(pattern, text(i), flags=re.M)


def main():
    full = {n.strip(): float(v) for n, v in table(155, r"^(T\d+ \S+(?: \S+)?)\s+[\d,]+\s+[\d,]+\s+[\d.]+\s+[\d.]+\s+(0\.\d{4})")}
    window = {}
    for name, rest in table(153, r"^(T.+?\(\d+\))\s+((?:(?:0\.\d{4}|-)\s*){4})"):
        window[name] = [None if v == "-" else float(v) for v in rest.split()]
    seeds = {n.strip(): [float(a), float(b), float(c)] for n, a, b, c in
             table(96, r"^(T\d+ bs\d+(?: \(baseline\))?)\s+(0\.\d{4})\s+(0\.\d{4})\s+(0\.\d{4})")}
    rope35 = {}
    for name, *vals in table(135, r"^(learned|rope)\s+3\s+[\d.]+\s+[\d.]+\s+1: ([\d.]+), 2: ([\d.]+), 1337: ([\d.]+)"):
        rope35[name] = [float(vals[2]), float(vals[0]), float(vals[1])]            # seeds 1337, 1, 2
    ropefull = {n.lower(): [float(a), float(b), float(c)] for n, a, b, c in
                table(151, r"^(learned|RoPE)\s+(0\.\d{4})\s+(0\.\d{4})\s+(0\.\d{4})")}
    base = {n: float(v) for n, v in table(18, r"(uniform|unigram|bigram)\s+loss ([\d.]+)")}
    out = {"curves": {name: curve(i) for i, name in RUNS.items()}, "final": full, "window": window, "seeds": seeds,
           "rope35": rope35, "ropefull": ropefull, "baselines": base,
           "default_loss": float(re.search(r"fixed validation slice: ([\d.]+)", text(59))[1]),
           "sample": text(105).split("<|endoftext|>")[0].strip()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/runs.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    o = main()
    print(len(o["curves"]), "curves;", len(o["final"]), "full-budget results;", o["window"], o["seeds"], o["rope35"], o["ropefull"], o["baselines"])
