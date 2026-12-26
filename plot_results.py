"""python plot_results.py runs [TaskName=baseline_heldout ...]
Makes results_search.png (best-so-far success on search scenes vs simulator episodes)
and results_heldout.png (held-out success per mode, dots = repeats, dashed = start program)."""
import json, sys, glob, os, re, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
base = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[2:] if "=" in a}
runs = collections.defaultdict(lambda: collections.defaultdict(list))      # task -> mode -> [rows per seed]
for d in sorted(glob.glob(os.path.join(root, "*"))):
    m = re.match(r"(.+)_([a-z\-]+)_s(\d+)$", os.path.basename(d))
    if not m or not os.path.exists(os.path.join(d, "log.jsonl")):
        continue
    task, mode, seed = m.group(1), m.group(2), int(m.group(3))
    rows = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    held = None
    hp = os.path.join(d, "heldout.json")
    if os.path.exists(hp):
        h = json.load(open(hp)); held = sum(x["failed"] is None for x in h) / len(h)
    runs[task][mode].append({"rows": rows, "held": held})

def curve(rows):
    x, y, best, cum = [], [], 0.0, 0
    for r in rows:
        cum += r.get("episodes", 0)
        if r.get("accepted", True):
            best = max(best, sum(e["failed"] is None for e in r["results"]) / max(len(r["results"]), 1))
        x.append(cum); y.append(best)
    return np.array(x), np.array(y)

tasks = sorted(runs)
fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.6), squeeze=False)
for ax, task in zip(axes[0], tasks):
    for mode, items in sorted(runs[task].items()):
        grid = np.arange(0, max(curve(i["rows"])[0].max() for i in items) + 1, 10)
        ys = []
        for it in items:
            x, y = curve(it["rows"])
            ys.append(np.array([y[x <= g].max() if np.any(x <= g) else 0 for g in grid]))
        ys = np.array(ys)
        ax.plot(grid, ys.mean(0), label=f"{mode} (n={len(items)})")
        ax.fill_between(grid, ys.min(0), ys.max(0), alpha=0.15)
    ax.set_title(task); ax.set_xlabel("simulator episodes (search)"); ax.set_ylabel("best-so-far success, search scenes")
    ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("results_search.png", dpi=200)

fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.6), squeeze=False)
for ax, task in zip(axes[0], tasks):
    modes = sorted(runs[task])
    for k, mode in enumerate(modes):
        vals = [i["held"] for i in runs[task][mode] if i["held"] is not None]
        if vals:
            ax.bar(k, np.mean(vals), alpha=0.5)
            ax.scatter([k] * len(vals), vals, color="k", s=14, zorder=3)
    if task in base:
        ax.axhline(base[task], ls="--", color="gray", label="start program")
        ax.legend(fontsize=7)
    ax.set_xticks(range(len(modes))); ax.set_xticklabels(modes, rotation=20)
    ax.set_ylim(0, 1); ax.set_title(task); ax.set_ylabel("held-out success (50 scenes)")
fig.tight_layout(); fig.savefig("results_heldout.png", dpi=200)
print("saved results_search.png, results_heldout.png")
