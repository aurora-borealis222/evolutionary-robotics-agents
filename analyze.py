"""python analyze.py runs PullCubeTool=0.76 PullCubeToolRot=0.68 [--csv results/]
Per task x mode: held-out success of every repeat, mean/sd, gain over the start program, tokens,
acceptance rate, failing stages on held-out scenes; exact two-sided permutation tests (difference of
means) per task and pooled over tasks (gain over start); Holm correction over the 3 primary pooled tests."""
import json, sys, glob, os, itertools, collections, csv
import numpy as np
argv = sys.argv[1:]
if "--csv" in argv:
    i = argv.index("--csv"); del argv[i:i + 2]
args = argv
root = args[0]
start = {a.split("=")[0]: float(a.split("=")[1]) for a in args[1:]}
csv_dir = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
MODES = ["whole", "hint", "stage", "resample", "hint-shuffled"]

R = collections.defaultdict(list)          # (task, mode) -> list of dicts
for d in sorted(glob.glob(os.path.join(root, "*"))):
    name = os.path.basename(d)
    if not (os.path.exists(os.path.join(d, "log.jsonl")) and os.path.exists(os.path.join(d, "heldout.json"))):
        continue
    base, seed = name.rsplit("_s", 1)
    task, mode = base.split("_", 1)
    if mode not in MODES or task not in start: continue
    rows = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    held = json.load(open(os.path.join(d, "heldout.json")))
    children = rows[1:]
    R[(task, mode)].append(dict(
        run=name, ok=sum(h["failed"] is None for h in held) / len(held),
        fails=collections.Counter(h["failed"] for h in held if h["failed"]),
        tokens=sum(r.get("tokens") or 0 for r in rows),
        acc=sum(1 for r in children if r.get("accepted")), kids=len(children),
        zero=sum(1 for r in children if r["score"] == 0)))

def perm(a, b):
    x = np.array(list(a) + list(b), float); n = len(a); obs = abs(np.mean(a) - np.mean(b)); c = t = 0
    for idx in itertools.combinations(range(len(x)), n):
        g = np.zeros(len(x), bool); g[list(idx)] = True; t += 1
        c += abs(x[g].mean() - x[~g].mean()) >= obs - 1e-12
    return c / t

rows_csv = []
print("== held-out success per task and mode ==")
for task in start:
    print(f"\n{task} (start {start[task]:.2f})")
    for m in MODES:
        v = R.get((task, m), [])
        if not v: continue
        ok = [r["ok"] for r in v]
        fails = sum((r["fails"] for r in v), collections.Counter())
        print(f"  {m:14s} n={len(v)} values={' '.join(f'{x:.2f}' for x in ok)} mean={np.mean(ok):.3f} sd={np.std(ok, ddof=1) if len(ok) > 1 else 0:.3f} "
              f"gain={np.mean(ok) - start[task]:+.3f} improved={sum(x > start[task] + 1e-9 for x in ok)}/{len(ok)} "
              f"tokens={np.mean([r['tokens'] for r in v]):,.0f} accepted={sum(r['acc'] for r in v)}/{sum(r['kids'] for r in v)} "
              f"zero-score children={sum(r['zero'] for r in v)} failing stages(all repeats)={dict(fails)}")
        rows_csv.append([task, m, len(v), *[f"{x:.2f}" for x in ok]])
    print("  permutation p (two-sided):")
    for a, b in itertools.combinations(MODES, 2):
        if R.get((task, a)) and R.get((task, b)):
            print(f"    {a} vs {b}: {perm([r['ok'] for r in R[(task, a)]], [r['ok'] for r in R[(task, b)]]):.3f}")

print("\n== pooled over tasks: gain over the task's start program (exploratory, not pre-planned) ==")
gain = {m: [r["ok"] - start[t] for t in start for r in R.get((t, m), [])] for m in MODES}
for m in MODES:
    if gain[m]: print(f"  {m:14s} n={len(gain[m])} mean gain={np.mean(gain[m]):+.3f}")
prim = [("whole", "hint"), ("hint", "stage"), ("hint", "hint-shuffled")]
ps = [perm(gain[a], gain[b]) for a, b in prim if gain[a] and gain[b]]
order = np.argsort(ps); holm = [0] * len(ps); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1, (len(ps) - rank) * ps[i])); holm[i] = run
for (a, b), p, h in zip(prim, ps, holm):
    print(f"  {a} vs {b}: p={p:.4f}  Holm-adjusted={h:.4f}")
for a, b in [("whole", "stage"), ("whole", "resample"), ("whole", "hint-shuffled")]:
    if gain[a] and gain[b]: print(f"  (secondary) {a} vs {b}: p={perm(gain[a], gain[b]):.4f}")

if csv_dir:
    os.makedirs(csv_dir, exist_ok=True)
    with open(os.path.join(csv_dir, "heldout_by_run.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["task", "mode", "n", "values..."]); w.writerows(rows_csv)
    with open(os.path.join(csv_dir, "failures_table.tex"), "w") as f:
        f.write("\\begin{tabular}{llrrrr}\\toprule Task & Mode & perceive & grasp\\_tool & hook & pull\\\\\\midrule\n")
        for t in start:
            for m in MODES:
                v = R.get((t, m), [])
                if v:
                    c = sum((r["fails"] for r in v), collections.Counter()); n = len(v)
                    f.write(f"{t} & \\texttt{{{m}}} & " + " & ".join(f"{c.get(s, 0) / n:.1f}" for s in ["perceive", "grasp_tool", "hook", "pull"]) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    print(f"\nwritten: {csv_dir}/heldout_by_run.csv, failures_table.tex")
