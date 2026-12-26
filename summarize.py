"""python summarize.py [runs_dir]  -> one line per run: start / best score, successes, held-out, tokens, episodes"""
import json, sys, glob, os
root = sys.argv[1] if len(sys.argv) > 1 else "runs"
print(f"{'run':38s} {'start':>6s} {'best':>6s} {'ok/10 start->best':>18s} {'accepted':>8s} {'heldout':>8s} {'tokens':>8s} {'episodes':>8s}")
for d in sorted(glob.glob(os.path.join(root, "*"))):
    log = os.path.join(d, "log.jsonl")
    if not os.path.exists(log):
        continue
    rows = [json.loads(l) for l in open(log)]
    acc = [r for r in rows if r.get("accepted", True)]
    best = max(acc, key=lambda r: r["score"])
    succ = lambda r: sum(x["failed"] is None for x in r["results"])
    held = "-"
    hp = os.path.join(d, "heldout.json")
    if os.path.exists(hp):
        h = json.load(open(hp)); held = f"{sum(x['failed'] is None for x in h) / len(h):.2f}"
    tok = sum(r.get("tokens") or 0 for r in rows)
    eps = sum(r.get("episodes", 0) for r in rows)
    print(f"{os.path.basename(d):38s} {rows[0]['score']:6.2f} {best['score']:6.2f} {succ(rows[0]):>8d}->{succ(best):<8d} {len(acc):>8d} {held:>8s} {tok:>8d} {eps:>8d}")
