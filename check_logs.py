"""python check_logs.py [runs_dir]  -> data-quality report for every run.
For each run: number of log records, duplicate ids, whether duplicates have identical code,
whether the best accepted record's code equals the prog_NNN.py file (the file the held-out
evaluation used), the LLM model names found in the log, and an upper bound of wall-clock time."""
import json, sys, glob, os, re
root = sys.argv[1] if len(sys.argv) > 1 else "runs"
models, bad = set(), []
print(f"{'run':36s} {'records':>7s} {'episodes':>8s} {'dup ids':>8s} {'dup same code':>13s} {'best==file':>10s} {'minutes<=':>9s}")
for d in sorted(glob.glob(os.path.join(root, "*"))):
    log = os.path.join(d, "log.jsonl")
    if not os.path.exists(log): continue
    rows = [json.loads(l) for l in open(log)]
    ids = [r["id"] for r in rows]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    same = "-" if not dups else str(all(len({r["code"] for r in rows if r["id"] == i}) == 1 for i in dups))
    for r in rows:
        if r.get("llm_model"): models.add(r["llm_model"])
    acc = [r for r in rows if r.get("accepted", True)]
    best = max(acc, key=lambda r: r["score"])        # same rule as summarize.py (first maximum)
    f = os.path.join(d, f"prog_{best['id']:03d}.py")
    ok = "no file" if not os.path.exists(f) else str(open(f).read().strip() == best["code"].strip())
    if ok not in ("True",) or dups: bad.append((os.path.basename(d), ok, dups))
    mt = "-"
    p0, hj = os.path.join(d, "prog_000.py"), os.path.join(d, "heldout.json")
    if os.path.exists(p0) and os.path.exists(hj):
        mt = f"{(os.path.getmtime(hj) - os.path.getmtime(p0)) / 60:.0f}"
    print(f"{os.path.basename(d):36s} {len(rows):7d} {sum(r.get('episodes', 0) for r in rows):8d} {str(dups):>8s} {same:>13s} {ok:>10s} {mt:>9s}")
print("\nLLM models in logs:", sorted(models))
if bad:
    print("\nRuns to inspect (duplicate ids or best record != prog file):")
    for n, ok, dups in bad:
        print(f"  {n}: best==file {ok}, duplicate ids {dups}")
    print("If best==file is False: write the code of the best record to a file and re-run the held-out evaluation:\n"
          "  python -c \"import json;rs=[json.loads(l) for l in open('runs/NAME/log.jsonl')];"
          "b=max([r for r in rs if r.get('accepted',True)],key=lambda r:r['score']);open('best_from_log.py','w').write(b['code'])\"\n"
          "  TASK=... RES=256 python evaluate.py best_from_log.py 1000 50")
