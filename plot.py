import sys, json, itertools, matplotlib.pyplot as plt
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"{d}/log.jsonl")]
    x = list(itertools.accumulate(r["episodes"] for r in rows))
    y = list(itertools.accumulate((sum(e["failed"] is None for e in r["results"]) / r["episodes"] for r in rows), max))
    plt.step(x, y, where="post", label=d)
plt.xlabel("simulator episodes"); plt.ylabel("best-so-far success"); plt.legend()
plt.savefig("curve.png", dpi=200)
