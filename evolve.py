"""python evolve.py --mode whole|hint|stage|resample|hint-shuffled --seed 0 --iters 20 --out runs/stage_s0"""
import argparse, ast, json, os, random, re, subprocess, sys, time, pathlib
from tasks import TASKS

TASK = os.getenv("TASK", "StackCube-v1")      # e.g. TASK=StackPyramid-v1 python evolve.py ...
STAGES = TASKS[TASK]["stages"]

API = '''You write robot control code. Available: robot.find_color('red'|'green'|'blue') -> (xyz, yaw) or None
from an RGB-D camera; robot.move(xyz, yaw) top-down TCP pose, returns False on failure;
robot.open(); robot.close(). np and math are preloaded. No imports, no names starting with _.
Task: {task}
Each stage is a function f(robot, ctx); ctx is a dict shared between stages.
Return only Python code, no markdown.'''

def strip_fences(text):
    """Removes ```python ... ``` around the code (models often add it)."""
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()

def llm(prompt):
    if not os.getenv("LLM_MODEL") or not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("LLM is not configured: set GEMINI_API_KEY and LLM_MODEL")
    from google import genai
    client = genai.Client()                      # reads the key from GEMINI_API_KEY
    system = (API.replace("{task}", TASKS[TASK]["text"])
              + f"\nStage functions must be named exactly: {STAGES}.\n" + TASKS[TASK]["contract"])
    busy = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "high demand", "service_unavailable")
    for attempt in range(6):
        try:
            r = client.interactions.create(model=os.environ["LLM_MODEL"],
                                           input=system + "\n\n" + prompt)
            text = r.output_text
            usage = getattr(r, "usage", None)
            tokens = getattr(usage, "total_tokens", None)           # input + output + thinking tokens; None if the API gives no count
            return strip_fences(text), tokens
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg or "per day" in msg.lower():
                raise RuntimeError("Daily LLM quota exhausted: " + msg[:300])
            if any(k in msg for k in busy):
                wait = 30 * (attempt + 1)
                print(f"LLM busy ({msg[:120]}...); waiting {wait}s, try {attempt + 1}/6", flush=True)
                time.sleep(wait)                 # rate limit or overload: wait and retry
                continue
            raise
    raise RuntimeError("LLM is busy: gave up after 6 tries; rerun the same command to resume")

def replace_function(src, text, name):
    """Takes ONLY function `name` from the LLM answer; everything else stays as in src.
    New helper functions added by the LLM are allowed. KeyError if `name` is missing."""
    old, new_tree = ast.parse(src), ast.parse(text)
    new_funcs = {n.name: n for n in new_tree.body if isinstance(n, ast.FunctionDef)}
    old_names = {n.name for n in old.body if isinstance(n, ast.FunctionDef)}
    body = [new_funcs[name] if isinstance(n, ast.FunctionDef) and n.name == name else n
            for n in old.body]
    helpers = [f for k, f in new_funcs.items() if k not in old_names and k != name]
    old.body = helpers + body
    return ast.unparse(old)

def evaluate(path, start, n):
    try:
        out = subprocess.run([sys.executable, "evaluate.py", str(path), str(start), str(n)],
                             capture_output=True, text=True, timeout=120 * n + 60).stdout
        line = [l for l in out.splitlines() if l.startswith("RESULT ")][-1]
        return json.loads(line[7:])
    except (subprocess.TimeoutExpired, IndexError):
        print(f"WARNING: evaluation of {path} timed out or printed no RESULT (counted as crash)", flush=True)
        return [{"seed": s, "failed": "crash"} for s in range(start, start + n)]

def score(res):                          # stages passed: smoother than 0/1 success
    return sum(len(STAGES) if r["failed"] is None else
               (STAGES.index(r["failed"]) if r["failed"] in STAGES else 0)
               for r in res) / (len(STAGES) * len(res))

def feedback(res, k=3):
    """Runtime messages (errors and printed text) from up to k failed scenes.
    Given to every mode equally; contains no stage names and no simulator ground truth."""
    lines = []
    for r in res:
        if r["failed"] and len(lines) < k:
            parts = []
            if r.get("error"):
                parts.append(f"{r['error']}: {r.get('message', '')}")
            if r.get("stdout", "").strip():
                parts.append("printed: " + r["stdout"].strip().replace("\n", " | ")[:200])
            if parts:
                lines.append(f"- scene {r['seed']}: " + "; ".join(parts))
    return ("Runtime messages from some failed scenes:\n" + "\n".join(lines) + "\n") if lines else ""

def mutate(parent, mode):
    src, res = parent["code"], parent["results"]
    fails = [r["failed"] for r in res if r["failed"]]
    fb = feedback(res)
    if mode == "resample":                                   # control: new program, no parent, no feedback
        return llm("Write a complete program for the task from scratch.")
    if mode == "stage" and fails and fails[0] in STAGES:
        stage = max(set(fails), key=fails.count)
        text, tok = llm(f"Program:\n{src}\n{fb}Stage '{stage}' fails most often. "
                        f"Rewrite ONLY the function {stage}.")
        return replace_function(src, text, stage), tok       # every other stage stays untouched
    hint = ""
    if fails and mode in ("hint", "hint-shuffled"):
        true_stage = max(set(fails), key=fails.count)
        shown = true_stage if mode == "hint" else random.choice([s for s in STAGES if s != true_stage])
        hint = f"Stage '{shown}' fails most often. "         # hint-shuffled: deliberately wrong stage
    return llm(f"Program:\n{src}\n{fb}{hint}Success rate: {sum(r['failed'] is None for r in res)}/{len(res)}. "
               "Return an improved full program.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["whole", "hint", "stage", "resample", "hint-shuffled"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--margin", type=float, default=0.1, help="a child must beat its parent's score by this much to be accepted")
    ap.add_argument("--heldout", type=int, default=50, help="number of held-out scenes for the final check (0 = skip)")
    ap.add_argument("--init", required=True, help="generate = the LLM writes the start program from scratch (real experiments); weak = deliberately weak hand-written program (debugging only); or a file path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    random.seed(a.seed)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = out / "log.jsonl"
    pop = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []

    def add(code, tokens, parent_score=None, valid=True):
        path = out / f"prog_{len(pop):03d}.py"; path.write_text(code)
        if valid:
            res = evaluate(path, 0, a.episodes)          # search seeds 0..N-1
        else:                                            # unusable LLM answer: counts as an iteration, costs no episodes
            res = [{"seed": s, "failed": "invalid"} for s in range(a.episodes)]
        item = {"id": len(pop), "code": code, "results": res, "score": score(res),
                "tokens": tokens, "episodes": a.episodes if valid else 0, "mode": a.mode,
                "llm_model": os.getenv("LLM_MODEL")}
        item["accepted"] = parent_score is None or item["score"] >= parent_score + a.margin
        pop.append(item)
        with log.open("a") as f:
            f.write(json.dumps(item) + "\n")
        print(item["id"], round(item["score"], 3), "accepted" if item["accepted"] else "rejected", flush=True)

    if not pop:
        if a.init == "generate":
            code, tok = llm("Write a complete program for the task from scratch.")
            compile(code, "<llm>", "exec")
            add(code, tok)
        else:
            path = TASKS[TASK]["weak"] if a.init == "weak" else a.init
            add(pathlib.Path(path).read_text(), 0)
    while len(pop) <= a.iters:                           # resumes after a Colab disconnect
        cands = [p for p in pop if p.get("accepted", True)]
        parent = max(random.sample(cands, min(3, len(cands))), key=lambda p: p["score"])
        try:
            code, tok = mutate(parent, a.mode)
            compile(code, "<llm>", "exec")               # syntax check before spending episodes
            add(code, tok, None if a.mode == "resample" else parent["score"])
        except (SyntaxError, KeyError) as e:             # bad answer from the model; config errors are NOT caught here
            add(f"# bad LLM output: {type(e).__name__}\n", 0, valid=False, parent_score=parent["score"])

    best = max([p for p in pop if p.get("accepted", True)], key=lambda p: p["score"])
    held = out / "heldout.json"
    if a.heldout and not held.exists():                  # a finished run is not evaluated twice
        res = evaluate(out / f"prog_{best['id']:03d}.py", 1000, a.heldout)   # held-out seeds
        held.write_text(json.dumps(res))
    if held.exists():
        res = json.loads(held.read_text())
        print("held-out success:", sum(r["failed"] is None for r in res) / len(res))
