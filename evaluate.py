"""Evaluator: the only place that reads ground truth. Run: python evaluate.py prog.py 0 10"""
import io, contextlib, os, sys, json, ast, math, numpy as np, gymnasium as gym, mani_skill.envs
from robot import RobotAPI
import custom_envs   # registers our own task variants
from tasks import TASKS

TASK = os.getenv("TASK", "StackCube-v1")
STAGES = TASKS[TASK]["stages"]
RES = int(os.getenv("RES", "512"))

def load(path):
    src = open(path).read()
    for n in ast.walk(ast.parse(src)):      # light guard, NOT a security sandbox
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            raise ValueError("imports are not allowed")
        if isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            raise ValueError("private attributes are not allowed")
    ns = {"np": np, "math": math}
    exec(src, ns)
    return ns

def check(stage, env, ctx):
    return TASKS[TASK]["check"](stage, env, ctx)

def episode(prog, env, seed):
    env.reset(seed=seed)
    robot, ctx = RobotAPI(env), {}
    buf = io.StringIO()                       # everything the program prints (also planner messages)
    for stage in STAGES:
        try:
            with contextlib.redirect_stdout(buf):
                prog[stage](robot, ctx)
        except Exception as e:                # the program itself crashed
            return {"seed": seed, "failed": stage, "error": type(e).__name__,
                    "message": str(e)[:200], "stdout": buf.getvalue()[:300]}
        try:
            ok = check(stage, env, ctx)       # ground-truth check, evaluator side only
        except Exception:
            return {"seed": seed, "failed": stage, "error": "ContractError",
                    "message": "required ctx keys are missing after this stage", "stdout": buf.getvalue()[:300]}
        if not ok:
            return {"seed": seed, "failed": stage, "stdout": buf.getvalue()[:300]}
    return {"seed": seed, "failed": None}

if __name__ == "__main__":
    path, start, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    prog = load(path)
    env = gym.make(TASK, obs_mode="rgb+depth", control_mode="pd_joint_pos", sim_backend="cpu",
                   render_mode="rgb_array", sensor_configs=dict(width=RES, height=RES))
    if os.getenv("VIDEO_DIR"):               # videos of every episode (needed for the deliverable)
        from mani_skill.utils.wrappers import RecordEpisode
        env = RecordEpisode(env, os.environ["VIDEO_DIR"], save_trajectory=False, video_fps=20)
    res = [episode(prog, env, s) for s in range(start, start + n)]
    env.close()                              # flushes the last video
    print("RESULT " + json.dumps(res), flush=True)
