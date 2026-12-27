"""Videos of successful and failed episodes, correctly labelled.

usage:  TASK=PullCubeToolRot-v1 RES=256 python make_videos.py PROG.py OUT_DIR SEED [SEED ...]
        e.g. ... python make_videos.py runs/PullCubeToolRot_hint_s1/prog_005.py videos/rot_hint 1000 1001 1002

Every scene is run in its OWN evaluate.py process with its OWN video folder, so the file that appears
there belongs to exactly this scene. (ManiSkill's RecordEpisode writes no file for an episode without a
single env.step and then numbers later files from the wrong episode; one folder per scene avoids that.)
Output name: OUT_DIR/<task>_seed<seed>_<success|failed_<stage>>.mp4; a scene without a file is reported
as 'no video' (the program failed before the simulator made a single step)."""
import os, sys, json, shutil, subprocess, tempfile, glob

def run_scene(prog, seed, evaluate="evaluate.py"):
    tmp = tempfile.mkdtemp(prefix="vid_")
    env = dict(os.environ, VIDEO_DIR=tmp)
    out = subprocess.run([sys.executable, evaluate, prog, str(seed), "1"], env=env,
                         capture_output=True, text=True, timeout=300).stdout
    lines = [l for l in out.splitlines() if l.startswith("RESULT ")]
    res = json.loads(lines[-1][7:])[0] if lines else {"seed": seed, "failed": "crash"}
    return res, sorted(glob.glob(os.path.join(tmp, "*.mp4"))), tmp

def main(prog, out_dir, seeds, evaluate="evaluate.py"):
    os.makedirs(out_dir, exist_ok=True)
    task = os.getenv("TASK", "StackCube-v1").replace("-v1", "")
    for s in seeds:
        res, files, tmp = run_scene(prog, s, evaluate)
        label = "success" if res["failed"] is None else f"failed_{res['failed']}"
        if files:
            dst = os.path.join(out_dir, f"{task}_seed{s}_{label}.mp4")
            shutil.copy(files[0], dst)
            print(f"seed {s}: {label} -> {dst}", flush=True)
        else:
            print(f"seed {s}: {label}, no video (episode had no simulator step)", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]], os.getenv("EVALUATE", "evaluate.py"))
