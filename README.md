# Evolutionary discovery of robot motion programs (ManiSkill3)

An LLM writes and iteratively rewrites staged robot control programs; a separate evaluator, the only
component that sees simulator ground truth, scores them. We compare how much a failing-stage label and a
stage-restricted edit add on top of plain runtime messages, at a matched budget of 90 simulator episodes
per search. Report: `report/main.pdf`.

## Tasks 

Warm-up tasks:
- **StackCube-v1**
- **StackPyramid-v1**

Harder tasks:
- **PullCubeTool-v1**
- **PullCubeToolRot-v1** (our variant)

## Layout
- `robot.py` – `RobotAPI`, the only object an evolved program sees (`find_color`, `color_points`, `move`, `open`, `close`); planner = ManiSkill `PandaArmMotionPlanningSolver` (mplib 0.1.1, straight-line screw motion + IK, no obstacles, no RRT fallback).
- `tasks.py` – tasks, stages, ground-truth stage checks, task text and contract. Tasks: `StackCube-v1`, `StackPyramid-v1` (warm-ups), `PullCubeTool-v1`, `PullCubeToolRot-v1`.
- `custom_envs.py` – registers `PullCubeToolRot-v1` (our variant: tool rotated by a random angle within ±60°).
- `evaluate.py` – evaluator (ground truth lives here only). `evolve.py` – evolutionary loop and modes. `run_matrix.sh` – the experiment matrix.
- `summarize.py`, `analyze.py`, `plot_results.py`, `check_logs.py`, `make_videos.py` – tables, statistics, figures, data-quality check, videos.

## Project directories
- *starts* contains start programs (one per task, shared by all modes).
- *runs* contains all the runs. Run name follows the template **TaskName_mode_s{n}** where *n* is a run number. For every run there are:
  - Programs
  - Log
  - Held-out results
- *seed-programs* contains reference (hand-written) programs for debugging, solve the tasks with the same RobotAPI.
- *weak-programs* - hand-written programs deliberately broken (debug only).
- *videos* directory contains video recordings that demonstrate both successful and failed executions of harder tasks **PullCubeTool-v1** and **PullCubeToolRot-v1**. Examples of videos of both warm-up and harder tasks can be found in Jupyter notebooks as well.
- *notebooks* contains two Jupyter notebooks with experiments for warm-up and harder tasks.
- *results* - outputs of the scripts, contains main results.

## Installation
```
# setup vulkan
!mkdir -p /usr/share/vulkan/icd.d
!wget -q https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/nvidia_icd.json
!wget -q https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/10_nvidia.json
!mv nvidia_icd.json /usr/share/vulkan/icd.d
!mv 10_nvidia.json /usr/share/glvnd/egl_vendor.d/10_nvidia.json
!apt-get update && apt-get install -y --no-install-recommends libvulkan-dev
# dependencies
!pip install --upgrade mani_skill tyro
```

```
!pip install -q -r requirements.txt
```

## Reproduce
1. Check the reference program: `TASK=PullCubeTool-v1 RES=256 python evaluate.py seed_tool.py 0 20`

2. Create the start programs (once per task; the LLM writes them from scratch):
```bash
TASK=PullCubeTool-v1    RES=256 python evolve.py --mode whole --init generate --iters 0 --episodes 10 --heldout 0 --out runs/Tool_gen_probe
TASK=PullCubeToolRot-v1 RES=256 python evolve.py --mode whole --init generate --iters 0 --episodes 10 --heldout 0 --out runs/ToolRot_gen_probe
mkdir -p starts && cp runs/Tool_gen_probe/prog_000.py starts/PullCubeTool_start.py && cp runs/ToolRot_gen_probe/prog_000.py starts/PullCubeToolRot_start.py
```
   Start level on the 50 held-out scenes (`TASK=... python evaluate.py starts/X_start.py 1000 50`): PullCubeTool 0.76, PullCubeToolRot 0.68.

3. Searches (each: start + 8 iterations × 10 episodes = 90 episodes, then 50 held-out episodes; an interrupted run resumes when the same command is repeated):
```bash
bash run_matrix.sh PullCubeTool    "whole hint stage" "0 1 2 3"
bash run_matrix.sh PullCubeTool    "resample hint-shuffled" "0 1"
bash run_matrix.sh PullCubeToolRot "whole hint stage" "0 1 2 3"
bash run_matrix.sh PullCubeToolRot "resample hint-shuffled" "0 1"
```
4. Results:
```bash
mkdir -p results
python summarize.py runs > results/summary_runs.txt
python analyze.py runs PullCubeTool=0.76 PullCubeToolRot=0.68 --csv results | tee results/analysis.txt
python plot_results.py runs PullCubeTool=0.76 PullCubeToolRot=0.68      # results_search.png, results_heldout.png
python check_logs.py runs | tee results/check_logs.txt
```
5. Videos (one scene per process, correctly labelled `<task>_seed<seed>_<success|failed_stage>.mp4`):
```bash
TASK=PullCubeToolRot-v1 RES=256 python make_videos.py runs/PullCubeToolRot_hint_s1/prog_00N.py videos/rot_hint 1000 1001 1002 1003 1004 1005
```

## Settings
- Seeds: search scenes 0–9, held-out scenes 1000–1049; repeated searches `s0`–`s3` (main modes), `s0`–`s1` (controls); `--seed` seeds Python's `random` (parent selection).
- Budget: 90 simulator episodes per search (+50 held-out); the number of LLM calls is 8 per search in every mode (`resample` also 8).
- Acceptance: a child is accepted if its score ≥ parent score + 0.03; parent = best of 3 random accepted programs.
- Modes: `whole`, `hint`, `stage` (main); `resample`, `hint-shuffled` (controls). All modes get the same runtime messages.
- LLM: `gemini-helium` (Gemini API free tier, `google-genai` Interactions API, default sampling, stateless calls); 6 retries on 429/503. Check `python check_logs.py runs` for the model names actually logged.
- Cost: about 3 s per simulator episode on a Colab T4 (≈ 7 min of simulation per search); 1.4–3.8 × 10^5 tokens per search, ≈ 8.4 × 10^6 tokens for all 32 searches.

## Main results (held-out success, 50 scenes, mean of repeats)
| task (start) | whole | hint | stage | resample | hint-shuffled |
|---|---|---|---|---|---|
| PullCubeTool (0.76) | 0.82 | 0.88 | 0.90 | 0.88 | 0.77 |
| PullCubeToolRot (0.68) | 0.68 | 0.81 | 0.81 | 0.78 | 0.68 |

Per-run values, statistics and the discussion are in the report; raw numbers in `results/`.

## Known issues
- No sandbox: generated code runs in the evaluator process behind a static filter (no imports, no underscore attributes).
- Two searches have a repeated record id in `log.jsonl` (`PullCubeToolRot_stage_s1`, id 7, which also logged 100 instead of 90 episodes; `PullCubeTool_resample_s1`, id 5), probably because two processes briefly wrote to one run directory. The program file of the best id was not the best logged program, so we re-evaluated the best logged program on the 50 held-out scenes: 0.76 instead of 0.70 (Rot, stage, s1) and 0.88 instead of 0.72 (Tool, resample, s1). All tables and figures use the re-evaluated values (`heldout_fixed.json` in those two run directories); see `results/check_logs.txt`. For these two runs `heldout.json` was replaced by the re-evaluated result (`heldout_fixed.json`); the original file is kept as `heldout_old.json` for transparency.
- The first batch of videos was mislabelled (ManiSkill writes no file for an episode without a simulator step). The videos were saved anyway for demo purposes; use `make_videos.py` to generate more, also you can check Jupyter notebook with main experiments.
- The reference programs fail sometimes in `pull` ("screw plan failed"): the planner has no fallback.
- Not implemented: diagnosis from robot-observable signals only, causal attribution by pose substitution (see the report's limitations).
