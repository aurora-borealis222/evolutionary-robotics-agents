# Evolutionary Discovery of Robot Motion Planners

## Tasks 

Warm-up tasks:
- StackCube-v1
- StackPyramid-v1

Harder tasks:
- PullCubeTool-v1
- PullCubeToolRot-v1 (our variant, see custom_envs.py)

## LLM

**Gemini Helium**, free tier

**GEMINI_API_KEY** and **LLM_MODEL** are env vars; keep ONE model for all runs.

## Evaluate a program
```
TASK=PullCubeTool-v1 RES=256 python evaluate.py seed-programs/seed_tool.py START N (scenes START..START+N-1)
```

## Create videos
```
VIDEO_DIR=videos TASK=... python evaluate.py PROGRAM 0 5
```

## Evolution
```
TASK=... RES=256 python evolve.py --mode whole|hint|stage|resample|hint-shuffled --init generate|weak|FILE \
             --iters 8 --episodes 10 --heldout 50 --out runs/NAME (--out and --init required; same --out = resume)
```

## Summary of all runs

```
python summarize.py runs
```

## Plots
```
python plot_results.py runs TaskName=start_heldout_success ...
```

## Project directories

- *starts* contains start programs.
- *runs* contains all the runs. Run name follows the template **TaskName_mode_s{n}** where *n* is a run number. For every run there are:
  - Programs
  - Log
  - Held-out results
- *seed-programs* contains reference (hand-written) programs for debugging, solve the tasks with the same RobotAPI.
- *weak-programs* - hand-written programs deliberately broken (debug only).
- *videos* directory contains video recordings that demonstrate both successful and failed executions of harder tasks **PullCubeTool-v1** and **PullCubeToolRot-v1**. Examples of videos of warm-up tasks can be found in Jupyter notebooks.
- *notebooks* contains two Jupyter notebooks with experiments for warm-up and harder tasks.
- *results* - result plots for search and held-out
