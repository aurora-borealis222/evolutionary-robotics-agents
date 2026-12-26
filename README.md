# Evolutionary robot-program harness

## Tasks 

Warm-up tasks:
- StackCube-v1
- StackPyramid-v1

Harder tasks:
- PullCubeTool-v1
- PullCubeToolRot-v1 (our variant, see custom_envs.py)

## Evaluate a program
```
TASK=PullCubeTool-v1 RES=256 python evaluate.py seed_tool.py START N (scenes START..START+N-1)
```

## Videos
```
VIDEO_DIR=videos TASK=... python evaluate.py PROGRAM 0 5
```

## Evolution
```
TASK=... RES=256 python evolve.py --mode whole|hint|stage|resample|hint-shuffled --init generate|weak|FILE \
             --iters 8 --episodes 10 --heldout 50 --out runs/NAME (--out and --init required; same --out = resume)
```
             
## LLM
**GEMINI_API_KEY** and **LLM_MODEL** env vars; keep ONE model for all runs.


## Reference (hand-written) programs

- *seed_\*.py* solve the tasks with the same RobotAPI
- *weak_\*.py* are deliberately broken (debug only)

## Summary of all runs

```
python summarize.py runs
```

## Plots
```
python plot_results.py runs TaskName=start_heldout_success ...
```

## Videos

*videos* directory contains videos with successful and failed executions of harder tasks **PullCubeTool-v1** and **PullCubeToolRot-v1**.

Videos of warm-up tasks can be found in Jupyter notebooks.
