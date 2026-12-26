#!/bin/bash
# usage: bash run_matrix.sh PullCubeTool "whole hint stage" "0 1 2"
task=$1; modes=$2; seeds=$3
for seed in $seeds; do
  for m in $modes; do
    name=${task}_${m}_s${seed}
    for try in 1 2 3 4 5 6; do
      TASK=${task}-v1 RES=256 python evolve.py --mode $m --init starts/${task}_start.py --iters 8 --episodes 10 \
        --heldout 50 --margin 0.03 --seed $seed --out runs/$name && break
      echo "retry $try for $name"; sleep 60
    done
  done
done
