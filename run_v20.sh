#!/bin/bash
# v20: checks on the EXISTING v19 checkpoints (no new models are trained). 9 models = seed 1 of each language set.
#   A. persistence, phases 6 -> 30, with the two halves of the score saved separately (is the gap there in "same firing" alone?)
#   B. lesion (weights shuffled), then Indonesian and Turkish for 1,500 steps, from phases 12, 20 and 28:
#        matched: threshold 0.20, 640 neurons per layer: core | random non-core | non-core MATCHED on activity and weight size
#        tau30:   the same three with the core found at threshold 0.30, 128 neurons per layer
#   1. checks the machine, downloads data + 61 GB of checkpoints   2. tiny test (stops if it fails)   3. 324 jobs   4. summary   5. commit + push
# Needs: 8 GPUs with 32 GB each (about 2.5 to 3 hours), 120 GB of disk. Fewer GPUs work too, only slower.
# Start:   cd /workspace/shreshth && git pull && mkdir -p logs && nohup bash run_v20.sh > logs/run_v20.log 2>&1 &
# Watch:   tail -f logs/run_v20.log        Stopped? Start it again with the same command: finished work is skipped.
# Turn the machine off by itself at the end (start it right after the line above):
#   nohup bash auto_off_v20.sh > logs/auto_off_v20.log 2>&1 &
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate
mkdir -p logs; export HF_HUB_DISABLE_XET=1
python -u exp_v20.py "$@"
