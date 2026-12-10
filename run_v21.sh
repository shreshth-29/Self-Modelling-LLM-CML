#!/bin/bash
# v21: "what does the core do" checks on the EXISTING v19 checkpoints (no new models). Seed 1 of each language set = 9 models.
#   A. lesion only the encoder layers or only the decoder layers (core | random non-core), then Indonesian and Turkish, from phases 20 and 28
#   B. per-neuron statistics at phases 12, 20, 28: same sentences across target languages (decoder), token selectivity, direct push on output tokens
#   C. persistence 20->21 and 28->29 with "matched to its own index" saved
#   1. machine check, data, 12 GB of checkpoints   2. tiny test (stops if it fails)   3. 117 jobs   4. summary   5. commit + push
# Needs: GPUs with 24 GB or more (8 of them: about 1 hour), 60 GB of disk.
# Start:   cd /workspace/shreshth && git pull && mkdir -p logs && nohup bash run_v21.sh > logs/run_v21.log 2>&1 &
# Then:    MAX_HOURS=3 nohup bash auto_off_v21.sh > logs/auto_off_v21.log 2>&1 &
# Watch:   tail -f logs/run_v21.log        Stopped? Start it again with the same command: finished work is skipped.
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate
mkdir -p logs; export HF_HUB_DISABLE_XET=1
python -u exp_v21.py "$@"
