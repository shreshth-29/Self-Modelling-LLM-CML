#!/bin/bash
# Adi's lesion that keeps the weight statistics, on the finished v14 checkpoints (no new training runs).
# For half of the self neurons (and the same number of task neurons; also the full count) each neuron's weights are put in a random
# order: the neuron keeps exactly the same numbers (same mean, spread, distribution), only what it learned is destroyed.
# Then the same three trials as before:  A learn Indonesian (1,500 steps) | B learn the next language of the set (1,000) | C the same language again (1,000)
# Same start checkpoints (phases 4, 6, ... 30) and the same picked neurons as the re-initialise trials, so the two lesions compare directly.
#   1. checks the machine, downloads the start checkpoints from HF   2. tiny test (stops if it fails)   3. all jobs
#   4. summary next to the re-initialise lesion (analysis/v17/summary)   5. commit + push (after 3 and after 4)
# Start:   cd /workspace/shreshth && mkdir -p logs && nohup bash run_v17.sh > logs/run_v17.log 2>&1 &
# Queue behind a run that is still going (starts by itself when run_v16.sh has ended):
#   cd /workspace/shreshth && nohup bash -c 'while pgrep -f "run_v1[6].sh" > /dev/null; do sleep 60; done; git pull --rebase --autostash; bash run_v17.sh' > logs/run_v17.log 2>&1 &
# Watch:   tail -f logs/run_v17.log        Stopped? Start it again with the same command: finished jobs are skipped.
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate
mkdir -p logs; export HF_HUB_DISABLE_XET=1
python -u exp_v14.py --stage prep,shuffle,shuffle_summary,push "$@"
