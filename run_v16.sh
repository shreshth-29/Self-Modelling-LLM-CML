#!/bin/bash
# Long retraining with full learning curves, on the finished v14 checkpoints (no new training runs). For Adi's questions (28 Nov):
#   "if you lesion and retrain, it should not hurt"    and    "a model with re-initialised task neurons should end better on a new language"
# Lesion (self or the same number of task neurons, half a layer and a quarter of a layer), then train 5,000 steps
# (the trials used 1,000; 1,500 for Indonesian):
#   A  on Indonesian (outside every set)     B  on the next language of the run's own set     C  on the language just trained
# Recorded at 13 points along the way: validation loss, training loss, chrF on test sentences, chrF on training sentences.
# Start checkpoints: phases 10, 11, 12 of every run (one per language of the cycle). 105 jobs.
#   1. checks the machine, downloads those checkpoints from HF   2. tiny test of every trial (stops if it fails)
#   3. all jobs   4. figures and table (analysis/v16/summary)    5. commit + push (after 3 and after 4)
# Start:   cd /workspace/shreshth && mkdir -p logs && nohup bash run_v16.sh > logs/run_v16.log 2>&1 &
# Watch:   tail -f logs/run_v16.log        Stopped? Start it again with the same command: finished jobs are skipped.
# More checkpoints or longer:   V16_PHASES=10,11,12,22,23,24 V16_STEPS=10000 bash run_v16.sh
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate
mkdir -p logs; export HF_HUB_DISABLE_XET=1
python -u exp_v14.py --stage prep,long,long_summary,push "$@"
