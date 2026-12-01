#!/bin/bash
# The relatedness campaign (v19): does the importance of the self grow as a run's languages get less related?
# 9 kinds of run x 3 seeds = 27 runs, 30 phases each, all from scratch with ONE new shared tokenizer (see v19_config.py):
#   Hindi ladder:    Hindi | Hindi, Marathi, Nepali | Hindi, Gujarati, Punjabi | Hindi, Chinese, Arabic
#   Romance ladder:  Spanish | Spanish, Portuguese, Italian | Spanish, French, Romanian | Spanish, German, Russian | Spanish, Chinese, Arabic
# Unseen-language tests on four held-out languages: Indonesian, Turkish, Finnish, Korean.
#   1. checks the machine; builds the data and the tokenizer (first time about 1 hour)      2. tiny test of everything (stops if it fails)
#   3. trains the 27 runs (about 38 hours on 8 GPUs); every checkpoint goes to HF            4. verifies every checkpoint on HF
#   5. analysis at every checkpoint (about 15 hours)      6. summary: every importance measure against every relatedness measure
#   commit + push after 1, 4, 5 and 6. A status file (analysis/v19_status.txt) is pushed every 30 minutes while it trains.
# Needs: 8 GPUs with 32 GB each, about 280 GB of disk.
# Start:   cd /workspace/shreshth && git pull && mkdir -p logs && nohup bash run_v19.sh > logs/run_v19.log 2>&1 &
# Watch:   tail -f logs/run_v19.log        Stopped? Start it again with the same command: finished work is skipped.
# Later, to train on until the runs lose plasticity:   nohup bash run_v19.sh --n_phases 60 > logs/run_v19.log 2>&1 &
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate
mkdir -p logs; export HF_HUB_DISABLE_XET=1
pkill -f watch_v19.sh 2>/dev/null
nohup bash watch_v19.sh > logs/watch_v19.log 2>&1 &
python -u exp_v19.py "$@"
