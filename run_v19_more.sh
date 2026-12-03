#!/bin/bash
# Second pass of the v19 analysis: adds what the first pass left out, then makes the summary again and pushes.
# (First pass: the plasticity rule cut the Spanish-only runs off at phase 5. Their validation loss creeps up from overfitting
#  the same data, while chrF stays flat; the rule is meant for runs that switch language. One-language runs now use every checkpoint.)
# Finished jobs are skipped, so this only runs the missing ones (about 1 to 2 hours).
# Queue it behind the run that is going:
#   cd /workspace/shreshth && nohup bash -c 'while pgrep -f "run_v1[9].sh" > /dev/null; do sleep 60; done; git pull --no-rebase --no-edit; bash run_v19_more.sh' > logs/run_v19_more.log 2>&1 &
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate
mkdir -p logs; export HF_HUB_DISABLE_XET=1
python -u exp_v19.py --stage analyze,summary,push "$@"
