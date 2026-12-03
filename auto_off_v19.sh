#!/bin/bash
# Turns this Vast instance off by itself when the v19 run (and the second pass, if it is queued) is over, so it never sits idle.
#   bash auto_off_v19.sh --check     only checks that it can do it (instance id, the Vast command line tool, what is running). Changes nothing.
#   nohup bash auto_off_v19.sh > logs/auto_off.log 2>&1 &      arms it
# What it does when nothing of the run is going any more:
#   DESTROY  only if all of this is true: every checkpoint was verified on Hugging Face, the last run ended with "ALL DONE, no problems",
#            its results are pushed, and nothing is left unpushed in git.
#   STOP     in every other case (a problem, something not pushed, or the run still going after the time limit). A stopped instance keeps
#            its disk and only costs the small storage price; the reason is written to logs/auto_off.log and pushed to GitHub.
#   If destroying is refused (the key that Vast puts on the instance may only be allowed to stop), it stops instead.
# Time limit: MAX_HOURS (default 22) after arming. To cancel:  pkill -f auto_off_v19.sh
cd /workspace/shreshth || exit 1
source /venv/main/bin/activate 2>/dev/null
MAX_HOURS=${MAX_HOURS:-22}
ID=${CONTAINER_ID:-${VAST_CONTAINERLABEL#C.}}
say() { echo "$(date -u '+%a %H:%M') $*"; }
running() { pgrep -f "exp_v19.py" > /dev/null || pgrep -f "run_v1[9].sh" > /dev/null || pgrep -f "run_v19_more" > /dev/null; }
command -v vastai > /dev/null || pip install -q vastai > /dev/null 2>&1

if [ "$1" = "--check" ]; then
  echo "instance id: ${ID:-NOT FOUND}"
  command -v vastai > /dev/null && echo "vastai tool: found" || echo "vastai tool: NOT FOUND (pip install vastai failed)"
  if [ -n "$ID" ] && command -v vastai > /dev/null; then
    out=$(vastai start instance "$ID" 2>&1 | head -n 3)          # starting a running instance changes nothing: it only shows whether the key works
    echo "test call (start of an instance that is already running): $out"
  fi
  running && echo "the v19 run: going" || echo "the v19 run: NOT going"
  pgrep -f "run_v19_more" > /dev/null && echo "second pass: queued or going" || echo "second pass: not queued"
  exit 0
fi

[ -z "$ID" ] && { say "no instance id found (CONTAINER_ID is empty): cannot turn the instance off. Nothing armed."; exit 1; }
command -v vastai > /dev/null || { say "the vastai tool is missing: cannot turn the instance off. Nothing armed."; exit 1; }
say "armed for instance $ID: waiting for the v19 run to end (time limit $MAX_HOURS hours)"
t0=$(date +%s); quiet=0; late=0
while [ $quiet -lt 3 ]; do
  sleep 60
  if running; then quiet=0; else quiet=$((quiet + 1)); fi
  if [ $(( ($(date +%s) - t0) / 3600 )) -ge "$MAX_HOURS" ]; then late=1; break; fi
done

LOG=logs/run_v19.log; [ -s logs/run_v19_more.log ] && LOG=logs/run_v19_more.log
why=""
[ $late -eq 1 ] && why="the run was still going after $MAX_HOURS hours"
grep -q "Checkpoints on HF: ALL VERIFIED" logs/run_v19.log || why="${why:+$why; }the checkpoints were not all verified on Hugging Face"
grep -q "ALL DONE, no problems" "$LOG" || why="${why:+$why; }$LOG does not end with ALL DONE, no problems"
grep -q "Results on GitHub: pushed" "$LOG" || why="${why:+$why; }$LOG does not say the results are pushed"
git add -A > /dev/null 2>&1; git commit -q -m "v19: logs at the end" > /dev/null 2>&1
git pull --no-rebase --no-edit -q > /dev/null 2>&1; git push -q > /dev/null 2>&1
git fetch -q 2>/dev/null
[ -n "$(git log origin/main..HEAD --oneline 2>/dev/null)" ] && why="${why:+$why; }some commits could not be pushed to GitHub"
[ -n "$(git status --porcelain -- analysis 2>/dev/null)" ] && why="${why:+$why; }some result files are not committed"

if [ -z "$why" ]; then
  say "everything is verified and pushed: DESTROYING instance $ID"
  vastai destroy instance "$ID" 2>&1 | head -n 3
  sleep 120
  say "still here two minutes later, so destroying was refused: STOPPING instead (destroy it by hand on the Vast page)"
else
  say "NOT destroying, because: $why"
  say "STOPPING instance $ID instead (the disk is kept; look at the logs, then restart or destroy it on the Vast page)"
  cp logs/auto_off.log analysis/v19_auto_off.txt 2>/dev/null
  git add analysis/v19_auto_off.txt > /dev/null 2>&1; git commit -q -m "v19: instance stopped, not destroyed" > /dev/null 2>&1; git push -q > /dev/null 2>&1
fi
vastai stop instance "$ID" 2>&1 | head -n 3
