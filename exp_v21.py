"""exp_v21.py: 'what does the core do' checks on the EXISTING v19 checkpoints. No new models. One command (run_v21.sh).

Seed 1 of each of the 9 language sets = 9 models.
  A. lesion (weights shuffled, 640 neurons per layer), then a new language (Indonesian, Turkish; 1,500 steps), from phases 20 and 28:
       only the 4 ENCODER layers: core | the same number of random non-core neurons
       only the 4 DECODER layers: core | the same number of random non-core neurons      (one no-lesion baseline for both)
  B. per-neuron statistics at phases 12, 20 and 28 (core_v11.py --part mech, mech_v21.py):
       decoder: does a neuron respond to the same sentences whatever the target language is
       all layers: how much of its activity is explained by which token it sees, and by how frequent the token is
       decoder: which output tokens its outgoing weights push directly (per script)
  C. persistence 20->21 and 28->29 again, now also saving whether each neuron is matched to its own index
Stages: prep, test (tiny version of everything; stops if it fails), run, summary, push. Finished jobs are skipped on a restart.
Results: analysis/v21/.
"""
import os, sys, json, glob, time, shutil, subprocess, argparse, collections
import v19_config as CFG

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="all")
ap.add_argument("--seeds", default="1")
ap.add_argument("--families", default=",".join(CFG.FAMILIES))
ap.add_argument("--lesion_phases", default="20,28")
ap.add_argument("--mech_phases", default="12,20,28")
ap.add_argument("--heldouts", default="indonesian,turkish")
args = ap.parse_args()

REPO = CFG.REPO; os.chdir(REPO); sys.path.insert(0, REPO)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
PY = sys.executable
LOGS = os.path.join(REPO, "logs"); os.makedirs(LOGS, exist_ok=True)
ALL = ["prep", "test", "run", "summary", "push"]
STAGES = ALL if args.stage == "all" else [s for s in args.stage.split(",") if s]
assert all(s in ALL for s in STAGES), f"stages are: {ALL}"
SEEDS = [int(s) for s in args.seeds.split(",")]
FAMS = [f for f in args.families.split(",") if f]
LES_PH = [int(p) for p in args.lesion_phases.split(",")]
MECH_PH = [int(p) for p in args.mech_phases.split(",")]
HELD = [h for h in args.heldouts.split(",") if h]
N = CFG.N_PHASES
MODS = CFG.models(SEEDS, FAMS, include_old=False)
OUTROOT = "v21"
SIDES = {"enc": "none,self@1.0,task@1.0", "dec": "self@1.0,task@1.0"}      # the no-lesion baseline is trained once, in the encoder job
STATE = {"pushed": None, "problems": []}

def say(*a):
    print(time.strftime("%a %H:%M"), *a, flush=True)

def problem(s):
    STATE["problems"].append(s); say("PROBLEM:", s)

def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, **kw)

# =============================================================================================== the machine
def gpus():
    """[(index, memory in GB)]"""
    r = sh(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"])
    out = []
    for line in r.stdout.strip().splitlines():
        i, mb = [x.strip() for x in line.split(",")]
        out.append((int(i), float(mb) / 1024))
    return out

def ram_gb():
    """memory this container may use (the smaller of the machine's memory and the container's limit)"""
    total = float("inf")
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                total = float(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = open(p).read().strip()
            if v.isdigit():
                total = min(total, int(v) / 2 ** 30)
        except Exception:
            pass
    return total if total != float("inf") else 64.0

def cpus():
    n = os.cpu_count() or 4
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(per))))
    except Exception:
        pass
    return n

# =============================================================================================== the scheduler
def run_jobs(jobs, retries=0, status=None, status_every=1800):
    """Run jobs side by side. A job = dict(name, cmd, env, log, need (GPU GB), ram (GB), done (marker file or None), ok (exit codes that count as fine),
    clean (a folder to empty before every start, or None)).
    A job starts on the GPU with the most free memory as soon as its GPU memory and ordinary memory fit. "--gpu <index>" is added to cmd.
    Jobs whose marker file exists are skipped. Returns the names of the jobs that failed."""
    G = gpus()
    if not G:
        problem("no GPU found (nvidia-smi gave nothing)"); return [j["name"] for j in jobs]
    free = {i: gb - 1.0 for i, gb in G}; biggest = max(free.values())
    ram_total = ram_gb() - 4.0; ram_free = ram_total
    max_par = max(1, cpus() - 1)
    pending = collections.deque(j for j in jobs if not (j.get("done") and os.path.exists(j["done"])))
    if len(pending) < len(jobs):
        say(f"  {len(jobs) - len(pending)} of {len(jobs)} jobs were already finished earlier: skipped")
    total, fin, running, failed, tries = len(pending), 0, [], [], collections.Counter()
    t_status = time.time()
    while pending or running:
        started = True
        while pending and len(running) < max_par and started:
            started = False
            for k, j in enumerate(pending):
                need = min(j["need"], biggest); ram = min(j.get("ram", 4.0), ram_total)
                g = next((i for i in sorted(free, key=lambda i: -free[i]) if free[i] >= need - 1e-6), None)
                if g is None or (ram > ram_free + 1e-6 and running):
                    continue
                del pending[k]
                free[g] -= need; ram_free -= ram
                if j.get("clean"):
                    shutil.rmtree(j["clean"], ignore_errors=True)
                lf = open(j["log"], "a")
                lf.write(f"\n===== {time.strftime('%a %H:%M')} | GPU {g} | {' '.join(j['cmd'])}\n"); lf.flush()
                p = subprocess.Popen(j["cmd"] + ["--gpu", str(g)], cwd=REPO, env={**os.environ, **j.get("env", {})}, stdout=lf, stderr=subprocess.STDOUT)
                running.append((p, j, g, need, ram, lf)); started = True
                say(f"  started  {j['name']}  (GPU {g})")
                break
        time.sleep(5)
        for item in list(running):
            p, j, g, need, ram, lf = item
            rc = p.poll()
            if rc is None:
                continue
            running.remove(item); free[g] += need; ram_free += ram; lf.close()
            if rc in j.get("ok", (0,)):
                fin += 1
                if j.get("done"):
                    os.makedirs(os.path.dirname(j["done"]), exist_ok=True); open(j["done"], "w").write(time.strftime("%Y-%m-%d %H:%M") + "\n")
                say(f"  finished {j['name']}  ({fin} of {total} done)")
            elif tries[j["name"]] < retries:
                tries[j["name"]] += 1; pending.append(j)
                say(f"  FAILED   {j['name']} (exit code {rc}); it will be started again (try {tries[j['name']] + 1})")
            else:
                failed.append(j["name"])
                problem(f"{j['name']} failed (exit code {rc}); see {os.path.relpath(j['log'], REPO)}. The other jobs continue.")
        if status and time.time() - t_status > status_every:
            t_status = time.time(); status()
    return failed

def tail(path, n=25):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except Exception:
        return "(no log)"

# =============================================================================================== push
def push(msg):
    sh(["git", "add", "-A"])
    sh(["git", "commit", "-q", "-m", msg])
    r = sh(["git", "pull", "--rebase", "-q"])                # other machines of the same pilot may have pushed (their files have other names)
    if r.returncode != 0:
        sh(["git", "rebase", "--abort"])
    r = sh(["git", "push", "-q"])
    STATE["pushed"] = r.returncode == 0
    say("pushed" if STATE["pushed"] else f"PUSH FAILED (results are on this machine; run: git push) {r.stderr.strip()[:200]}")


# =============================================================================================== jobs
def here(run):
    return {int(os.path.basename(f)[1:4]) for f in glob.glob(os.path.join(REPO, "runs", run, "ckpt", "p*.pt"))}

def jobs_for(mods, outroot, tiny=False):
    jobs = []
    for m in mods:
        fam = CFG.FAMILIES[m["family"]]; lab, run = m["label"], m["run"]; have = here(run)
        env = {"CML_LANGSET": fam["langset"]}; log = os.path.join(LOGS, f"{outroot}_{lab}.log")
        def add(name, out, extra, need, ram, marker=".done"):
            d = os.path.join(REPO, "analysis", outroot, out)
            jobs.append(dict(name=f"{name} {lab}", cmd=[PY, "-u", "core_v11.py", "--outroot", outroot, "--family", m["family"], "--out", out] + extra,
                             env=env, log=log, need=need, ram=ram, done=os.path.join(d, marker), clean=None))
        for p in (MECH_PH[-1:] if tiny else MECH_PH):
            if p in have:
                add(f"neuron statistics, phase {p}", f"mech/{lab}", ["--part", "mech", "--tau", "0.2", "--model", f"{lab}={run}:{p}"], 12, CFG.NEED_RAM["light"], marker=f".done_p{p:03d}")
        for p in (LES_PH[-1:] if tiny else LES_PH):
            if p in have and p + 1 in have:
                add(f"persistence {p}->{p + 1}", f"persistence/{lab}", ["--part", "matrix", "--compact", "--tau", "0.2", "--model", f"{lab}={run}:{p}", "--extra_taus", "0.30"],
                    CFG.NEED_GB["light"], CFG.NEED_RAM["light"], marker=f".done_p{p:03d}")
        for p in (LES_PH[-1:] if tiny else LES_PH):
            if p not in have:
                continue
            for name in (HELD[:1] if tiny else HELD):
                for side, conds in SIDES.items():
                    add(f"{side} only: lesion + {name}, from phase {p}", f"side_{side}/heldout_{name}/{lab}/p{p:03d}",
                        ["--part", "train", "--task", name, "--model", f"{lab}_p{p}={run}:{p}", "--mode", "shuffle", "--conds", conds, "--side", side,
                         "--tau", "0.2", "--fixed_n", "640", "--lr", CFG.HELDOUT_LR, "--seeds", "0", "--steps", "20" if tiny else str(CFG.HELDOUT_STEPS)],
                        CFG.NEED_GB["retrain"], CFG.NEED_RAM["retrain"])
    return jobs

def need_phases(tiny=False):
    if tiny:
        return [LES_PH[-1], LES_PH[-1] + 1]
    return sorted(set(MECH_PH) | set(LES_PH) | {p + 1 for p in LES_PH})

def fetch(mods, phases):
    import v14_hf as HF
    for m in mods:
        if not set(phases) <= here(m["run"]):
            got = HF.download(m["run"], phases)
            say(f"  {m['run']}: {len(got)} of {len(phases)} needed checkpoints are on this machine")
            if len(got) < len(phases):
                problem(f"{m['run']}: {len(phases) - len(got)} checkpoints could not be downloaded; the tests that need them are left out")

# =============================================================================================== stages
def stage_prep():
    say("STAGE prep: machine, logins, data")
    G = gpus()
    say(f"  GPUs: {len(G)} (" + ", ".join(f"{gb:.0f} GB" for _, gb in G) + f") | memory {ram_gb():.0f} GB | CPU cores {cpus()}")
    r = sh([PY, "-c", "import torch; x = torch.randn(64, 64, device='cuda'); print(torch.__version__, torch.cuda.get_device_name(0), float((x @ x).sum()) * 0 + 1)"])
    if r.returncode != 0:
        print(r.stderr[-1500:]); say("STOP: this machine's PyTorch cannot use its GPU (lines above)."); sys.exit(1)
    say(f"  PyTorch works on the GPU: {r.stdout.strip().rsplit(' ', 1)[0]}")
    free = shutil.disk_usage(REPO).free / 2 ** 30
    want = len(MODS) * len(need_phases()) * 0.27 + 25
    say(f"  disk free: {free:.0f} GB | needed: about {want:.0f} GB")
    if free < want and not os.environ.get("V14_SKIP_DISK"):
        say("STOP: not enough disk. Rent more disk, or set V14_SKIP_DISK=1 to go on anyway."); sys.exit(1)
    import v14_hf as HF
    try:
        say(f"  Hugging Face login OK; checkpoints come from {HF.ckpt_repo()}")
    except Exception as e:
        say(f"STOP: Hugging Face login does not work ({type(e).__name__}). Run the standard setup block first."); sys.exit(1)
    if "push" in STAGES and sh(["git", "push", "--dry-run"]).returncode != 0:
        say("STOP: git push does not work on this machine. Run the standard setup block first."); sys.exit(1)
    say("  data, held-out languages, FLORES and the tokenizer: prep_v19.py (downloads them from the HF data repo)")
    with open(os.path.join(LOGS, "v21_prep.log"), "a") as lf:
        rc = subprocess.run([PY, "-u", "prep_v19.py"], cwd=REPO, stdout=lf, stderr=subprocess.STDOUT).returncode
    print(tail(os.path.join(LOGS, "v21_prep.log"), 12), flush=True)
    if rc != 0:
        say("STOP: the data step did not finish (lines above; full log: logs/v21_prep.log). Send them to Claude."); sys.exit(1)
    sh(["git", "checkout", "--", "analysis/v19"])                 # prep rewrites two small v19 tables; keep the committed ones

def stage_test():
    say("STAGE test: a tiny version of everything on two models (about 10 minutes). Nothing real starts until this passes.")
    root = OUTROOT + "_test"
    shutil.rmtree(f"analysis/{root}", ignore_errors=True)
    for f in glob.glob(f"logs/{root}_*"):
        os.remove(f)
    def stop(what, log=None):
        say(f"TEST FAILED at: {what}. Nothing else was run. Send these lines to Claude:")
        if log:
            print(tail(log, 40))
        sys.exit(1)
    mods = [m for m in MODS if m["family"] in (FAMS[0], FAMS[-1])][:2]
    fetch(mods, need_phases(tiny=True))
    jobs = jobs_for(mods, root, tiny=True)
    if len(jobs) != 4 * len(mods):
        stop(f"building the jobs (got {len(jobs)}, expected {4 * len(mods)}; are the checkpoints here?)")
    t0 = time.time(); bad = run_jobs(jobs)
    if bad:
        stop(bad[0], os.path.join(LOGS, f"{root}_{bad[0].split()[-1]}.log"))
    r = sh([PY, "summary_v21.py", "--root", root, "--tiny"])
    if r.returncode != 0 or not os.path.exists(f"analysis/{root}/summary/report.txt"):
        print(r.stdout[-3000:], r.stderr[-3000:]); stop("the summary")
    print(r.stdout[-1500:], flush=True)
    shutil.rmtree(f"analysis/{root}", ignore_errors=True)
    say(f"TEST OK ({(time.time() - t0) / 60:.0f} minutes)")

def stage_run():
    say(f"STAGE run: {len(MODS)} models")
    fetch(MODS, need_phases())
    jobs = jobs_for(MODS, OUTROOT)
    n_les = sum("lesion" in j["name"] for j in jobs)
    say(f"  {len(jobs)} jobs: {len(jobs) - n_les} short recording jobs, {n_les} lesion jobs (3 short trainings for the encoder, 2 for the decoder). Progress per model: logs/{OUTROOT}_<model>.log")
    T0 = time.time()
    def status():
        d = len(glob.glob(f"analysis/{OUTROOT}/*/heldout_*/*/*/.done")); h = (time.time() - T0) / 3600
        say(f"  STATUS: {d} of {n_les} lesion jobs done after {h:.1f} hours" + (f"; at this speed about {h * (n_les - d) / d:.1f} hours are left" if d else ""))
    run_jobs(jobs, retries=1, status=status, status_every=900)

def stage_summary():
    say("STAGE summary")
    r = sh([PY, "summary_v21.py", "--root", OUTROOT])
    print(r.stdout, flush=True)
    if r.returncode != 0:
        print(r.stderr[-3000:], flush=True); problem("the summary stopped with an error (the tables of the single tests are still in analysis/v21/)")

# =============================================================================================== main
say(f"exp_v21 | stages: {', '.join(STAGES)} | families: {', '.join(FAMS)} | seeds: {SEEDS} | lesion from phases {LES_PH} | new languages: {', '.join(HELD)}")
RUNNERS = {"prep": stage_prep, "test": stage_test, "run": stage_run, "summary": stage_summary}
for s in ALL:
    if s not in STAGES or s == "push":
        continue
    RUNNERS[s]()
    if "push" in STAGES and s in ("run", "summary"):
        push(f"v21 checks on the v19 checkpoints: after {s}")

say("=" * 70)
if STATE["problems"]:
    say(f"FINISHED WITH {len(STATE['problems'])} PROBLEM(S):")
    for p in STATE["problems"]:
        print("   -", p, flush=True)
else:
    say("ALL DONE, no problems.")
if "push" in STAGES:
    say("Results on GitHub: " + ("pushed." if STATE["pushed"] else "NOT pushed. Run: git push"))
if STATE["pushed"] and not STATE["problems"]:
    say("No new checkpoints were made. The instance can be destroyed.")
