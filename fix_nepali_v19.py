"""fix_nepali_v19.py: more Nepali data, then restart ONLY the Hindi, Marathi, Nepali runs (hi_same). Everything else keeps running.

Why: data/en-ne had 127,000 pairs (opus-100, mostly software menus). The model overfits it in a few thousand steps, every Nepali
phase is flagged as diverged and retried at a lower learning rate.

  python -u fix_nepali_v19.py            builds the new data; if it is good (at least 500,000 clean pairs) it swaps it in and restarts the runs
  python -u fix_nepali_v19.py --data_only    only builds data/en-ne_new and prints what it found (touches nothing that runs)

1. New Nepali data: the NLLB mined English-Nepali sentence pairs (Meta / AllenAI; the pairs come with a quality score).
   Tried in this order: the AllenAI file, then the copy on OPUS. Cleaning as for every other language (NFC, 3 to 250 characters,
   length ratio, Devanagari letters, no duplicates), best-scoring pairs first, 2,000 for validation, up to 993,016 for training.
2. Swap + restart: the hi_same training processes are paused, their checkpoints are deleted here and on Hugging Face (they were trained
   on the old data), data/en-ne is replaced (the old one is kept as data/en-ne_opus100), and the processes are stopped.
   The scheduler of run_v19.sh then starts those runs again from phase 0 by itself (it retries a stopped run twice).
The tokenizer is NOT touched: it already covers Nepali (same script as Hindi and Marathi).
"""
import os, sys, json, re, gzip, zipfile, io, random, shutil, signal, subprocess, time, unicodedata, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--data_only", action="store_true"); ap.add_argument("--min_pairs", type=int, default=500_000); args = ap.parse_args()
import v19_config as CFG
os.chdir(CFG.REPO)
N_TRAIN, N_VAL = 993_016, 2000
DEVA = re.compile(r"[ऀ-ॿ]"); LAT = re.compile(r"[A-Za-z]")
norm = lambda x: unicodedata.normalize("NFC", x or "").strip()
say = lambda *a: print(*a, flush=True)
TMP = "data/_nepali_dl"; NEW = "data/en-ne_new"
os.makedirs(TMP, exist_ok=True)

def fetch(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        return True
    say(f"  downloading {url}")
    r = subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-sS", "-o", dst + ".part", url])
    if r.returncode != 0 or not os.path.exists(dst + ".part") or os.path.getsize(dst + ".part") < 1_000_000:
        say("    not available"); return False
    os.replace(dst + ".part", dst); say(f"    {os.path.getsize(dst) / 2 ** 20:.0f} MB"); return True

def rows_allenai():
    """lines of the AllenAI file: tab-separated, the two sentences first, then the score and where they came from"""
    dst = f"{TMP}/eng_Latn-npi_Deva.gz"
    if not fetch("https://storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-npi_Deva.gz", dst):
        return None
    out = []
    with gzip.open(dst, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            a, b = p[0], p[1]
            en, ne = (a, b) if DEVA.search(b) else (b, a)
            score = 0.0
            for x in p[2:5]:
                try:
                    score = float(x); break
                except ValueError:
                    pass
            out.append((score, en, ne))
    return out

def rows_opus():
    dst = f"{TMP}/opus_nllb_en-ne.zip"
    if not fetch("https://object.pouta.csc.fi/OPUS-NLLB/v1/moses/en-ne.txt.zip", dst):
        return None
    z = zipfile.ZipFile(dst); names = z.namelist()
    f_en = next((n for n in names if n.endswith(".en")), None); f_ne = next((n for n in names if n.endswith(".ne")), None)
    f_sc = next((n for n in names if n.endswith(".scores")), None)
    if not f_en or not f_ne:
        say(f"    unexpected files in the zip: {names}"); return None
    en = io.TextIOWrapper(z.open(f_en), encoding="utf-8", errors="replace"); ne = io.TextIOWrapper(z.open(f_ne), encoding="utf-8", errors="replace")
    sc = io.TextIOWrapper(z.open(f_sc), encoding="utf-8", errors="replace") if f_sc else None
    out = []
    for a, b in zip(en, ne):
        s = 0.0
        if sc is not None:
            try:
                s = float(sc.readline().split()[0])
            except Exception:
                s = 0.0
        out.append((s, a, b))
    return out

if not (os.path.exists(f"{NEW}/train.jsonl") and os.path.exists(f"{NEW}/val.jsonl")):
    say("1. new Nepali data (NLLB mined English-Nepali pairs)")
    def cleaned(raw):
        raw.sort(key=lambda r: -r[0])                                # best-scoring pairs first
        rows, seen = [], set()
        for s, en, ne in raw:
            en, ne = norm(en), norm(ne)
            if not (3 <= len(en) <= 250 and 3 <= len(ne) <= 250) or not (0.33 <= len(ne) / len(en) <= 3.0):
                continue
            if not DEVA.search(ne) or not LAT.search(en) or DEVA.search(en) or en == ne or (en, ne) in seen or en in seen:
                continue
            seen.add((en, ne)); seen.add(en); rows.append((s, en, ne))
            if len(rows) >= N_TRAIN + N_VAL:
                break
        return rows
    rows, src = [], None
    for name, fn in (("AllenAI", rows_allenai), ("OPUS", rows_opus)):
        try:
            raw = fn()
        except Exception as e:
            say(f"    {name}: {type(e).__name__}: {str(e)[:150]}"); raw = None
        if not raw:
            continue
        say(f"  {name}: {len(raw):,} pairs before cleaning; pairs with a score: {sum(1 for r in raw if r[0] > 0):,}")
        got = cleaned(raw); del raw
        say(f"  {name}: clean pairs kept: {len(got):,}" + (f" (scores from {got[0][0]:.3f} down to {got[-1][0]:.3f})" if got and got[0][0] > 0 else ""))
        if len(got) > len(rows):
            rows, src = got, name
        if len(rows) >= args.min_pairs:
            break
    if len(rows) < args.min_pairs:
        say(f"STOP: no source gave {args.min_pairs:,} clean pairs (best: {len(rows):,}). Nothing was changed; the runs go on as they are. Send these lines to Claude."); sys.exit(1)
    for k in (0, len(rows) // 2, len(rows) - 1):
        say(f"    example (score {rows[k][0]:.3f}): {rows[k][1][:90]}  |||  {rows[k][2][:90]}")
    pairs = [(en, ne) for _, en, ne in rows]; random.Random(0).shuffle(pairs)
    os.makedirs(NEW, exist_ok=True)
    for name, part in (("val", pairs[:N_VAL]), ("train", pairs[N_VAL:])):
        with open(f"{NEW}/{name}.jsonl.part", "w", encoding="utf-8") as f:
            for en, ne in part:
                f.write(json.dumps({"en": en, "tgt": ne}, ensure_ascii=False) + "\n")
        os.replace(f"{NEW}/{name}.jsonl.part", f"{NEW}/{name}.jsonl")
        say(f"  wrote {NEW}/{name}.jsonl {len(part):,}")
    with open(f"{NEW}/SOURCE.txt", "w") as f:
        f.write(f"NLLB mined English-Nepali pairs ({src}), best-scoring first, cleaned by fix_nepali_v19.py, {time.strftime('%Y-%m-%d')}\n")
else:
    say(f"1. {NEW}/ is already there: used as it is")
n_new = sum(1 for _ in open(f"{NEW}/train.jsonl", encoding="utf-8"))
if n_new < args.min_pairs:
    say(f"STOP: {NEW}/train.jsonl has only {n_new:,} pairs. Nothing was changed."); sys.exit(1)
if args.data_only:
    say(f"DATA OK: {n_new:,} training pairs in {NEW}/. Nothing that runs was touched."); sys.exit(0)

# ---------------------------------------------------------------- 2. swap + restart only the hi_same runs
say("2. restarting the Hindi, Marathi, Nepali runs on the new data")
import v14_hf as HF
RUNS = [CFG.run_name("hi_same", s) for s in CFG.SEEDS]
out = subprocess.run(["pgrep", "-f", "train_v14.py --family hi_same"], capture_output=True, text=True).stdout.split()
pids = [int(p) for p in out if p.isdigit() and int(p) != os.getpid()]
say(f"  running hi_same training processes: {pids if pids else 'none right now'}")
for p in pids:                                                        # pause first: no new checkpoint and no upload while we delete
    try:
        os.kill(p, signal.SIGSTOP)
    except ProcessLookupError:
        pass
time.sleep(3)
if os.path.isdir("data/en-ne") and not os.path.isdir("data/en-ne_opus100"):
    os.rename("data/en-ne", "data/en-ne_opus100")
elif os.path.isdir("data/en-ne"):
    shutil.rmtree("data/en-ne")
os.rename(NEW, "data/en-ne")
say(f"  data/en-ne is now the new data ({n_new:,} training pairs); the old one is kept in data/en-ne_opus100")
for run in RUNS:
    shutil.rmtree(os.path.join("runs", run), ignore_errors=True)
    try:
        if HF.remote_ckpts(run):
            HF.api().delete_folder(run, repo_id=HF.ckpt_repo(), repo_type="model", commit_message=f"{run}: trained on the old Nepali data, restarted")
            say(f"  {run}: checkpoints deleted here and on Hugging Face")
        else:
            say(f"  {run}: nothing on Hugging Face; local files deleted")
    except Exception as e:
        say(f"  PROBLEM: {run} could not be deleted on Hugging Face ({type(e).__name__}: {str(e)[:120]}). The processes stay paused. Send this to Claude.")
        say(f"  (to let them continue as before:  kill -CONT {' '.join(map(str, pids))} )"); sys.exit(1)
left = [run for run in RUNS if HF.remote_ckpts(run)]
if left:
    say(f"  PROBLEM: still on Hugging Face: {left}. The processes stay paused. Send this to Claude."); sys.exit(1)
for p in pids:
    try:
        os.kill(p, signal.SIGKILL)
    except ProcessLookupError:
        pass
say("  the old processes are stopped. The scheduler starts these runs again from phase 0 by itself (look for 'FAILED training v19_hi_same_...; it will be started again' in logs/run_v19.log: that line is expected).")
try:
    for name in ("train", "val"):
        HF.api().upload_file(path_or_fileobj=f"data/en-ne/{name}.jsonl", path_in_repo=f"en-ne/{name}.jsonl",
                             repo_id=HF.api().whoami()["name"] + "/cml-lang-self-data", repo_type="dataset")
    say("  the new Nepali data is saved to the HF data repo (replaces the old en-ne there)")
except Exception as e:
    say(f"  (the new Nepali data was not saved to the HF data repo: {type(e).__name__}: {str(e)[:120]}; it stays on this machine)")
shutil.rmtree(TMP, ignore_errors=True)
say("DONE")
