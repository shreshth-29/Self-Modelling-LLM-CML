"""prep_v19.py: data and the ONE shared tokenizer of the relatedness campaign (v19_config.py). Run from the repo root; skips what exists.

  python -u prep_v19.py            everything            python -u prep_v19.py --check     only say what is missing

1. Training data  data/en-<lang>/{train,val}.jsonl   ({"en", "tgt"} lines), for every language of every run:
     hi, zh, ar            the files of the earlier runs (from the private HF data repo; never rebuilt here)
     mr, gu, pa            ai4bharat/samanantar   (only if the data repo does not have them)
     ne                    Helsinki-NLP/opus-100 en-ne   (only if the data repo does not have it; about 400,000 pairs exist)
     es pt it fr ro de ru  Helsinki-NLP/opus-100 (1,000,000 pairs each before cleaning)
   Cleaning as always: NFC, 3 to 250 characters, length ratio 0.33 to 3, the target has letters of its own script, target differs
   from the English, no duplicates. 2,000 pairs for validation, at most 993,016 for training (the size of the Hindi data).
2. Held-out languages  data/newtask/<name>/{train,val,test}.jsonl  ({"src", "tgt"}): Indonesian, Turkish, Finnish, Korean
     (opus-100; 300,000 training pairs, 1,000 validation; test = 200 FLORES+ devtest sentences)
3. FLORES+ dev and devtest for every language.
4. tokenizer_v19/spm.model: unigram, 32,000 pieces (the same size and recipe as before, so the model and its memory use do not change),
     trained on the same amount of text from every language: English + the 14 trained languages + the 4 held-out languages,
     with a tag <2xx> for each of the 14 trained languages. It is made ONCE. After that it is locked: its piece list (spm.vocab) is in git,
     the model file is put into git and into the HF data repo, and every later machine must download it, never retrain it.
5. analysis/v19/token_overlap.csv: how much each pair of languages shares at the level the model sees (pieces), from the validation data.
"""
import os, sys, json, re, random, unicodedata, itertools, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); args = ap.parse_args()
import v19_config as CFG
os.chdir(CFG.REPO)
try:
    import datasets                                             # needed for the downloads
except ImportError:
    import subprocess as _sp
    _sp.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)

N_TRAIN, N_VAL = 993_016, 2000
TRAINED = CFG.all_langs()                                       # 14 languages, fixed order
HELD = dict(CFG.HELDOUTS)                                       # name -> code
FLORES = {"en": "eng_Latn", "hi": "hin_Deva", "zh": "cmn_Hans", "ar": "arb_Arab", "mr": "mar_Deva", "ne": "npi_Deva", "gu": "guj_Gujr", "pa": "pan_Guru",
          "es": "spa_Latn", "pt": "por_Latn", "it": "ita_Latn", "fr": "fra_Latn", "ro": "ron_Latn", "de": "deu_Latn", "ru": "rus_Cyrl",
          "id": "ind_Latn", "tr": "tur_Latn", "fi": "fin_Latn", "ko": "kor_Hang"}
LATIN = re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]")
SCRIPT_RE = {"hi": re.compile(r"[ऀ-ॿ]"), "mr": re.compile(r"[ऀ-ॿ]"), "ne": re.compile(r"[ऀ-ॿ]"),
             "gu": re.compile(r"[઀-૿]"), "pa": re.compile(r"[਀-੿]"), "ru": re.compile(r"[Ѐ-ӿ]"),
             "ko": re.compile(r"[가-힯]"), **{l: LATIN for l in ["es", "pt", "it", "fr", "ro", "de", "id", "tr", "fi"]}}
OPUS = ["es", "pt", "it", "fr", "ro", "de", "ru", "ne"]; SAMANANTAR = ["mr", "gu", "pa"]; EARLIER = ["hi", "zh", "ar"]
norm = lambda x: unicodedata.normalize("NFC", x or "").strip()

def say(*a):
    print(*a, flush=True)

def clean(pairs, lang):
    out, seen = [], set()
    for en, tgt in pairs:
        en, tgt = norm(en), norm(tgt)
        if not (3 <= len(en) <= 250 and 3 <= len(tgt) <= 250) or not (0.33 <= len(tgt) / len(en) <= 3.0):
            continue
        if not SCRIPT_RE[lang].search(tgt) or en == tgt or (en, tgt) in seen:
            continue
        seen.add((en, tgt)); out.append((en, tgt))
    return out

def write(path, rows, keys=("en", "tgt")):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        for a, b in rows:
            f.write(json.dumps({keys[0]: a, keys[1]: b}, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)
    say("  wrote", path, f"{len(rows):,}")

def opus(lang, split="train"):
    from datasets import load_dataset
    cfg = "-".join(sorted(["en", lang]))
    ds = load_dataset("Helsinki-NLP/opus-100", cfg, split=split)
    return ((r["translation"]["en"], r["translation"][lang]) for r in ds)

def have_train(l):
    return all(os.path.exists(f"data/en-{l}/{s}.jsonl") for s in ("train", "val"))

def have_held(name):
    return all(os.path.exists(f"data/newtask/{name}/{s}.jsonl") for s in ("train", "val", "test"))

def flores_file(l, split):
    return f"data/flores/{split}.{l}.jsonl"

def missing():
    m = [f"data/en-{l}/train.jsonl" for l in TRAINED if not have_train(l)]
    m += [f"data/newtask/{n}/" for n in HELD if not have_held(n)]
    m += [flores_file(l, s) for l in ["en"] + TRAINED for s in ("dev", "devtest") if not os.path.exists(flores_file(l, s))]
    if not os.path.exists(f"{CFG.TOKENIZER}/spm.model"):
        m.append(f"{CFG.TOKENIZER}/spm.model")
    return m

if args.check:
    m = missing(); say("missing:" if m else "nothing is missing"); [say("  ", x) for x in m]; sys.exit(1 if m else 0)

# ---------------------------------------------------------------- 0. what the private HF data repo already has
def hf_user_repo():
    from huggingface_hub import HfApi
    api = HfApi(); return api, api.whoami()["name"] + "/cml-lang-self-data"

try:
    from huggingface_hub import snapshot_download
    api, DATA_REPO = hf_user_repo()
    pats = [f"en-{l}/*" for l in TRAINED if not have_train(l)] + [f"newtask/{n}/*" for n in HELD if not have_held(n)]
    if not os.path.exists(f"{CFG.TOKENIZER}/spm.model"):
        pats.append(f"{CFG.TOKENIZER}/*")
    if pats:
        say("looking in the HF data repo for:", ", ".join(pats))
        snapshot_download(DATA_REPO, repo_type="dataset", local_dir="data", allow_patterns=pats)
    if not os.path.exists(f"{CFG.TOKENIZER}/spm.model") and os.path.exists(f"data/{CFG.TOKENIZER}/spm.model"):
        import shutil
        os.makedirs(CFG.TOKENIZER, exist_ok=True); shutil.copyfile(f"data/{CFG.TOKENIZER}/spm.model", f"{CFG.TOKENIZER}/spm.model")
        say(f"{CFG.TOKENIZER}/spm.model came from the HF data repo (the locked tokenizer of this campaign)")
except Exception as e:
    api, DATA_REPO = None, None
    say(f"(HF data repo not used: {type(e).__name__}: {str(e)[:150]})")

made = []                                                         # files made here: uploaded to the data repo at the end
# ---------------------------------------------------------------- 1. training data
for l in EARLIER:
    if not have_train(l):
        say(f"STOP: data/en-{l}/ is missing and is not in the HF data repo. It is the data of the earlier runs and is not rebuilt here."); sys.exit(1)
for l in OPUS + SAMANANTAR:
    if l not in TRAINED or have_train(l):
        continue
    say(f"building en-{l} ({CFG.NAMES[l]})")
    if l in SAMANANTAR:
        from datasets import load_dataset
        ds = load_dataset("ai4bharat/samanantar", l, split="train")
        rows = clean(((r["src"], r["tgt"]) for r in ds), l); del ds
    else:
        rows = clean(opus(l), l)
    random.Random(0).shuffle(rows)
    say(f"  {l}: {len(rows):,} clean pairs")
    if len(rows) < 200_000:
        say(f"STOP: {l} has only {len(rows):,} clean pairs."); sys.exit(1)
    write(f"data/en-{l}/val.jsonl", rows[:N_VAL]); write(f"data/en-{l}/train.jsonl", rows[N_VAL:N_VAL + N_TRAIN])
    made += [f"en-{l}/val.jsonl", f"en-{l}/train.jsonl"]; del rows

# ---------------------------------------------------------------- 3. FLORES+ (before the held-out data: its test set is FLORES)
def flores(l, split):
    p = flores_file(l, split)
    if not os.path.exists(p):
        from datasets import load_dataset
        ds = load_dataset("openlanguagedata/flores_plus", FLORES[l], split=split)
        os.makedirs("data/flores", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for t in ds["text"]:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        say("  wrote", p, len(ds))
    with open(p, encoding="utf-8") as f:
        return [json.loads(x)["text"] for x in f]
for l in ["en"] + TRAINED:
    for split in ("dev", "devtest"):
        flores(l, split)

# ---------------------------------------------------------------- 2. held-out languages
for name, l in HELD.items():
    if have_held(name):
        continue
    say(f"building the held-out language {name}")
    rows = clean(opus(l), l); random.Random(0).shuffle(rows)
    say(f"  {name}: {len(rows):,} clean pairs")
    if len(rows) < 301_000:
        say(f"STOP: {name} has only {len(rows):,} clean pairs, 301,000 are needed."); sys.exit(1)
    d = f"data/newtask/{name}"
    write(f"{d}/val.jsonl", rows[:1000], ("src", "tgt")); write(f"{d}/train.jsonl", rows[1000:301_000], ("src", "tgt"))
    write(f"{d}/test.jsonl", list(zip(flores("en", "devtest")[:200], flores(l, "devtest")[:200])), ("src", "tgt"))
    made += [f"newtask/{name}/{s}.jsonl" for s in ("train", "val", "test")]; del rows

# ---------------------------------------------------------------- 4. the tokenizer (made once, then locked)
import sentencepiece as spm
def field(path, k, budget):
    out, total = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)[k]
            out.append(t); total += len(t)
            if total >= budget:
                break
    return out

TOK = f"{CFG.TOKENIZER}/spm.model"
if not os.path.exists(TOK):
    say(f"training {TOK} (once; about 15 to 30 minutes)")
    PER = 6_000_000                                               # characters of text per language
    text = {}
    for l in TRAINED:
        text[l] = field(f"data/en-{l}/train.jsonl", "tgt", PER)
    for name, l in HELD.items():
        text[l] = field(f"data/newtask/{name}/train.jsonl", "tgt", PER)
    en = []
    for l in TRAINED:                                              # English: the same total, a slice from every corpus
        en += field(f"data/en-{l}/train.jsonl", "en", PER // len(TRAINED))
    text["en"] = en
    lines = []
    for l, t in text.items():
        say(f"  tokenizer text {l}: {len(t):,} lines, {sum(map(len, t)):,} characters"); lines += t
    random.Random(42).shuffle(lines)
    os.makedirs(CFG.TOKENIZER, exist_ok=True)
    with open("data/tok_train_v19.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(x.replace("\n", " ") for x in lines) + "\n")
    del lines, text, en
    spm.SentencePieceTrainer.train(
        input="data/tok_train_v19.txt", model_prefix=f"{CFG.TOKENIZER}/spm_new", model_type="unigram",
        vocab_size=32000, character_coverage=0.9995, byte_fallback=True, normalization_rule_name="identity",
        user_defined_symbols=[f"<2{l}>" for l in TRAINED], pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        input_sentence_size=6_000_000, shuffle_input_sentence=True, max_sentence_length=4096, num_threads=min(64, os.cpu_count() or 8))
    os.replace(f"{CFG.TOKENIZER}/spm_new.model", TOK); os.replace(f"{CFG.TOKENIZER}/spm_new.vocab", f"{CFG.TOKENIZER}/spm.vocab")
    os.remove("data/tok_train_v19.txt")
    made.append("TOKENIZER")
sp = spm.SentencePieceProcessor(model_file=TOK)
pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
if os.path.exists(f"{CFG.TOKENIZER}/spm.vocab"):
    ref = [line.rstrip("\n").split("\t")[0] for line in open(f"{CFG.TOKENIZER}/spm.vocab", encoding="utf-8")]
    if ref != pieces:
        say(f"STOP: {TOK} is NOT the locked tokenizer of this campaign (its pieces differ from {CFG.TOKENIZER}/spm.vocab in git). "
            f"Delete {TOK} and run again: the right one is downloaded."); sys.exit(1)
else:
    with open(f"{CFG.TOKENIZER}/spm.vocab", "w", encoding="utf-8") as f:
        f.write("\n".join(f"{p}\t0" for p in pieces) + "\n")
bad = [l for l in TRAINED if sp.piece_to_id(f"<2{l}>") in (1, -1)]
if bad or sp.get_piece_size() != 32000:
    say(f"STOP: the tokenizer is not as expected (size {sp.get_piece_size()}, languages without a tag: {bad})."); sys.exit(1)

# ---------------------------------------------------------------- 5. how the tokenizer treats each language + how much the languages share
import math, collections
os.makedirs(f"analysis/{CFG.OUTROOT}", exist_ok=True)
dist, rows = {}, []
for l in TRAINED + list(HELD.values()):
    name = next((n for n, c in HELD.items() if c == l), None)
    path, key = (f"data/newtask/{name}/val.jsonl", "tgt") if name else (f"data/en-{l}/val.jsonl", "tgt")
    sents = [json.loads(x)[key] for _, x in zip(range(1000), open(path, encoding="utf-8"))]
    ids = sp.encode(sents); c = collections.Counter(i for s in ids for i in s)
    tot = sum(c.values()); dist[l] = {i: n / tot for i, n in c.items()}
    words = sum(len(s.split()) for s in sents); chars = sum(len(s) for s in sents)
    unk = sum(n for i, n in c.items() if sp.is_byte(i) or i == 1) / tot
    rows.append((l, tot / max(words, 1), chars / tot, 100 * unk))
say("tokenizer check (1,000 validation sentences per language): pieces per word | characters per piece | % byte or unknown pieces")
for l, a, b, u in rows:
    say(f"  {l} {CFG.NAMES[l]:<11} {a:5.2f} | {b:4.2f} | {u:5.2f}%")
with open(f"analysis/{CFG.OUTROOT}/tokenizer_check.csv", "w") as f:
    f.write("lang,name,pieces_per_word,chars_per_piece,pct_byte_or_unknown\n" + "".join(f"{l},{CFG.NAMES[l]},{a:.3f},{b:.3f},{u:.3f}\n" for l, a, b, u in rows))
def jsd(p, q):
    out = 0.0
    for i in set(p) | set(q):
        a, b = p.get(i, 0.0), q.get(i, 0.0); m = (a + b) / 2
        out += (a * math.log2(a / m) if a else 0) / 2 + (b * math.log2(b / m) if b else 0) / 2
    return out
with open(f"analysis/{CFG.OUTROOT}/token_overlap.csv", "w") as f:
    f.write("lang_a,lang_b,token_distance,shared_piece_share\n")            # token_distance = Jensen-Shannon divergence of the piece frequencies (0 = same, 1 = nothing shared)
    for a, b in itertools.combinations(TRAINED + list(HELD.values()), 2):
        shared = sum(min(dist[a].get(i, 0), dist[b].get(i, 0)) for i in dist[a])
        f.write(f"{a},{b},{jsd(dist[a], dist[b]):.4f},{shared:.4f}\n")
say(f"wrote analysis/{CFG.OUTROOT}/token_overlap.csv and tokenizer_check.csv")

# ---------------------------------------------------------------- 6. keep what was made: the tokenizer in git + HF, the new data in the HF data repo
import subprocess
subprocess.run(["git", "add", "-f", f"{CFG.TOKENIZER}/spm.model", f"{CFG.TOKENIZER}/spm.vocab"])
if api is not None and made:
    for item in made:
        src, dst = (TOK, f"{CFG.TOKENIZER}/spm.model") if item == "TOKENIZER" else (f"data/{item}", item)
        try:
            api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=DATA_REPO, repo_type="dataset")
            say(f"  saved to the HF data repo: {dst}")
        except Exception as e:
            say(f"  (not saved to the HF data repo: {dst}: {type(e).__name__}: {str(e)[:120]}; it stays on this machine" + ("; the tokenizer is also in git)" if item == "TOKENIZER" else ")"))
m = missing()
if m:
    say("STOP: still missing:"); [say("  ", x) for x in m]; sys.exit(1)
say("PREP OK: data, held-out languages, FLORES and the tokenizer are here")
