"""v19_config.py: WHAT the relatedness campaign runs. The one place to change it. No torch imports.

Question: does the importance of the self grow as the languages of a run get less related?
Two ladders, from "one language" to "three unrelated languages". Every continual run trains 3 languages in rotation, and every
run of a ladder starts with the same language (Hindi or Spanish), so the first language is never the thing that changes.

  Hindi ladder     hi_only     Hindi
                   hi_same     Hindi, Marathi, Nepali       related, the SAME script (Devanagari)
                   hi_indic    Hindi, Gujarati, Punjabi     related, three different scripts
                   hi_distant  Hindi, Chinese, Arabic       unrelated
  Romance ladder   es_only     Spanish
                   es_close    Spanish, Portuguese, Italian     close Romance languages
                   es_romance  Spanish, French, Romanian        Romance, further apart
                   es_europe   Spanish, German, Russian         same big family (Indo-European), different branches
                   es_distant  Spanish, Chinese, Arabic         unrelated

Everything is trained from scratch with ONE shared tokenizer (tokenizer_v19, made by prep_v19.py), the same model and the same
training recipe as before (common_v8.train_run). Unseen-language tests use four held-out languages of four different families.
"""
import os

REPO = os.path.dirname(os.path.abspath(__file__))
OUTROOT = "v19"                                   # results go to analysis/v19/
TOKENIZER = "tokenizer_v19"

NAMES = {"hi": "Hindi", "mr": "Marathi", "ne": "Nepali", "gu": "Gujarati", "pa": "Punjabi", "zh": "Chinese", "ar": "Arabic",
         "es": "Spanish", "pt": "Portuguese", "it": "Italian", "fr": "French", "ro": "Romanian", "de": "German", "ru": "Russian",
         "id": "Indonesian", "tr": "Turkish", "fi": "Finnish", "ko": "Korean"}

def _fam(ladder, rung, order, what):
    order = tuple(order)
    return dict(ladder=ladder, rung=rung, order=order, langset="v19:" + ",".join(order), mode="continual" if len(order) > 1 else f"only_{order[0]}",
                only="", what=what, label=", ".join(NAMES[l] for l in order))

FAMILIES = {
    "hi_only": _fam("hindi", 0, ["hi"], "one language"),
    "hi_same": _fam("hindi", 1, ["hi", "mr", "ne"], "related, same script"),
    "hi_indic": _fam("hindi", 2, ["hi", "gu", "pa"], "related, different scripts"),
    "hi_distant": _fam("hindi", 3, ["hi", "zh", "ar"], "unrelated"),
    "es_only": _fam("romance", 0, ["es"], "one language"),
    "es_close": _fam("romance", 1, ["es", "pt", "it"], "close Romance"),
    "es_romance": _fam("romance", 2, ["es", "fr", "ro"], "Romance, further apart"),
    "es_europe": _fam("romance", 3, ["es", "de", "ru"], "Indo-European, different branches"),
    "es_distant": _fam("romance", 4, ["es", "zh", "ar"], "unrelated"),
}
FAMILY_ORDER = list(FAMILIES)
SEEDS = [1, 2, 3]
N_PHASES = 30                                     # 10 cycles of 3 languages. To extend finished runs later: start again with --n_phases 60 (or 90);
                                                  # training resumes after phase 30 (also on a new machine, from HF) and finished tests are skipped.
OLD_RUNS = []                                     # nothing old is comparable: new tokenizer

def run_name(family, seed):
    return f"v19_{family}_s{seed}"

def trained_lang(family, phase):
    o = FAMILIES[family]["order"]
    return o[(phase - 1) % len(o)]

def models(seeds=None, families=None, include_old=True):
    seeds = SEEDS if seeds is None else seeds
    families = list(FAMILIES) if families is None else families
    return [dict(family=f, tag=f"s{s}", label=f"{f}_s{s}", run=run_name(f, s), seed=s, new=True) for f in families for s in seeds]

def all_langs(families=None):
    out = []
    for f in (FAMILIES if families is None else families):
        out += [l for l in FAMILIES[f]["order"] if l not in out]
    return out

# ---------------------------------------------------------------- held-out languages (never trained by any run; in the tokenizer's text)
HELDOUTS = {"indonesian": "id", "turkish": "tr", "finnish": "fi", "korean": "ko"}     # data/newtask/<name>/
HELDOUT = "indonesian"                            # (kept for code that expects one name)

# ---------------------------------------------------------------- analysis (core_v11.py, tau 0.2, FLORES dev)
SIZE_PHASES = list(range(0, N_PHASES + 1))
PERSIST_FROM = list(range(3, N_PHASES))
HEADLINE_FROM = list(range(6, N_PHASES))
LESION_PHASES = list(range(4, N_PHASES + 1))      # lesion without training: every checkpoint from phase 4 on
RETRAIN_EVERY = 2                                 # lesion, then the next language: every 2nd checkpoint (4, 6, 8, ...)
HELDOUT_EVERY = 4                                 # lesion, then each held-out language: every 4th checkpoint (4, 8, 12, ...): with 3 languages
                                                  # per cycle this still lands on every language in turn

PLASTICITY_TOL = 0.03
def plasticity_onset(rows, tol=None):
    """same rule as the pilot: the language just trained is more than tol above its best validation loss at two visits in a row"""
    tol = PLASTICITY_TOL if tol is None else tol
    visits = {}
    for r in sorted({r["phase"]: r for r in rows}.values(), key=lambda r: r["phase"]):
        v = (r.get("val_masked") or {}).get(r.get("lang"))
        if r["phase"] == 0 or v is None:
            continue
        if r.get("reason") == "failed":
            return r["phase"]
        visits.setdefault(r["lang"], []).append((r["phase"], v))
    onset = None
    for seq in visits.values():
        best, first_bad = float("inf"), None
        for ph, v in seq:
            bad = v > best * (1 + tol)
            if bad and first_bad is not None:
                onset = first_bad if onset is None else min(onset, first_bad)
                break
            first_bad = ph if bad else None
            best = min(best, v)
    return onset

TAU = 0.2
EXTRA_TAUS = "0.15,0.25,0.30"
CAL_TAU = {}
def cal_spec(langset):
    return ""                                     # no null-calibrated thresholds for the new tokenizer (yet)

# The SAME lesion in every kind of run (the x axis is relatedness, so nothing else may differ):
FIXED_N = 640                                     # neurons per layer (a quarter of a layer), self against the same number of task neurons
LESION_MODE = "shuffle"                           # each neuron's weights put in a random order: same numbers, same statistics, knowledge destroyed
STATIC_MODES = "lesion,shuffle"                   # without training both kinds are measured (it costs almost nothing)
STATIC_DRAWS = "0,1"
TRAIN_CONDS = "none,self@1.0,task@1.0"            # with --fixed_n: dose 1.0 = FIXED_N neurons
TRAIN_SEEDS = "0"
TRAIN_STEPS = 1000
HELDOUT_STEPS = 1500
HELDOUT_LR = "1e-4"
HELDOUT_REACH = 300

# ---------------------------------------------------------------- memory per job (GB), as in the pilot (the vocabulary size is the same: 32,000)
NEED_GB = {"train": float(os.environ.get("V14_TRAIN_GB", 22.5)), "retrain": float(os.environ.get("V14_RETRAIN_GB", 13.0)),
           "light": float(os.environ.get("V14_LIGHT_GB", 6.0))}
NEED_RAM = {"train": 14.0, "train_hi": 7.5, "retrain": 6.0, "light": 4.0, "tiny": 4.0}
