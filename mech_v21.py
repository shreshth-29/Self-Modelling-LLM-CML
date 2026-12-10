"""mech_v21.py: per-neuron statistics for the 'what does the core do' checks. Pure functions on tensors (no model, no files),
so they can be tested on made-up data. Used by core_v11.py --part mech.

  token_stats     how much of a neuron's activity is explained by WHICH token it sees (eta squared, token types seen >= 5 times),
                  and its correlation with how frequent that token is (log count in the probe set)
  sentence_stats  decoder: does the neuron respond to the same SENTENCES whatever the target language is?
                  xling = correlation of its per-sentence average between two target languages (average of the language pairs)
                  rel   = the same correlation inside one language between two halves of the tokens (how reliable the per-sentence average is)
  dla_stats       decoder: what the neuron's outgoing weights push in the output vocabulary directly (through the final layer norm scale)
"""
import torch

def center_by_group(X, g):
    """subtract each group's mean (decoder: the target language) in place; returns X"""
    for v in g.unique():
        m = g == v
        X[m] -= X[m].mean(0, keepdim=True)
    return X

def token_stats(X, tok, min_count=5):
    """X [N, n] activity (already centered per language for the decoder), tok [N] token id at each row -> eta2 [n], r_logfreq [n], rows used"""
    uniq, inv, cnt = torch.unique(tok, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= min_count
    X, inv = X[keep], inv[keep]
    if X.shape[0] < 100:
        nan = torch.full((X.shape[1],), float("nan")); return nan, nan.clone(), int(X.shape[0])
    U = int(uniq.numel())
    sums = torch.zeros(U, X.shape[1], device=X.device, dtype=X.dtype).index_add_(0, inv, X)
    c = torch.zeros(U, device=X.device, dtype=X.dtype).index_add_(0, inv, torch.ones_like(inv, dtype=X.dtype))
    means = sums / c.clamp(min=1)[:, None]
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0)
    ss_bet = (c[:, None] * (means - grand) ** 2).sum(0)
    eta2 = ss_bet / ss_tot.clamp(min=1e-12)
    f = torch.log(cnt[inv].to(X.dtype)); f = (f - f.mean()) / f.std(unbiased=False).clamp(min=1e-12)
    sd = X.std(0, unbiased=False)
    r = ((X - grand) * f[:, None]).mean(0) / sd.clamp(min=1e-12)
    dead = sd <= 1e-6
    eta2[dead] = float("nan"); r[dead] = float("nan")
    return eta2, r, int(X.shape[0])

def _sent_mean(X, sent, n_sent):
    s = torch.zeros(n_sent, X.shape[1], device=X.device, dtype=X.dtype).index_add_(0, sent, X)
    c = torch.zeros(n_sent, device=X.device, dtype=X.dtype).index_add_(0, sent, torch.ones_like(sent, dtype=X.dtype))
    return s / c.clamp(min=1)[:, None], c > 0

def _corr_cols(A, B, ok):
    A, B = A[ok], B[ok]
    A = A - A.mean(0); B = B - B.mean(0)
    den = A.norm(dim=0) * B.norm(dim=0)
    r = (A * B).sum(0) / den.clamp(min=1e-12)
    r[den <= 1e-10] = float("nan")
    return r

def sentence_stats(X, sent, lang, n_sent):
    """X [N, n] decoder activity, sent [N] sentence id (the same id = the same source sentence in every language), lang [N] language index
    -> xling [n] (nan with one language), rel [n]"""
    langs = [int(v) for v in lang.unique()]
    M, OK, rels = {}, {}, []
    for li in langs:
        m = lang == li
        Xl, sl = X[m], sent[m]
        M[li], OK[li] = _sent_mean(Xl, sl, n_sent)
        half = torch.arange(Xl.shape[0], device=X.device) % 2 == 0          # two halves of the tokens of the same sentences
        a, oa = _sent_mean(Xl[half], sl[half], n_sent); b, ob = _sent_mean(Xl[~half], sl[~half], n_sent)
        rels.append(_corr_cols(a, b, oa & ob))
    rel = torch.stack(rels).nanmean(0)
    if len(langs) < 2:
        return torch.full((X.shape[1],), float("nan")), rel
    pairs = [_corr_cols(M[a], M[b], OK[a] & OK[b]) for i, a in enumerate(langs) for b in langs[i + 1:]]
    return torch.stack(pairs).nanmean(0), rel

def dla_stats(Wout, E, ln_weight, classes, set_classes):
    """Wout [d, n] outgoing weights of the MLP neurons, E [V, d] output table, ln_weight [d] scale of the final layer norm,
    classes: list of V class names (script of each piece, or 'common'), set_classes: the scripts of the model's own languages
    -> dict of [n] tensors: std (size of the direct push), kurt (peaky = pushes a few tokens), one z-scored mean push per script, spec"""
    W = (Wout - Wout.mean(0, keepdim=True)) * ln_weight[:, None]
    D = E @ W                                                   # [V, n]
    mu, sd = D.mean(0, keepdim=True), D.std(0, unbiased=False, keepdim=True).clamp(min=1e-12)
    Z = (D - mu) / sd
    out = {"dla_std": sd[0].clone(), "dla_kurt": (Z ** 4).mean(0)}
    per = []
    for c in list(dict.fromkeys(set_classes)) + ["common"]:
        m = torch.tensor([x == c for x in classes], device=D.device)
        if int(m.sum()) >= 20:
            out[f"dla_{c}"] = Z[m].mean(0)
            if c != "common":
                per.append(out[f"dla_{c}"])
    if len(per) >= 2:
        P = torch.stack(per); out["dla_spec"] = P.max(0).values - P.min(0).values
    return out
