"""Span-level metrics. Everything is computed from per-document count arrays (D, L, 4) so the
paired bootstrap over documents can recompute any statistic without re-running models.
Count columns: [tp on the prediction side, tp on the gold side, n_pred, n_gold]."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .labels import ROLES, ROLE_IDX, spans_from_tags

MODES = ("exact", "relaxed", "doc")
L = len(ROLES)


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def doc_counts(tokens, gold_tags, pred_tags):
    g, p = spans_from_tags(gold_tags), spans_from_tags(pred_tags)
    out = {m: np.zeros((L, 4)) for m in MODES}
    for role in ROLES:
        i = ROLE_IDX[role]
        gr, pr = [s for s in g if s[2] == role], [s for s in p if s[2] == role]
        tp = len(set(gr) & set(pr))
        out["exact"][i] = [tp, tp, len(pr), len(gr)]
        out["relaxed"][i] = [sum(any(_overlap(x, y) for y in gr) for x in pr),
                             sum(any(_overlap(x, y) for y in pr) for x in gr), len(pr), len(gr)]
        gs = {_norm(" ".join(tokens[s:e])) for s, e, _ in gr}
        ps = {_norm(" ".join(tokens[s:e])) for s, e, _ in pr}
        tpd = len(gs & ps)
        out["doc"][i] = [tpd, tpd, len(ps), len(gs)]
    return out


def corpus_counts(docs, pred_tags_list):
    """-> {mode: ndarray (D, L, 4)} aligned with `docs` order."""
    per = [doc_counts(d["tokens"], d["tags"], pt) for d, pt in zip(docs, pred_tags_list)]
    return {m: np.stack([x[m] for x in per]) for m in MODES}


def prf(sums):
    """sums (..., L, 4) already summed over documents -> dict of arrays."""
    tpp, tpr, npred, ngold = (sums[..., i] for i in range(4))
    P = np.divide(tpp, npred, out=np.zeros_like(tpp, dtype=float), where=npred > 0)
    R = np.divide(tpr, ngold, out=np.zeros_like(tpr, dtype=float), where=ngold > 0)
    F = np.divide(2 * P * R, P + R, out=np.zeros_like(P), where=(P + R) > 0)
    return P, R, F, ngold


def statistic(sums, stat="micro_f1"):
    """Vectorised over leading dims. stat: micro_f1|macro_f1|micro_p|micro_r|macro_p|macro_r|f1:ROLE"""
    if stat.startswith("f1:"):
        return prf(sums)[2][..., ROLE_IDX[stat[3:]]]
    P, R, F, ng = prf(sums)
    if stat.startswith("micro"):
        tot = sums.sum(axis=-2)
        Pm, Rm, Fm, _ = prf(tot[..., None, :])
        return {"micro_f1": Fm, "micro_p": Pm, "micro_r": Rm}[stat][..., 0]
    mask = ng > 0
    pick = {"macro_f1": F, "macro_p": P, "macro_r": R}[stat]
    return (pick * mask).sum(-1) / np.maximum(mask.sum(-1), 1)


def summarize(counts_mode):
    """counts_mode (D, L, 4) -> flat dict with micro/macro and per-label F1/P/R (in percent)."""
    s = counts_mode.sum(0)
    P, R, F, ng = prf(s)
    d = {k: 100 * float(statistic(s, k)) for k in ("micro_f1", "macro_f1", "micro_p", "micro_r")}
    for r in ROLES:
        i = ROLE_IDX[r]
        d[f"f1:{r}"], d[f"p:{r}"], d[f"r:{r}"], d[f"n_gold:{r}"] = 100 * F[i], 100 * P[i], 100 * R[i], int(ng[i])
    return d


# ------------------------------------------------------------------ error analysis
ERR_KEYS = ["correct", "typing", "boundary", "boundary+typing", "missed", "spurious"]


def error_breakdown(gold_tags, pred_tags):
    """Per gold span: correct / typing (same bounds, wrong role) / boundary (same role, overlapping, other bounds)
    / boundary+typing / missed. Plus predicted spans that touch no gold span = spurious."""
    g, p = spans_from_tags(gold_tags), spans_from_tags(pred_tags)
    c = Counter()
    for x in g:
        if x in p:
            c["correct"] += 1; continue
        if any(y[:2] == x[:2] for y in p):
            c["typing"] += 1; continue
        ov = [y for y in p if _overlap(x, y)]
        if any(y[2] == x[2] for y in ov):
            c["boundary"] += 1
        elif ov:
            c["boundary+typing"] += 1
        else:
            c["missed"] += 1
    c["spurious"] += sum(not any(_overlap(y, x) for x in g) for y in p)
    return c


def corpus_errors(docs, pred_tags_list):
    tot = Counter()
    for d, pt in zip(docs, pred_tags_list):
        tot += error_breakdown(d["tags"], pt)
    return {k: tot.get(k, 0) for k in ERR_KEYS}


def entity_confusion(docs, pred_tags_list):
    """Rows = gold role (+ 'NONE' for spurious predictions), cols = predicted role (+ 'NONE' for missed).
    Each gold span is matched to the predicted span sharing most tokens."""
    names = ROLES + ["NONE"]
    M = np.zeros((L + 1, L + 1), dtype=int)
    for d, pt in zip(docs, pred_tags_list):
        g, p = spans_from_tags(d["tags"]), spans_from_tags(pt)
        used = set()
        for x in g:
            best, bo = None, 0
            for j, y in enumerate(p):
                o = min(x[1], y[1]) - max(x[0], y[0])
                if o > bo:
                    best, bo = j, o
            if best is None:
                M[ROLE_IDX[x[2]], L] += 1
            else:
                used.add(best); M[ROLE_IDX[x[2]], ROLE_IDX[p[best][2]]] += 1
        for j, y in enumerate(p):
            if j not in used and not any(_overlap(y, x) for x in g):
                M[L, ROLE_IDX[y[2]]] += 1
    return M, names
