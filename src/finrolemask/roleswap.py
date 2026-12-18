"""Step 1 role-swap test: candidate mining, inline-markup (de)serialisation and scoring.

Markup:  [[BUYING|Alpha Corp]] acquired [[ACQUIRED|Beta Inc.]] ...   (plain text elsewhere)
Pair CSV columns: pair_id, kind (voice|name_swap), doc_id, sent_start, sent_end, original, variant
 - voice:     YOU write `variant` (active<->passive rewrite). Roles must stay attached to the same companies.
 - name_swap: pre-filled: the two company names exchanged, roles stay with the POSITIONS (context), not the names.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .labels import PARTY_ROLES, ROLES, spans_from_tags, tags_from_spans

_MK = re.compile(r"\[\[([A-Z_]+)\|([^\]]+)\]\]")
_PLAIN = re.compile(r"\w+(?:[-'’&.]\w+)*\.?(?=\s|$)|\w+(?:[-'’&.]\w+)*|[^\w\s]")


def to_markup(tokens, tags, start=0, end=None):
    end = len(tokens) if end is None else end
    spans = [s for s in spans_from_tags(tags) if s[0] >= start and s[1] <= end]
    out, i = [], start
    for s, e, role in sorted(spans):
        out.append(" ".join(tokens[i:s])); out.append(f"[[{role}|{' '.join(tokens[s:e])}]]"); i = e
    out.append(" ".join(tokens[i:end]))
    return re.sub(r"\s+", " ", " ".join(x for x in out if x)).strip()


def from_markup(text):
    """-> tokens, tags. Plain text is split into words/punctuation; marked spans are split on whitespace."""
    tokens, spans, pos = [], [], 0
    def plain(seg):
        return [t for t in re.findall(r"[^\s]+", seg) for t in _split_punct(t)]
    for m in _MK.finditer(text):
        tokens += plain(text[pos:m.start()])
        role = m.group(1)
        assert role in ROLES, f"unknown role {role}"
        words = m.group(2).split()
        spans.append((len(tokens), len(tokens) + len(words), role)); tokens += words; pos = m.end()
    tokens += plain(text[pos:])
    return tokens, tags_from_spans(len(tokens), spans)


def _split_punct(tok):
    pre = re.match(r"^[\(\[\"“‘]+", tok); post = re.search(r"[,;:\)\]\"”’!?]+$|(?<=\w)\.$", tok)
    a = pre.group() if pre else ""; b = post.group() if post else ""
    core = tok[len(a): len(tok) - len(b) if b else None]
    return list(a) + ([core] if core else []) + list(b)


def sentence_bounds(tokens):
    b, s = [], 0
    for i, t in enumerate(tokens):
        if t in {".", "!", "?"} or (t.endswith(".") and len(t) > 3 and t[:-1].islower()):
            b.append((s, i + 1)); s = i + 1
    if s < len(tokens):
        b.append((s, len(tokens)))
    return b


def mine_candidates(docs, max_len=70, per_doc=2, limit=400):
    """Sentences with >=2 party spans of DIFFERENT roles. Emits name_swap rows pre-filled; voice rows need your rewrite."""
    rows, n = [], 0
    for d in docs:
        got = 0
        for s, e in sentence_bounds(d["tokens"]):
            if e - s > max_len or got >= per_doc:
                continue
            sp = [x for x in spans_from_tags(d["tags"]) if x[0] >= s and x[1] <= e and x[2] in PARTY_ROLES]
            if len({x[2] for x in sp}) < 2:
                continue
            got += 1; n += 1
            orig = to_markup(d["tokens"], d["tags"], s, e)
            base = {"doc_id": d["doc_id"], "sent_start": s, "sent_end": e, "original": orig}
            a, b = sorted([sp[0], next(x for x in sp if x[2] != sp[0][2])])
            toks, tags = d["tokens"], d["tags"]
            new = []
            for x in sorted(sp):
                if x == a: new.append((x, " ".join(toks[b[0]:b[1]])))
                elif x == b: new.append((x, " ".join(toks[a[0]:a[1]])))
                else: new.append((x, " ".join(toks[x[0]:x[1]])))
            # rebuild markup with exchanged names, roles stay at positions
            others = [x for x in spans_from_tags(tags) if x[0] >= s and x[1] <= e and x not in sp]
            items = sorted([(x[0], x[1], x[2], t) for x, t in new] + [(x[0], x[1], x[2], " ".join(toks[x[0]:x[1]])) for x in others])
            out, i = [], s
            for st, en, role, txt in items:
                out.append(" ".join(toks[i:st])); out.append(f"[[{role}|{txt}]]"); i = en
            out.append(" ".join(toks[i:e]))
            swapped = re.sub(r"\s+", " ", " ".join(x for x in out if x)).strip()
            rows.append({**base, "kind": "name_swap", "variant": swapped})
            rows.append({**base, "kind": "voice", "variant": ""})
            if n >= limit:
                break
        if n >= limit:
            break
    df = pd.DataFrame(rows)
    df.insert(0, "pair_id", [f"p{i:04d}" for i in range(len(df))])
    return df


def validate_pairs(df):
    df = df[df["variant"].fillna("").str.strip() != ""].copy()
    problems = []
    for r in df.itertuples():
        try:
            _, ot = from_markup(r.original); _, vt = from_markup(r.variant)
        except AssertionError as ex:
            problems.append((r.pair_id, str(ex))); continue
        ro = sorted(s[2] for s in spans_from_tags(ot)); rv = sorted(s[2] for s in spans_from_tags(vt))
        if ro != rv:
            problems.append((r.pair_id, f"role multiset differs: {ro} vs {rv}"))
    return df, problems


def build_doc(base_doc, start, end, markup, tag="x"):
    toks, tags = from_markup(markup)
    return {"doc_id": f"{base_doc['doc_id']}#{tag}", "tokens": base_doc["tokens"][:start] + toks + base_doc["tokens"][end:],
            "tags": base_doc["tags"][:start] + tags + base_doc["tags"][end:], "region": (start, start + len(toks))}


def region_spans(tags, region, roles=PARTY_ROLES):
    return [s for s in spans_from_tags(tags) if s[0] >= region[0] and s[1] <= region[1] and s[2] in roles]


def score_pair(gold_tags, pred_tags, region):
    g, p = region_spans(gold_tags, region), set(region_spans(pred_tags, region))
    hits = [x in p for x in g]
    return float(np.mean(hits)) if hits else np.nan


def name_following(orig_tokens, orig_tags, var_tokens, var_tags, var_pred, region_o, region_v):
    """Among variant gold spans whose surface string had a DIFFERENT role in the original sentence: was the prediction
    the original (name-driven) role?  Returns (n_candidates, n_name_followed)."""
    name_role = {}
    for s, e, r in region_spans(orig_tags, region_o):
        name_role.setdefault(" ".join(orig_tokens[s:e]).lower(), set()).add(r)
    pred = {(s, e): r for s, e, r in spans_from_tags(var_pred)}
    n = f = 0
    for s, e, r in region_spans(var_tags, region_v):
        roles = name_role.get(" ".join(var_tokens[s:e]).lower())
        if roles and r not in roles and len(roles) == 1:
            n += 1; f += pred.get((s, e)) in roles
    return n, f
