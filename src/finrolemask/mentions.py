"""Step 2: company / money mention finder (candidate generator for labelling functions) and its recall on gold spans.
The detector never sees gold labels (no gazetteer built from BUSTER)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .labels import COMPANY_ROLES, spans_from_tags

SUFFIX = (r"(?:Inc\.?|Incorporated|Corp\.?|Corporation|Co\.?|Company|LLC|L\.L\.C\.?|Ltd\.?|Limited|LP|L\.P\.|LLP|"
          r"plc|PLC|N\.V\.|NV|S\.A\.|SA|AG|GmbH|SE|Holdings?|Group|Partners|Bancorp|Bancshares|Trust|Capital|"
          r"Technologies|Systems|Industries|Enterprises|International|Bank|Financial|Resources|Energy|Pharmaceuticals)")
_CAP = r"(?:[A-Z][\w&'’\-\.]*|&|\d+[A-Za-z]*)"
_CONN = r"(?:of|and|the|de|du|for|&)"
COMPANY_SUFFIX = re.compile(rf"\b{_CAP}(?:\s+(?:{_CAP}|{_CONN})){{0,6}}?,?\s+{SUFFIX}(?=[\s,\.\)\;:]|$)")
ALIAS = re.compile(r"\b(?:[Tt]he\s+)?(?:Company|Corporation|Purchaser|Buyer|Seller|Acquirer|Acquiror|Parent|"
                   r"Target|Partnership|Merger Sub|Surviving Corporation|Registrant)\b")
ALIAS_LOWER = re.compile(r"\bthe (?:company|corporation|purchaser|buyer|seller|acquirer|parent|target)\b")
ABBREV = re.compile(r"\b[A-Z][A-Z&\.]{1,7}\b")
ABBREV_STOP = {"USD", "US", "U.S.", "SEC", "CEO", "CFO", "COO", "NYSE", "NASDAQ", "EX", "INC", "LLC", "LTD", "PLC", "EDGAR",
               "AM", "PM", "EST", "ET", "PT", "GAAP", "EBITDA", "IPO", "FORM", "ITEM", "THE", "AND", "OF", "UK", "EU", "II", "III"}
CUR = r"(?:US\$|USD|EUR|GBP|CAD|AUD|CHF|[$€£¥])"
NUM = r"\d[\d,]*(?:\.\d+)?"
SCALE = r"(?:\s?(?:thousand|million|billion|trillion|mm|bn|[MBK]\b))"
MONEY = [re.compile(rf"{CUR}\s?{NUM}{SCALE}?"),
         re.compile(rf"\b{NUM}{SCALE}\s+(?:US\s+)?(?:dollars|euros|pounds|USD|EUR|GBP)\b")]


@dataclass
class Mention:
    start: int  # token span, end exclusive
    end: int
    kind: str   # company | money
    rule: str


def _char_index(tokens):
    text, spans, pos = "", [], 0
    for t in tokens:
        spans.append((pos, pos + len(t))); text += t + " "; pos += len(t) + 1
    return text, spans


def _to_token_span(spans, cs, ce):
    idx = [i for i, (a, b) in enumerate(spans) if a < ce and cs < b]
    return (idx[0], idx[-1] + 1) if idx else None


class RuleDetector:
    name = "rules"

    def __init__(self, use_abbrev=True, use_lower_alias=True):
        self.use_abbrev, self.use_lower_alias = use_abbrev, use_lower_alias

    def __call__(self, tokens):
        text, spans = _char_index(tokens)
        out = []

        def add(rx, kind, rule, filt=None):
            for m in rx.finditer(text):
                if filt and not filt(m.group()):
                    continue
                ts = _to_token_span(spans, m.start(), m.end())
                if ts:
                    out.append(Mention(ts[0], ts[1], kind, rule))
        add(COMPANY_SUFFIX, "company", "suffix")
        add(ALIAS, "company", "alias")
        if self.use_lower_alias:
            add(ALIAS_LOWER, "company", "alias_lower")
        if self.use_abbrev:
            add(ABBREV, "company", "abbrev", lambda s: s.strip(".") not in ABBREV_STOP)
        for rx in MONEY:
            add(rx, "money", "money")
        return out


class SpacyDetector:
    name = "spacy"

    def __init__(self, model="en_core_web_sm"):
        import spacy
        self.nlp = spacy.load(model, disable=["lemmatizer"])

    def __call__(self, tokens):
        text, spans = _char_index(tokens)
        out = []
        for e in self.nlp(text).ents:
            if e.label_ in ("ORG", "MONEY"):
                ts = _to_token_span(spans, e.start_char, e.end_char)
                if ts:
                    out.append(Mention(ts[0], ts[1], "company" if e.label_ == "ORG" else "money", "spacy_" + e.label_.lower()))
        return out


class UnionDetector:
    def __init__(self, *dets):
        self.dets = dets; self.name = "+".join(d.name for d in dets)

    def __call__(self, tokens):
        return [m for d in self.dets for m in d(tokens)]


def _iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (a[1] - a[0] + b[1] - b[0] - inter)


GENERIC = {"the company", "company", "the corporation", "corporation", "the purchaser", "purchaser", "buyer", "the buyer",
           "seller", "the seller", "parent", "the parent", "the target", "target", "the partnership", "the acquirer"}
SUB_WORDS = re.compile(r"\b(subsidiary|holdings?|unit|division|group|partners|sub)\b", re.I)


def classify_miss(text, kind):
    t = re.sub(r"\s+", " ", text.lower()).strip(" .,")
    if kind == "money":
        return "money_format"
    if t in GENERIC:
        return "the_company_generic"
    if re.fullmatch(r"[A-Z][A-Z&\.\d]{1,7}", text.strip()):
        return "abbreviation"
    if SUB_WORDS.search(text):
        return "subsidiary_or_holding"
    if t.startswith("the ") or re.search(r"\b(buyer|purchaser|seller|acquirer|parent|merger)\b", t):
        return "descriptive_alias"
    if len(text.split()) == 1:
        return "single_token_name"
    return "multiword_name_no_suffix"


def evaluate_recall(docs, detector, iou_thr=0.5):
    """One row per gold mention. kind consistency: company roles need a 'company' detection, REVENUE a 'money' one."""
    rows, n_cand, n_cand_hit = [], 0, 0
    for d in docs:
        dets = detector(d["tokens"])
        n_cand += len(dets)
        gold = spans_from_tags(d["tags"])
        gold_by_kind = {"company": [g for g in gold if g[2] in COMPANY_ROLES], "money": [g for g in gold if g[2] == "REVENUE"]}
        n_cand_hit += sum(any(_iou((m.start, m.end), g[:2]) >= iou_thr for g in gold_by_kind[m.kind]) for m in dets)
        for s, e, role in gold:
            kind = "money" if role == "REVENUE" else "company"
            cand = [m for m in dets if m.kind == kind]
            ex = [m for m in cand if (m.start, m.end) == (s, e)]
            rl = [m for m in cand if _iou((m.start, m.end), (s, e)) >= iou_thr]
            txt = " ".join(d["tokens"][s:e])
            rows.append({"doc_id": d["doc_id"], "role": role, "kind": kind, "start": s, "end": e, "text": txt,
                         "exact": bool(ex), "relaxed": bool(rl), "rules_hit": ",".join(sorted({m.rule for m in rl})),
                         "miss_type": None if rl else classify_miss(txt, kind)})
    df = pd.DataFrame(rows)
    info = {"n_candidates": n_cand, "candidates_per_doc": n_cand / max(len(docs), 1),
            "candidate_precision_iou": n_cand_hit / max(n_cand, 1)}
    return df, info


def recall_tables(df):
    by_role = df.groupby("role")[["exact", "relaxed"]].mean().reindex(df["role"].unique())
    by_role.loc["ALL"] = df[["exact", "relaxed"]].mean()
    by_kind = df.groupby("kind")[["exact", "relaxed"]].mean()
    miss = df[~df["relaxed"]].groupby(["kind", "miss_type"]).size().rename("n_missed").reset_index()
    miss["share_of_misses"] = miss["n_missed"] / max(miss["n_missed"].sum(), 1)
    return by_role, by_kind, miss.sort_values("n_missed", ascending=False)
