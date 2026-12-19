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
    if has_legal_suffix(text.split()):
        return "legal_suffix_name"      # carries Inc / Corp / LLC / L . P . ...: a detector bug, not a hard case
    if SUB_WORDS.search(text):
        return "subsidiary_or_holding"
    if t.startswith("the ") or re.search(r"\b(buyer|purchaser|seller|acquirer|parent|merger)\b", t):
        return "descriptive_alias"
    if len(text.split()) == 1:
        return "single_token_name"
    return "multiword_name_no_suffix"


def evaluate_recall(docs, detector, iou_thr=0.5):
    """One row per gold mention. kind consistency: company roles need a 'company' detection, REVENUE a 'money' one."""
    rows, n_cand, n_cand_hit, n_uniq = [], 0, 0, 0
    for d in docs:
        dets = detector(d["tokens"])
        n_cand += len(dets)
        n_uniq += len({(m.start, m.end, m.kind) for m in dets})
        gold = spans_from_tags(d["tags"])
        gold_by_kind = {"company": [g for g in gold if g[2] in COMPANY_ROLES], "money": [g for g in gold if g[2] == "REVENUE"]}
        n_cand_hit += sum(any(_iou((m.start, m.end), g[:2]) >= iou_thr for g in gold_by_kind[m.kind]) for m in dets)
        for s, e, role in gold:
            kind = "money" if role == "REVENUE" else "company"
            cand = [m for m in dets if m.kind == kind]
            ex = [m for m in cand if (m.start, m.end) == (s, e)]
            rl = [m for m in cand if _iou((m.start, m.end), (s, e)) >= iou_thr]
            txt = " ".join(d["tokens"][s:e])
            ctx = " ".join(d["tokens"][max(0, s - 6):s]) + " [[ " + txt + " ]] " + " ".join(d["tokens"][e:e + 6])
            rows.append({"doc_id": d["doc_id"], "role": role, "kind": kind, "start": s, "end": e, "text": txt, "context": ctx,
                         "exact": bool(ex), "relaxed": bool(rl), "rules_hit": ",".join(sorted({m.rule for m in rl})),
                         "miss_type": None if rl else classify_miss(txt, kind)})
    df = pd.DataFrame(rows)
    info = {"n_candidates": n_cand, "candidates_per_doc": n_cand / max(len(docs), 1),
            "unique_candidates_per_doc": n_uniq / max(len(docs), 1),
            "candidate_precision_iou": n_cand_hit / max(n_cand, 1)}
    return df, info


def recall_tables(df):
    by_role = df.groupby("role")[["exact", "relaxed"]].mean().reindex(df["role"].unique())
    by_role.loc["ALL"] = df[["exact", "relaxed"]].mean()
    by_kind = df.groupby("kind")[["exact", "relaxed"]].mean()
    miss = df[~df["relaxed"]].groupby(["kind", "miss_type"]).size().rename("n_missed").reset_index()
    miss["share_of_misses"] = miss["n_missed"] / max(miss["n_missed"].sum(), 1)
    return by_role, by_kind, miss.sort_values("n_missed", ascending=False)


# ───────────────────────── v2: token-level detectors (Step 2 fix) ─────────────────────────
# Why v2: BUSTER tokens are whitespace-joined with punctuation detached ("MedAvail , Inc ." / "L . P ."), so the v1
# regexes (",?\\s+Inc\\.?") never matched most suffixed names, and ALL-CAPS "INC" was not in the suffix list at all.
# v2 works on the token list directly. None of it uses gold labels or a BUSTER-derived gazetteer.
LEGAL_SUFFIX = {"inc", "incorporated", "corp", "corporation", "co", "company", "llc", "ltd", "limited", "lp", "llp", "plc",
                "nv", "sa", "ag", "gmbh", "se", "pty", "pvt", "bv", "ab", "oy", "spa", "srl", "sarl", "kg"}
SOFT_SUFFIX = {"holdings", "holding", "group", "partners", "bancorp", "bancshares", "trust", "capital", "technologies", "systems",
               "industries", "enterprises", "international", "bank", "financial", "resources", "energy", "pharmaceuticals",
               "pharma", "laboratories", "therapeutics", "solutions", "services", "communications", "networks", "software",
               "media", "entertainment", "properties", "realty", "fund", "ventures", "brands", "foods", "motors", "airlines",
               "insurance", "securities", "partnership", "biosciences", "sciences", "bio", "medical", "healthcare"}
DOTTED_SUFFIX = {"LP", "LLC", "LLP", "NA", "NV", "SA", "SPA", "SRL", "SARL"}          # written "L . P ." / "N . A ." after tokenisation
CONNECT = {"of", "and", "the", "de", "du", "for", "la", "le", "von", "van", "der", "y", "&"}
STOP_CAP = {"The", "A", "An", "In", "On", "At", "By", "With", "From", "For", "And", "Of", "As", "To", "Following", "After",
            "Before", "Under", "Today", "Yesterday", "This", "That", "These", "Those", "Its", "Our", "Their", "His", "Her",
            "Mr", "Mrs", "Ms", "Dr", "Both", "Between", "Among", "Each", "All", "If", "When", "Upon", "Pursuant", "According",
            "Prior", "However", "Additionally", "Also", "Subject", "Item", "Exhibit", "Form", "Table", "Page", "Section", "See",
            "Note", "No", "It", "We", "He", "She", "They", "There", "Here", "What", "Which", "Who", "Where", "While", "Since",
            "During", "Through", "Over", "Into", "But", "Or", "Not", "Is", "Are", "Was", "Were", "Has", "Have", "Had", "Will",
            "Would", "Could", "Should", "May", "Can", "Do", "Does", "Did", "One", "Two", "Three", "I", "II", "III", "IV",
            "January", "February", "March", "April", "June", "July", "August", "September", "October", "November", "December",
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "USD", "US", "SEC", "NYSE", "NASDAQ",
            "EDGAR", "GAAP", "CEO", "CFO", "COO", "EX", "Q1", "Q2", "Q3", "Q4", "FY", "Release", "Press", "Announces", "Reports"}


def _norm(t):
    return t.rstrip(".").lower()


def _is_cap(t):
    """Capitalised / mixed-case / alphanumeric-with-letters token, or '&'. Pure punctuation and pure numbers are not."""
    if not t:
        return False
    if t == "&":
        return True
    c = t[0]
    if c.isupper():
        return True
    if c.isalpha() and any(x.isupper() for x in t[1:]):     # iHeartMedia, eBay
        return True
    return c.isdigit() and any(x.isalpha() for x in t)       # 3M, R2D


def _dotted_suffix_end(tokens, i, at_end_ok=False):
    """tokens[i:] = 'L . P .' style initials forming a known suffix -> end index (exclusive) else None.
    at_end_ok: also accept the last letter without its dot when it is the final token ('L . P')."""
    j, letters = i, ""
    while j < len(tokens) and len(tokens[j]) == 1 and tokens[j].isalpha() and (not letters or tokens[j].isalpha()) \
            and (tokens[i].isupper()):
        if j + 1 < len(tokens) and tokens[j + 1] == ".":
            letters += tokens[j].upper(); j += 2
        elif at_end_ok and j + 1 == len(tokens):
            letters += tokens[j].upper(); j += 1
        else:
            break
        if letters in DOTTED_SUFFIX:
            return j
    return None


def _suffix_end(tokens, i):
    """If a legal/soft suffix starts at i, return (end_exclusive, is_legal) else None."""
    t = tokens[i]
    de = _dotted_suffix_end(tokens, i)
    if de:
        return de, True
    n = _norm(t)
    if t[:1].isupper() and n in LEGAL_SUFFIX:
        return (i + 2 if i + 1 < len(tokens) and tokens[i + 1] == "." else i + 1), True
    if t[:1].isupper() and n in SOFT_SUFFIX:
        return i + 1, False
    return None


def has_legal_suffix(words):
    """True if the last word(s) of a mention text is a legal-form suffix (used to classify misses)."""
    w = [x for x in words if x not in {",", "."}]
    if not w:
        return False
    if _norm(w[-1]) in LEGAL_SUFFIX:
        return True
    letters = "".join(x.upper() for x in w[-4:] if len(x) == 1 and x.isalpha())
    return any(letters.endswith(d) for d in DOTTED_SUFFIX) and len(w) >= 3


def _strip_lead(tokens, s, e):
    while s < e - 1 and (tokens[s] in STOP_CAP or _norm(tokens[s]) in CONNECT or tokens[s] in {",", ".", "(", "-"}):
        s += 1
    return s


class TokenRuleDetector:
    """Legal-form suffix names found on the token list: 'MedAvail , Inc .', 'VERSAR , INC .', 'Zeta Systems , L . P .'.
    Emits the full name (rule 'suffix2') and the name without its suffix chain ('suffix2_core')."""
    name = "tokrules"

    def __init__(self, max_left=10):
        self.max_left = max_left

    def _left(self, tokens, s):
        """Walk left from suffix start s. Returns (start, n_name, n_any): n_name counts capitalised tokens that are not suffix
        words at all, n_any those that are not *legal* suffixes (soft words like 'Group' / 'Medical' count there)."""
        j, start, n_name, n_any = s - 1, s, 0, 0
        while j >= 0 and s - j <= self.max_left:
            t, nxt = tokens[j], tokens[j + 1]
            if t == ")":
                k = next((q for q in range(j - 1, max(j - 5, -1), -1) if tokens[q] == "("), None)
                if k is None or k == 0 or not _is_cap(tokens[k - 1]):
                    break
                start, j = k, k - 1
                continue
            if t in {"\u00ae", "\u2122"}:
                ok = j > 0 and _is_cap(tokens[j - 1])
            elif t == ",":
                ok = _suffix_end(tokens, j + 1) is not None
            elif t == ".":
                p = tokens[j - 1] if j else ""
                ok = bool(p) and p[0].isupper() and len(p) <= 4
            elif t in {"-", "\u2013"}:
                ok = j > 0 and _is_cap(tokens[j - 1]) and _is_cap(nxt)
            elif t in CONNECT:
                ok = j > 0 and _is_cap(tokens[j - 1]) and _norm(tokens[j - 1]) not in LEGAL_SUFFIX
            elif _is_cap(t):
                ok = True
                se = _suffix_end(tokens, j)
                if se is None:
                    n_name += 1; n_any += 1
                elif not se[1]:
                    n_any += 1
            elif t.replace(",", "").isdigit():
                ok = j > 0 and _is_cap(tokens[j - 1]) and tokens[j - 1] not in STOP_CAP
                n_name += ok; n_any += ok
            else:
                ok = False
            if not ok:
                break
            start = j; j -= 1
        return start, n_name, n_any

    def __call__(self, tokens):
        out, n = [], len(tokens)
        for i in range(n):
            se = _suffix_end(tokens, i) if tokens[i] else None
            if not se:
                continue
            end = se[0]
            while end + 1 < n and tokens[end] == "," and _suffix_end(tokens, end + 1) and _suffix_end(tokens, end + 1)[1]:
                end = _suffix_end(tokens, end + 1)[0]
            start, n_name, n_any = self._left(tokens, i)
            if (n_any if se[1] else n_name) < 1:
                continue
            start = _strip_lead(tokens, start, i)
            if start >= i:
                continue
            core_end = i
            while core_end > start and tokens[core_end - 1] in {",", "."} and not (core_end - 1 > start and len(tokens[core_end - 2]) == 1 and tokens[core_end - 1] == "."):
                core_end -= 1
            out.append(Mention(start, end, "company", "suffix2"))
            if core_end > start:
                out.append(Mention(start, core_end, "company", "suffix2_core"))
        return out


class CapRunDetector:
    """Recall-first candidate generator: runs of capitalised tokens (company names without a legal suffix, e.g. 'Black Diamond').
    Precision is low on purpose; Step 4 NO_ROLE functions remove non-company candidates."""
    name = "capruns"

    def __init__(self, max_len=8):
        self.max_len = max_len

    def __call__(self, tokens):
        out, n, i = [], len(tokens), 0
        while i < n:
            if not _is_cap(tokens[i]) or tokens[i] in STOP_CAP:
                i += 1; continue
            j = i + 1
            while j < n:
                t = tokens[j]
                if _is_cap(t) and t not in STOP_CAP:
                    j += 1
                elif (t in CONNECT or t in {"-"}) and j + 1 < n and _is_cap(tokens[j + 1]) and tokens[j + 1] not in STOP_CAP:
                    j += 2
                elif t == "." and len(tokens[j - 1]) <= 3 and tokens[j - 1][0].isupper() and j + 1 < n and _is_cap(tokens[j + 1]):
                    j += 1
                else:
                    break
            if all(len(t) == 1 for t in tokens[i:j] if t != "."):      # 'L . P' initials only
                i = j; continue
            lone = j - i == 1 and (len(tokens[i]) < 2 or (_suffix_end(tokens, i) or (0, False))[1])
            if j - i <= self.max_len and not lone:
                out.append(Mention(i, j, "company", "caprun"))
                if j - i >= 3:
                    if _is_cap(tokens[i + 1]) and tokens[i + 1] not in STOP_CAP:
                        out.append(Mention(i + 1, j, "company", "caprun_drop_first"))
                    if _is_cap(tokens[j - 1]):
                        out.append(Mention(i, j - 1, "company", "caprun_drop_last"))
            i = j
        return out


class SpacyTokDetector:
    """spaCy ORG / MONEY run on the *given* tokens (Doc built from words), so entity spans map 1:1 to token indices.
    v1 re-joined tokens into a string and let spaCy re-tokenise it, which breaks on 'Inc .' and 'L . P .'."""
    name = "spacytok"

    def __init__(self, model="en_core_web_sm"):
        import spacy
        self.nlp = spacy.load(model, disable=["lemmatizer"])

    def __call__(self, tokens):
        from spacy.tokens import Doc
        doc = Doc(self.nlp.vocab, words=list(tokens))
        for _, proc in self.nlp.pipeline:
            doc = proc(doc)
        return [Mention(e.start, e.end, "company" if e.label_ == "ORG" else "money", "spacytok_" + e.label_.lower())
                for e in doc.ents if e.label_ in ("ORG", "MONEY")]


def _core_tokens(toks):
    """Name without trailing punctuation / legal and soft suffix chain (keeps at least one token)."""
    toks = list(toks)
    while len(toks) > 1:
        de = next((k for k in range(max(1, len(toks) - 8), len(toks)) if _dotted_suffix_end(toks, k, at_end_ok=True) == len(toks)), None)
        if de is not None:
            toks = toks[:de]; continue
        if toks[-1] in {",", "."}:
            toks.pop(); continue
        se = _suffix_end(toks, len(toks) - 1)
        if se and se[0] == len(toks):
            toks.pop(); continue
        break
    return tuple(toks)


class Propagate:
    """Document-level alias propagation: once 'Black Diamond , Inc .' (or a spaCy ORG) is found, every other occurrence of its
    core name 'Black Diamond' in the same document is a mention too, and so is its first word when long enough.
    Uses only text of this document; no gold labels, no cross-document gazetteer."""
    def __init__(self, base, sources=("suffix2", "suffix2_core", "spacytok_org", "spacy_org"), head_alias=True, min_head_len=4):
        self.base, self.sources, self.head_alias, self.min_head_len = base, set(sources), head_alias, min_head_len
        self.name = base.name + "+prop"

    def __call__(self, tokens):
        ms = list(self.base(tokens))
        full, heads = set(), set()
        for m in ms:
            if m.kind != "company" or m.rule not in self.sources:
                continue
            core = _core_tokens(tokens[m.start:m.end])
            core = tuple(t for t in core if t not in {",", "."}) if len(core) == 1 else core
            if not core or not _is_cap(core[0]) or core[0] in STOP_CAP or (len(core) == 1 and len(core[0]) < 3):
                continue
            full.add(core)
            if self.head_alias and len(core) >= 2 and len(core[0]) >= self.min_head_len and _is_cap(core[0]) and core[0] not in STOP_CAP:
                heads.add((core[0],))
        by_first = {}
        for core, rule in [(c, "propagated") for c in full] + [(h, "propagated_head") for h in heads]:
            by_first.setdefault(core[0], []).append((core, rule))
        for i, t in enumerate(tokens):
            for core, rule in by_first.get(t, ()):
                if tuple(tokens[i:i + len(core)]) == core:
                    ms.append(Mention(i, i + len(core), "company", rule))
        return ms
