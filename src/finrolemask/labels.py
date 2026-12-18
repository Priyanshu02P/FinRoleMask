"""BUSTER tag set and span helpers."""
from __future__ import annotations

ROLES = ["BUYING", "SELLING", "ACQUIRED", "LEGAL_ADVISER", "GENERIC_ADVISER", "REVENUE"]
PARTY_ROLES = ["BUYING", "SELLING", "ACQUIRED"]
COMPANY_ROLES = ROLES[:5]
TYPE_TO_ROLE = {
    "Parties.BUYING_COMPANY": "BUYING",
    "Parties.SELLING_COMPANY": "SELLING",
    "Parties.ACQUIRED_COMPANY": "ACQUIRED",
    "Advisors.LEGAL_CONSULTING_COMPANY": "LEGAL_ADVISER",
    "Advisors.GENERIC_CONSULTING_COMPANY": "GENERIC_ADVISER",
    "Generic_Info.ANNUAL_REVENUES": "REVENUE",
}
ROLE_TO_TYPE = {v: k for k, v in TYPE_TO_ROLE.items()}
LABELS = ["O"] + [f"{p}-{t}" for t in TYPE_TO_ROLE for p in "BI"]  # same order as the HF dataset card
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
ROLE_IDX = {r: i for i, r in enumerate(ROLES)}


def role_of_tag(tag: str):
    return None if tag == "O" else TYPE_TO_ROLE[tag.split("-", 1)[1]]


def spans_from_tags(tags):
    """BIO tags -> [(start, end_exclusive, role)]. Lenient (conlleval-style): a stray I- starts a span."""
    spans, cur = [], None
    for i, t in enumerate(tags):
        if t == "O" or t is None:
            if cur:
                spans.append(tuple(cur)); cur = None
            continue
        pre, typ = t.split("-", 1)
        role = TYPE_TO_ROLE[typ]
        if pre == "B" or cur is None or cur[2] != role:
            if cur:
                spans.append(tuple(cur))
            cur = [i, i + 1, role]
        else:
            cur[1] = i + 1
    if cur:
        spans.append(tuple(cur))
    return spans


def tags_from_spans(n, spans):
    tags = ["O"] * n
    for s, e, r in spans:
        tags[s] = "B-" + ROLE_TO_TYPE[r]
        for j in range(s + 1, e):
            tags[j] = "I-" + ROLE_TO_TYPE[r]
    return tags
