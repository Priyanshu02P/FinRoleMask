"""Sub-word alignment, sliding-window chunking of long documents, and word-level aggregation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .labels import ID2LABEL, LABEL2ID


def build_tokenizer(name):
    from transformers import AutoTokenizer
    kw = {"add_prefix_space": True} if "roberta" in name.lower() else {}
    return AutoTokenizer.from_pretrained(name, use_fast=True, **kw)


@dataclass
class Chunk:
    doc_idx: int
    input_ids: list
    word_ids: list      # per sub-token: word index or None
    first: list         # per sub-token: True if it is the first sub-token of its word *in this chunk*
    labels: list        # label id on `first` positions, else -100


def chunk_docs(docs, tok, max_length=512, stride=128, batch=256):
    chunks = []
    for off in range(0, len(docs), batch):
        part = docs[off: off + batch]
        enc = tok([d["tokens"] for d in part], is_split_into_words=True, truncation=True, max_length=max_length,
                  stride=stride, return_overflowing_tokens=True)
        mapping = enc["overflow_to_sample_mapping"]
        for i, ids in enumerate(enc["input_ids"]):
            di = off + mapping[i]
            wids = enc.word_ids(i)
            first, labels, prev = [], [], None
            for w in wids:
                is_first = w is not None and w != prev
                first.append(is_first)
                labels.append(LABEL2ID[docs[di]["tags"][w]] if is_first else -100)
                prev = w
            chunks.append(Chunk(di, list(ids), list(wids), first, labels))
    return chunks


def collate(chunks, pad_id):
    import torch
    n = max(len(c.input_ids) for c in chunks)
    ids = torch.full((len(chunks), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(chunks), n), dtype=torch.long)
    lab = torch.full((len(chunks), n), -100, dtype=torch.long)
    for i, c in enumerate(chunks):
        k = len(c.input_ids)
        ids[i, :k] = torch.tensor(c.input_ids); att[i, :k] = 1; lab[i, :k] = torch.tensor(c.labels)
    return ids, att, lab


def aggregate_to_words(docs, chunks, logits_per_chunk):
    """Average logits of a word over every chunk that contains it (overlap windows). -> list of tag lists."""
    nl = len(ID2LABEL)
    acc = [np.zeros((len(d["tokens"]), nl), dtype=np.float32) for d in docs]
    cnt = [np.zeros(len(d["tokens"]), dtype=np.int32) for d in docs]
    for c, lg in zip(chunks, logits_per_chunk):
        for pos, (f, w) in enumerate(zip(c.first, c.word_ids)):
            if f:
                acc[c.doc_idx][w] += lg[pos]; cnt[c.doc_idx][w] += 1
    out = []
    for a, n in zip(acc, cnt):
        tags = [ID2LABEL[int(j)] if k > 0 else "O" for j, k in zip(a.argmax(1), n)]
        out.append(tags)
    return out
