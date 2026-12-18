"""BUSTER loading and the split logic (fold rotation, gold fractions, dev_select / dev_eval)."""
from __future__ import annotations

import hashlib
import math
from collections import Counter

from .labels import ID2LABEL, LABELS


def load_buster(hf_id="expertai/BUSTER", folds=("FOLD_1", "FOLD_2", "FOLD_3", "FOLD_4", "FOLD_5")):
    """Returns {fold: [ {doc_id, tokens, tags} ]}. SILVER is never loaded. Handles string or ClassLabel labels."""
    from datasets import load_dataset
    out = {}
    for f in folds:
        ds = load_dataset(hf_id, split=f)
        names = None
        feat = ds.features["labels"]
        if hasattr(feat, "feature") and hasattr(feat.feature, "names"):
            names = feat.feature.names
        docs = []
        for ex in ds:
            tags = [names[t] for t in ex["labels"]] if names else list(ex["labels"])
            assert len(tags) == len(ex["tokens"])
            docs.append({"doc_id": ex["document_id"], "tokens": list(ex["tokens"]), "tags": tags})
        out[f] = docs
    bad = {t for docs in out.values() for d in docs for t in d["tags"]} - set(LABELS)
    assert not bad, f"unexpected tags {bad}"
    return out


def _rank(doc_id: str, seed: int, salt: str) -> int:
    return int(hashlib.sha1(f"{seed}|{salt}|{doc_id}".encode()).hexdigest(), 16)


def _ordered(docs, seed, salt):
    return sorted(docs, key=lambda d: _rank(d["doc_id"], seed, salt))


class BusterSplits:
    """All sampling is a deterministic function of (data_seed, document_id), so every model sees the same documents."""

    def __init__(self, folds_data: dict, protocol):
        self.f = folds_data
        self.names = list(protocol.raw["dataset"]["folds"])
        self.seed = protocol.raw["sampling"]["data_seed"]
        self.eval_share = protocol.raw["sampling"]["dev_eval_share"]
        self._test_ok = False

    def rotation(self, k):
        n = len(self.names)
        test, dev = self.names[k % n], self.names[(k + 1) % n]
        train = [x for x in self.names if x not in (test, dev)]
        return {"k": k, "test": test, "dev": dev, "train": train}

    def train(self, k, fraction):
        pool = _ordered([d for fo in self.rotation(k)["train"] for d in self.f[fo]], self.seed, f"train{k}")
        return pool[: max(1, round(fraction * len(pool)))]

    def _dev_parts(self, k):
        dev = _ordered(self.f[self.rotation(k)["dev"]], self.seed, f"dev{k}")
        n_eval = round(self.eval_share * len(dev))
        return dev[: len(dev) - n_eval], dev[len(dev) - n_eval:]

    def dev_select(self, k, fraction):
        pool, _ = self._dev_parts(k)
        return pool[: max(1, round(fraction * len(pool)))]

    def dev_eval(self, k):
        return self._dev_parts(k)[1]

    def dev_all(self, k):
        return self.f[self.rotation(k)["dev"]]

    def test(self, k, allow_test=False):
        if not allow_test:
            raise PermissionError("Test folds are off limits in Steps 0-2 (and for every gate/decision). Pass allow_test=True only in Step 9.")
        return self.f[self.rotation(k)["test"]]

    def manifest(self, fractions, rotations=range(5)):
        m = {}
        for k in rotations:
            r = self.rotation(k)
            m[str(k)] = {
                "test_fold": r["test"], "dev_fold": r["dev"], "train_folds": r["train"],
                "test_ids": [d["doc_id"] for d in self.f[r["test"]]],
                "dev_eval_ids": [d["doc_id"] for d in self.dev_eval(k)],
                "train": {f"{fr:.2f}": [d["doc_id"] for d in self.train(k, fr)] for fr in fractions},
                "dev_select": {f"{fr:.2f}": [d["doc_id"] for d in self.dev_select(k, fr)] for fr in fractions},
            }
        return m


def check_manifest(m, fractions):
    """Sanity checks used by notebook 00: nesting, disjointness, no test leakage."""
    for k, r in m.items():
        fr = [f"{x:.2f}" for x in sorted(fractions)]
        for a, b in zip(fr, fr[1:]):
            assert set(r["train"][a]) <= set(r["train"][b]), (k, a, b, "train not nested")
            assert set(r["dev_select"][a]) <= set(r["dev_select"][b]), (k, a, b, "dev_select not nested")
        tr, te = set(r["train"][fr[-1]]), set(r["test_ids"])
        de, ds = set(r["dev_eval_ids"]), set(r["dev_select"][fr[-1]])
        assert not (tr & te) and not (tr & de) and not (tr & ds) and not (te & de) and not (te & ds) and not (de & ds), k
    return True


def label_distribution(docs):
    from .labels import spans_from_tags
    c = Counter(role for d in docs for _, _, role in spans_from_tags(d["tags"]))
    return dict(c)


def n_tokens(docs):
    return sum(len(d["tokens"]) for d in docs)
