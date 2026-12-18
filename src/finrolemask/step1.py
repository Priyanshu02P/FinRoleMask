"""Step 1 orchestration: B0 learning curve (resumable via the ResultStore) and its analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import ID2LABEL, LABEL2ID, ROLES
from .metrics import corpus_counts, corpus_errors, entity_confusion, summarize
from .modeling import TrainConfig, fit_and_predict
from . import stats


def run_key(model_key, rot, fraction, lr, seed):
    return f"step1/{model_key}/rot{rot}/f{fraction:.2f}/lr{lr:.0e}_s{seed}.json.gz"


def _tags_to_ids(tags):
    return [LABEL2ID[t] for t in tags]


def _ids_to_tags(ids):
    return [ID2LABEL[i] for i in ids]


def run_one(P, splits, store, model_key, rot, fraction, lr, seed, log=print):
    key = run_key(model_key, rot, fraction, lr, seed)
    if store.exists(key):
        log(f"skip (done): {key}"); return store.load_json(key)
    train, sel, ev = splits.train(rot, fraction), splits.dev_select(rot, fraction), splits.dev_eval(rot)
    cfg = TrainConfig.from_protocol(P, model_key, fraction, lr, seed)
    log(f"RUN {key} | train={len(train)} select={len(sel)} eval={len(ev)} docs")
    r = fit_and_predict(cfg, train, sel, {"dev_eval": ev}, log=log)
    out = {"model": model_key, "rotation": rot, "fraction": fraction, "lr": lr, "seed": seed,
           "n_train": len(train), "n_select": len(sel), "n_eval": len(ev), "best_epoch": r.best_epoch,
           "select_f1": r.select_f1, "history": r.history, "strategy": r.strategy, "micro_batch": r.micro_batch,
           "accum": r.accum, "seconds": r.seconds, "oom_log": r.oom_log, "protocol_sha": P.sha256,
           "eval_doc_ids": [d["doc_id"] for d in ev],
           "pred_dev_eval": [_tags_to_ids(t) for t in r.preds["dev_eval"]]}
    store.save_json(key, out)
    log(f"done: select µF1 {r.select_f1:.2f} · best epoch {r.best_epoch} · {r.seconds / 60:.1f} min · {r.strategy}")
    return out


def run_learning_curve(P, splits, store, model_key="B0", rot=0, fractions=None, log=print):
    """For each fraction: pick lr on seed 0 (dev_select), then run the remaining seeds with that lr."""
    lrs = P.raw["tuning"]["lr_grid"]
    for fr in (fractions or P.raw["sampling"]["fractions"]):
        seeds = P.seed_list(fr)
        trial = [run_one(P, splits, store, model_key, rot, fr, lr, seeds[0], log) for lr in lrs]
        best_lr = max(trial, key=lambda r: r["select_f1"])["lr"]
        store.save_json(f"step1/{model_key}/rot{rot}/f{fr:.2f}/best_lr.json", {"lr": best_lr}, overwrite=True)
        log(f"== fraction {fr:.2f}: best lr {best_lr:.0e}")
        for s in seeds[1:]:
            run_one(P, splits, store, model_key, rot, fr, best_lr, s, log)


def load_runs(P, store, model_key="B0", rot=0):
    """Only the runs at the selected lr per fraction."""
    runs = {}
    for fr in P.raw["sampling"]["fractions"]:
        k = f"step1/{model_key}/rot{rot}/f{fr:.2f}/best_lr.json"
        if not store.exists(k):
            continue
        lr = store.load_json(k)["lr"]
        runs[fr] = [store.load_json(run_key(model_key, rot, fr, lr, s)) for s in P.seed_list(fr)
                    if store.exists(run_key(model_key, rot, fr, lr, s))]
    return runs


def counts_for(runs_f, eval_docs_by_id):
    """-> {mode: (S, D, L, 4)}, docs, preds (list over seeds)"""
    ids = runs_f[0]["eval_doc_ids"]
    docs = [eval_docs_by_id[i] for i in ids]
    per_seed = []
    preds = []
    for r in runs_f:
        assert r["eval_doc_ids"] == ids
        pt = [_ids_to_tags(x) for x in r["pred_dev_eval"]]
        preds.append(pt); per_seed.append(corpus_counts(docs, pt))
    return {m: np.stack([c[m] for c in per_seed]) for m in per_seed[0]}, docs, preds


def learning_curve_table(counts_by_fraction):
    rows = []
    for fr, c in counts_by_fraction.items():
        for m in ("exact", "relaxed", "doc"):
            sm = [summarize(c[m][s]) for s in range(c[m].shape[0])]
            row = {"fraction": fr, "mode": m, "n_seeds": len(sm)}
            for k in sm[0]:
                if not k.startswith("n_gold"):
                    row[k] = np.mean([x[k] for x in sm]); row[k + "_sd"] = np.std([x[k] for x in sm])
            rows.append(row)
    return pd.DataFrame(rows)


def pair_confusion_rates(M):
    """Share of gold SELLING predicted ACQUIRED/BUYING etc. (rows gold, cols predicted; role order = ROLES + NONE)."""
    ix = {r: i for i, r in enumerate(ROLES)}
    def rate(a, b):
        row = M[ix[a]]; return float(row[ix[b]] / max(row.sum(), 1))
    return {"SELLING->ACQUIRED": rate("SELLING", "ACQUIRED"), "ACQUIRED->SELLING": rate("ACQUIRED", "SELLING"),
            "BUYING->ACQUIRED": rate("BUYING", "ACQUIRED"), "ACQUIRED->BUYING": rate("ACQUIRED", "BUYING"),
            "BUYING->SELLING": rate("BUYING", "SELLING"), "SELLING->BUYING": rate("SELLING", "BUYING")}


def interpret_headroom(gap, gate):
    if gap < gate["no_problem_below_points"]:
        return "10% is within ~3 F1 of 100%: no low-resource problem. Drop the annotation-saving claim; pivot to cost (evidence gate I4 / cascade)."
    if gap < gate["min_gap_points"]:
        return "Grey zone between the 'no problem' line and the headroom gate: judge with the selling/acquired confusion and the role-swap result."
    return "Large gap: the problem exists. Check selling/acquired confusion and the role-swap test (01c) to see where the errors come from."
