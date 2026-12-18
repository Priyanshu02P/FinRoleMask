"""Training / inference with the Kaggle 2xT4 policy:
   DataParallel first; on CUDA OOM fall back to naive model parallel (layers split over both GPUs),
   then to smaller micro-batches with gradient accumulation (effective batch size is preserved)."""
from __future__ import annotations

import gc
import random
import time
from dataclasses import dataclass, field

import numpy as np

from .labels import ID2LABEL, LABEL2ID, LABELS
from .metrics import corpus_counts, statistic
from .tokenization import aggregate_to_words, build_tokenizer, chunk_docs, collate


@dataclass
class TrainConfig:
    model_name: str = "roberta-base"
    lr: float = 3e-5
    max_epochs: int = 10
    patience: int = 4
    batch_size: int = 16          # effective
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_length: int = 512
    stride: int = 128
    fp16: bool = True
    seed: int = 1000
    eval_batch_size: int = 32
    device_mode: str = "auto"     # auto | dp | mp | single | cpu

    @classmethod
    def from_protocol(cls, P, model_key, fraction, lr, seed, **kw):
        t = P.raw["tuning"]
        return cls(model_name=P.raw["models"][model_key]["hf_name"], lr=lr, max_epochs=P.max_epochs(fraction),
                   patience=t["patience"], batch_size=t["batch_size"], warmup_ratio=t["warmup_ratio"],
                   weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"], max_length=t["max_length"],
                   stride=t["stride"], fp16=t["fp16"], seed=seed, **kw)


def set_seed(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def strategy_chain(mode, n_gpu, bs):
    """(strategy, micro_batch, grad_accum); micro*accum == effective batch."""
    div = lambda k: max(1, bs // k)
    if mode == "cpu" or n_gpu == 0:
        return [("cpu", bs, 1)]
    if mode == "single" or n_gpu == 1:
        return [("single", bs, 1), ("single", div(2), 2), ("single", div(4), 4), ("single", div(8), 8)]
    chain = [("dp", bs, 1), ("mp", bs, 1), ("mp", div(2), 2), ("mp", div(4), 4), ("mp", div(8), 8)]
    if mode in ("dp", "mp"):
        chain = [c for c in chain if c[0] == mode]
    return chain


def _make_forward(model):
    import torch
    import torch.nn as nn

    class Fwd(nn.Module):
        def __init__(self, m, fp16):
            super().__init__(); self.m = m; self.fp16 = fp16

        def forward(self, input_ids, attention_mask):
            # autocast lives INSIDE forward because DataParallel runs replicas in worker threads
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16 and torch.cuda.is_available()):
                return self.m(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    return Fwd


def build_model(cfg: TrainConfig, strategy: str):
    import torch
    from transformers import AutoModelForTokenClassification
    kw = dict(num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    n = torch.cuda.device_count()
    if strategy == "mp":
        model = AutoModelForTokenClassification.from_pretrained(cfg.model_name, device_map="balanced", **kw)
        fwd = _make_forward(model)(model, cfg.fp16); first_dev = "cuda:0"
    else:
        model = AutoModelForTokenClassification.from_pretrained(cfg.model_name, **kw)
        dev = "cpu" if strategy == "cpu" else "cuda:0"
        model.to(dev)
        fwd = _make_forward(model)(model, cfg.fp16)
        if strategy == "dp":
            fwd = torch.nn.DataParallel(fwd, device_ids=list(range(n)))
        first_dev = dev
    return model, fwd, first_dev


def predict_chunks(fwd, chunks, pad_id, bs, first_dev):
    import torch
    fwd.eval(); out = []
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].input_ids))
    res = {}
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s: s + bs]
            ids, att, _ = collate([chunks[i] for i in idx], pad_id)
            lg = fwd(ids.to(first_dev), att.to(first_dev)).cpu().numpy()
            for j, i in enumerate(idx):
                res[i] = lg[j, : len(chunks[i].input_ids)]
    return [res[i] for i in range(len(chunks))]


def predict_docs(fwd, docs, tok, cfg, first_dev):
    chunks = chunk_docs(docs, tok, cfg.max_length, cfg.stride)
    lg = predict_chunks(fwd, chunks, tok.pad_token_id, cfg.eval_batch_size, first_dev)
    return aggregate_to_words(docs, chunks, lg)


@dataclass
class FitResult:
    best_epoch: int
    select_f1: float
    history: list
    preds: dict = field(default_factory=dict)    # eval-set name -> list[list[str]] tags
    strategy: str = ""
    micro_batch: int = 0
    accum: int = 1
    seconds: float = 0.0
    oom_log: list = field(default_factory=list)


def _fit_once(cfg, strategy, micro, accum, train_docs, select_docs, eval_sets, tok, log):
    import torch
    from transformers import get_linear_schedule_with_warmup
    set_seed(cfg.seed)
    model, fwd, dev = build_model(cfg, strategy)
    tr = chunk_docs(train_docs, tok, cfg.max_length, cfg.stride)
    steps_per_epoch = int(np.ceil(len(tr) / (micro * accum)))
    total = steps_per_epoch * cfg.max_epochs
    nd = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": cfg.weight_decay},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    sch = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and strategy != "cpu")
    lossf = torch.nn.CrossEntropyLoss(ignore_index=-100)
    rng = np.random.default_rng(cfg.seed)
    best, best_state, bad, hist = (-1.0, 0), None, 0, []
    t0 = time.time()
    for ep in range(1, cfg.max_epochs + 1):
        fwd.train(); order = rng.permutation(len(tr)); run, nb = 0.0, 0
        for s in range(0, len(order), micro):
            ids, att, lab = collate([tr[i] for i in order[s: s + micro]], tok.pad_token_id)
            logits = fwd(ids.to(dev), att.to(dev))
            loss = lossf(logits.view(-1, logits.size(-1)), lab.to(logits.device).view(-1)) / accum
            scaler.scale(loss).backward(); run += loss.item() * accum; nb += 1
            if nb % accum == 0 or s + micro >= len(order):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
        preds = predict_docs(fwd, select_docs, tok, cfg, dev)
        f1 = float(statistic(corpus_counts(select_docs, preds)["exact"].sum(0), "micro_f1")) * 100
        hist.append({"epoch": ep, "train_loss": run / max(nb, 1), "select_micro_f1": f1})
        log(f"  ep{ep:02d} loss {run / max(nb, 1):.4f} select µF1 {f1:.2f}")
        if f1 > best[0] + 1e-4:
            best, bad = (f1, ep), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    res = FitResult(best_epoch=best[1], select_f1=best[0], history=hist, strategy=strategy, micro_batch=micro,
                    accum=accum, seconds=time.time() - t0)
    for name, docs in eval_sets.items():
        res.preds[name] = predict_docs(fwd, docs, tok, cfg, dev)
    del model, fwd, opt, sch, scaler, best_state
    return res


def fit_and_predict(cfg: TrainConfig, train_docs, select_docs, eval_sets: dict, log=print, tok=None):
    """Train with early stopping on `select_docs`; return predictions for every set in `eval_sets`.
    OOM policy: dp -> mp -> mp with smaller micro-batches (grad accumulation keeps the effective batch)."""
    import torch
    tok = tok or build_tokenizer(cfg.model_name)
    chain = strategy_chain(cfg.device_mode, torch.cuda.device_count(), cfg.batch_size)
    ooms = []
    for strategy, micro, accum in chain:
        log(f"strategy={strategy} micro_batch={micro} accum={accum} (effective {micro * accum})")
        failed = False
        try:
            res = _fit_once(cfg, strategy, micro, accum, train_docs, select_docs, eval_sets, tok, log)
            res.oom_log = ooms
            return res
        except torch.cuda.OutOfMemoryError as e:
            ooms.append(f"{strategy}/{micro}x{accum}: {str(e)[:120]}")
            log(f"  CUDA OOM under {strategy} micro={micro} -> falling back"); failed = True
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if failed:
            continue
    raise RuntimeError("OOM under every strategy in the chain: " + " | ".join(ooms))
