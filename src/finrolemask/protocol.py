"""Protocol loading, locking (Step 0), deviation log and gate bookkeeping."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from importlib import resources
from types import SimpleNamespace

import yaml

LOCK_KEY = "protocol/protocol.lock.json"
MANIFEST_KEY = "protocol/split_manifest.json"


def _ns(x):
    if isinstance(x, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in x.items()})
    return x


def protocol_text() -> str:
    return (resources.files("finrolemask") / "configs" / "protocol.yaml").read_text()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Protocol:
    def __init__(self, text: str | None = None):
        self.text = text or protocol_text()
        self.raw = yaml.safe_load(self.text)
        self.sha256 = sha256(self.text)
        for k, v in self.raw.items():
            setattr(self, k, _ns(v))

    # ---- helpers
    def max_epochs(self, fraction: float) -> int:
        return int(self.raw["tuning"]["max_epochs_by_fraction"][f"{fraction:.2f}"])

    def n_seeds(self, fraction: float) -> int:
        s = self.raw["seeds"]
        return s["at_10pct"] if abs(fraction - 0.10) < 1e-9 else s["default"]

    def seed_list(self, fraction: float):
        return [self.raw["seeds"]["base"] + i for i in range(self.n_seeds(fraction))]

    def validate(self):
        def walk(d, path=""):
            for k, v in d.items():
                if v is None:
                    raise ValueError(f"protocol blank: {path}{k} (Step 0 requires every blank filled)")
                if isinstance(v, dict):
                    walk(v, f"{path}{k}.")
        walk(self.raw)
        fr = self.raw["sampling"]["fractions"]
        assert fr == sorted(fr) and fr[-1] == 1.0
        for f in fr:
            assert f"{f:.2f}" in self.raw["tuning"]["max_epochs_by_fraction"], f"no max_epochs for {f}"
        return True

    def render_markdown(self, frozen_on: str = "(not frozen)") -> str:
        r = self.raw
        g = r["gates"]
        L = [f"# FinRoleMask protocol", "", f"Frozen on: **{frozen_on}** · sha256 `{self.sha256[:16]}`", "",
             "**Primary claim**", "", f"> {r['primary_claim'].strip()}", "",
             "## Design", "",
             f"- Gold fractions: {r['sampling']['fractions']} (sampled by document, nested, seed {r['sampling']['data_seed']})",
             f"- Seeds per setting: {r['seeds']['default']} (at 10%: {r['seeds']['at_10pct']})",
             f"- Fold rotation: {r['rotations']['scheme']}",
             f"- Dev rule: dev_select scales with the fraction; dev_eval ({r['sampling']['dev_eval_share']:.0%} of the dev fold) is fixed and used for gates",
             f"- Statistics: {r['statistics']['test']}, {r['statistics']['n_boot']} resamples, {r['statistics']['ci']:.0%} intervals",
             f"- Near-duplicate threshold: {r['near_duplicate']['threshold']} ({r['near_duplicate']['method']})",
             f"- Annotation rate: {r['cost']['annotation_minutes_per_document']} min/document (provisional)",
             "", "## Gates", "", "| Gate | Threshold |", "|---|---|",
             f"| Step 1 headroom | macro-F1 gap 100% vs 10% >= {g['step1_headroom']['min_gap_points']} points |",
             f"| Step 1 name reliance | role-swap accuracy drop >= {g['step1_name_reliance']['min_accuracy_drop_points']} points |",
             f"| Step 2 mention recall | {g['step2_mention_recall']['metric']} (IoU>={g['step2_mention_recall']['iou']}) >= {g['step2_mention_recall']['min_recall']} |",
             f"| Step 4 precision | all roles >= {g['step4_precision_all_roles']}; selling/acquired >= {g['step4_precision_selling_acquired']} |",
             f"| Step 4 coverage | >= {g['step4_coverage']} |",
             f"| Step 7 pilot | macro-F1 gain of M over B2 and B3 at 10% >= {g['step7_pilot']['min_macro_f1_gain_points']} points, CI above 0 |",
             f"| Step 9 N1 | lower 95% bound of (M@25% - B0@100%) > -{g['step9_n1']['noninferiority_margin_points']} points |",
             ""]
        return "\n".join(L)


def load_protocol(store=None, verify: bool = True) -> Protocol:
    """Load protocol.yaml. With verify=True (every notebook after Step 0) it must match the lock
    (or the last logged deviation), otherwise a silent post-hoc change would go unnoticed."""
    p = Protocol()
    p.validate()
    if verify:
        if store is None or not store.exists(LOCK_KEY):
            raise RuntimeError("No protocol lock found. Run 00_protocol_freeze first (or pass verify=False).")
        lock = store.load_json(LOCK_KEY)
        ok = {lock["protocol_sha256"]} | {d["new_sha256"] for d in lock.get("deviations", [])}
        if p.sha256 not in ok:
            raise RuntimeError(
                "protocol.yaml changed since the freeze. Log it with finrolemask.protocol.log_deviation(...) "
                f"(current sha {p.sha256[:12]}, frozen {lock['protocol_sha256'][:12]}).")
        print(f"protocol OK · frozen {lock['frozen_on']} · sha {p.sha256[:12]} · {len(lock.get('deviations', []))} deviation(s)")
    return p


def freeze(store, protocol: Protocol, extra: dict | None = None):
    if store.exists(LOCK_KEY):
        raise RuntimeError("Protocol already frozen. Use log_deviation() for later changes.")
    lock = {"frozen_on": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "protocol_sha256": protocol.sha256, "deviations": [], **(extra or {})}
    store.save_json(LOCK_KEY, lock)
    store.save_text("protocol/PROTOCOL.md", protocol.render_markdown(lock["frozen_on"]))
    store.save_text("protocol/protocol.yaml", protocol.text)
    return lock


def log_deviation(store, step: str, what: str, why: str):
    """Call AFTER editing protocol.yaml (or deciding on any other post-freeze change)."""
    p = Protocol()
    lock = store.load_json(LOCK_KEY)
    lock["deviations"].append({"date": dt.date.today().isoformat(), "step": step, "what": what,
                               "why": why, "new_sha256": p.sha256})
    store.save_json(LOCK_KEY, lock, overwrite=True)
    store.save_text(f"protocol/protocol.deviation{len(lock['deviations'])}.yaml", p.text)
    print("deviation logged:", lock["deviations"][-1])


def check_gate(store, name: str, value: float, op: str, threshold: float, unit: str = "", extra=None, save=True):
    ops = {">=": value >= threshold, ">": value > threshold, "<=": value <= threshold}
    passed = bool(ops[op])
    res = {"gate": name, "value": float(value), "op": op, "threshold": float(threshold), "unit": unit,
           "passed": passed, "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **(extra or {})}
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {value:.4g} {op} {threshold:.4g} {unit}")
    if save:
        store.save_json(f"gates/{name}.json", res, overwrite=True)
    return res
