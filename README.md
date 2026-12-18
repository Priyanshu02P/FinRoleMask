# FinRoleMask

Utility library + one-purpose notebooks for the FinRoleMask research plan (Steps 0-2).

## Layout
- `src/finrolemask/` library (pip-installable from git). `configs/protocol.yaml` = the Step 0 protocol (all blanks filled).
- `notebooks/` one experiment per notebook:
  `00_protocol_freeze` · `01a_b0_learning_curve` · `01b_role_swap_build_pairs` · `01c_role_swap_eval` · `02_mention_finder_recall`
- `tests/` `PYTHONPATH=src pytest -q tests` (metrics, splits, tokenisation/chunking, markup, detector, store, lock).

## Kaggle setup
1. Push this repo; replace `YOUR_USER` in the `REPO` line of the setup cell.
2. Create a private HF *dataset* repo for results. Kaggle -> Add-ons -> Secrets: `HF_TOKEN` (write), `HF_RESULTS_REPO` (`user/repo`).
   Notebooks read/write all outputs there, so nothing is copied by hand and long grids resume across sessions.
3. Run order: 00 -> 02 and 01a (any order after 00) -> 01b (edit pairs) -> 01c.

## Hardware policy (modeling.py)
DataParallel on both GPUs -> on CUDA OOM, model parallel (`device_map="balanced"`) -> smaller micro-batches with gradient accumulation (effective batch constant). fp16 autocast lives inside the forward so DataParallel threads use it.
