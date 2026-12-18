# FinRoleMask

Utility library + one-purpose notebooks for the FinRoleMask research plan (Steps 0-2).

## Layout
```
src/finrolemask/            library (+ configs/protocol.yaml = the Step 0 protocol)
notebooks/
  00_protocol_freeze/            00_protocol_freeze.ipynb            results/
  01a_b0_learning_curve/         01a_b0_learning_curve.ipynb         results/
  01b_role_swap_build_pairs/     01b_role_swap_build_pairs.ipynb     results/
  01c_role_swap_eval/            01c_role_swap_eval.ipynb            results/
  02_mention_finder_recall/      02_mention_finder_recall.ipynb      results/
tests/                      PYTHONPATH=src pytest -q tests
```
Each notebook writes only to its own `results/` and reads the other notebooks' `results/` folders.

## Kaggle workflow
1. Push the repo; set `GITHUB_USER_REPO` in each notebook's setup cell (private repo: Kaggle secret `GITHUB_TOKEN`).
2. Run a notebook, download `/kaggle/working/finrolemask/notebooks/<name>/results`, put it at the same path in your repo, commit.
3. Order: 00 (commit its results first: every other notebook needs the lock) -> 01a, 02 -> 01b (edit pairs.csv, see its first cell) -> 01c (needs 01a and 01b results committed).

## Hardware policy (modeling.py)
DataParallel on both GPUs -> on CUDA OOM, model parallel (`device_map="balanced"`) -> smaller micro-batches with gradient accumulation (effective batch constant). fp16 autocast lives inside the forward so DataParallel threads use it.
