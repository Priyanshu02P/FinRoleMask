# FinRoleMask protocol

Frozen on: **2026-12-18T06:23:03+00:00** · sha256 `cad41084dc8317f8`

**Primary claim**

> Masked role pretraining on weak labels reduces the gold annotation needed for financial entity-role extraction.

## Design

- Gold fractions: [0.1, 0.25, 0.5, 1.0] (sampled by document, nested, seed 20261217)
- Seeds per setting: 3 (at 10%: 5)
- Fold rotation: test=fold k, dev=fold (k+1) mod 5, train=other three
- Dev rule: dev_select scales with the fraction; dev_eval (50% of the dev fold) is fixed and used for gates
- Statistics: paired bootstrap over documents, 2000 resamples, 95% intervals
- Near-duplicate threshold: 0.8 (MinHash/Jaccard on 5-word shingles, lower-cased)
- Annotation rate: 10 min/document (provisional)

## Gates

| Gate | Threshold |
|---|---|
| Step 1 headroom | macro-F1 gap 100% vs 10% >= 5.0 points |
| Step 1 name reliance | role-swap accuracy drop >= 10.0 points |
| Step 2 mention recall | relaxed_recall (IoU>=0.5) >= 0.9 |
| Step 4 precision | all roles >= 0.85; selling/acquired >= 0.8 |
| Step 4 coverage | >= 0.7 |
| Step 7 pilot | macro-F1 gain of M over B2 and B3 at 10% >= 1.5 points, CI above 0 |
| Step 9 N1 | lower 95% bound of (M@25% - B0@100%) > -2.0 points |
