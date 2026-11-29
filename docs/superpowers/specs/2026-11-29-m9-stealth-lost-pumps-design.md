# M9: which real pumps only rule 100102 catches (train-only diagnosis)

Source: M8 (REPORT §16, ROADMAP item 8). On accept, both M8 variants cut FA hard by 16–20 %, but they lost 0.03–0.06 of recall_any. The M7 counterfactual on train kept DET at 160 → 160, but it used the old τ and had no naming rules. M8 refit τ for each variant. The next step pre-registered in M8:

> On train, look at the real pumps lost when 100102 is dropped, with τ refit at the same budget, and at how they differ from this rule's FA, before pre-registering one new condition.

Branch `feat/m9-diag`, cut from `main` (a93c78e).

**This step is read-only diagnosis on the TRAIN range only.**
- Accept, test and SEMI-SYN are never read.
- Detection, configs and the config hashes (9aff5e3482f2 and 53e3b662ab96) do not change, and no flag is added.

## Script
Extend `scripts/diagnose_fa.py`, or add `scripts/diagnose_stealth.py` reusing its helpers (`Stack`, `fit_stack`, `on_db_copy`, `first_matches`, `rank_auc`, `med_iqr`, `profile`). Share code; do not duplicate. `diagnose_fa`'s output must not change, except for new keys if you extend it.

### Setup
- The live stack is the same as M7 (rules, stat.robust_z, stat.cusum, ai.iforest shift 1), with τ at budget 2 from `cal_normal`.
- If the naming rules (attr) are in the live stack and cheap to include, include them as in M8 base, so that "correctly named" matches the eval. Otherwise say clearly that they are left out.

### Variants
Each variant builds its stack like `m8_variant_detectors` in `idsai/eval/experiments.py` (reuse that function), and **refits calibration and τ on cal_normal at budget 2**. Report each variant's τ.
- **base**
- **stealth_attr:** 100102 is out of F; it names only.
- **stealth_act:** rev 3, with `z_n_trades_60 >= 3`.

### Sets (train)
- **DET_base:** train REAL pumps detected by base.
- **LOST_v:** in DET_base, but not detected by variant v, for v in (attr, act).
- **KEPT_v:** DET_base minus LOST_v.
- **FA102:** base train FA episodes on `train_normal` days where 100102 has the smallest p at the peak-F row (the M7 "rule layer" driver; check that it is 100102 specifically).
- **FA102_gone_v:** the FA102 episodes that vanish under v.

### For each LOST_v (and KEPT_v, FA102, FA102_gone_v)
1. **Counts.** Also report each count as a share of DET_base.
2. **Why it is lost, per pump.** Give:
   - peak F/τ under base, and the best F/τ_v under v in the same match window;
   - which detector had the smallest p at the base peak;
   - whether rule 100102 fired;
   - under v, how far below τ_v it ends (the ratio).

   Split into:
   - (a) lost because 100102 was the only layer under τ;
   - (b) lost because τ_v rose while the other layers stayed the same;
   - (c) other.
3. **Feature values at onset, median and IQR.** Use the M7 feature list, plus `z_n_trades_60`, and any input feature of rule 100102's conditions (read `configs/signatures.yaml`).
4. **Separability.** Compute `rank_auc` of LOST_v vs FA102 for each feature, and of LOST_act vs FA102_gone_act. List the features with AUC ≥ 0.70 or ≤ 0.30.
   - This is descriptive. With small n, print n next to every AUC, and never claim significance.
5. **Context.** Give:
   - UTC hour;
   - day volatility rank;
   - pump source (Sapienza or Hu);
   - symbol.

   Say whether the lost pumps cluster.

## Pre-registered candidate (written at the end, from train only)
- From the tables, the head (not the script) writes **at most one** new single condition for rule 100102. It is written as a rev 4 idea in REPORT §17: a feature, a direction and a threshold, picked from train quantiles.
  - It must be justified by LOST vs FA102 separation on train.
  - Or the head concludes "no clean condition: stop here".
- Do not implement it. Evaluating it on accept would be a later step (M10), under the same discipline.

## Output
- A compact printed table, and JSON written with `--out` outside `data/` (the head uses `scratchpad/m9/m9_diag.json`).
- The runtime is in minutes, maybe up to about an hour with 3 refits. If memory is tight, re-fuse one variant at a time and free each frame, as M7 does.

## Tests
- Unit tests on synthetic arrays and stubs for any new pure helpers: the lost/kept split, the reason classifier (a/b/c), and AUC with n.
- Tests never touch the real `data/app.duckdb`.

## Write-up (head, after the run)
- `docs/REPORT.md` §17 "M9 pump ที่กฎ 100102 จับได้คนเดียว (train)", in Thai: tables, 3–5 observations, the candidate or a stop, and limitations.
- `docs/ROADMAP.md`.
- Copy this spec to `docs/superpowers/specs/` with a results section.

## Rules
- Wording: "ความผิดปกติทางสถิติ". Never call p or F a probability. No accuracy metric. Accuse no one.
- Never commit `data/`, `models/`, `.claude/` or `.superpowers/`. Never use `git add -f`.
- Ruff must be clean. The full suite `-m "not network and not slow"` must be green (the head runs it).

## ผล / Results (29 Nov 2026, `scripts/diagnose_stealth.py`, train only, seed 0, budget 2)
One run (953 s): config_hash 53e3b662ab96, split 7fb702a841c5. The stack is the M8 base with the M3 naming rules (`attr.100191`, `attr.100591`), so "correct" matches the eval. Accept, test and SEMI-SYN were not read. Write-up: REPORT §17.

| variant | τ | τ / τ base | DET (of 183) | LOST | correct | correct lost | FA (train normal) | FA102 gone (of 157) |
|---|---|---|---|---|---|---|---|---|
| base | 2.904 | 1.000 | 160 | – | 156 | – | 385 | – |
| stealth_attr | 2.904 | 1.000 | 160 | 0 | 156 | 0 | 216 | 151 |
| stealth_act | 2.904 | 1.000 | 162 | 0 | 158 | 0 | 264 | 130 |

- FA102 = 157. Among FA whose smallest p at the peak is a rule, that rule is 100102: 157, 100601: 28, 100104: 4. M7's 188 counted the rule layer driving F instead.
- **No train pump is lost under either variant.** So the a/b/c split is empty, and no LOST vs FA102 AUC can be computed (n = 0). Every DET_base pump has another layer over τ in its match window. 100102 fired in the match window of 38 of 160 pumps, but it is never the min-p detector at a DET peak (robust_z 87, 100104 49, iforest 23, 100601 1). Correct naming is unchanged (stealth_attr 156 → 156, through `attr.100102`). This is consistent with M7's 108 → 89, which was counted without naming rules. stealth_attr's FA of 216 equals the M7 counterfactual.
- **Why τ is identical (likely, not confirmed against the data):**
  - `fit_threshold` picks τ among the observed cal F values.
  - Conformal p is k/(n+1), so F is a step function.
  - If the budget-2 boundary on cal falls on an F level set by a detector other than 100102, τ stays the same. That holds as long as dropping or changing 100102 does not move the episode count at that level, or at the next level down, across the budget.
  - The script does not record which detector sets that boundary.
  - stealth_act's +2 DET is probably because rev 3 fires less on cal, so its fired rows get a lower p, and so a higher F, than rev 1 (not checked per pump).
- **Descriptive contrast, DET_base vs FA102 at onset (medians):**

  | feature | DET_base | FA102 |
  |---|---|---|
  | z_n_trades_60 | 4.07 | 1.81 |
  | z_rush_60 | 5.08 | 1.99 |
  | z_quote_vol_60 | 2.91 | 1.24 |
  | ret_60 | 0.06 | 0.01 |
  | cusum_ret | 9.50 | 0.54 |
  | cusum_imb | 2.06 | 11.44 |

  | | DET_base | FA102 |
  |---|---|---|
  | layers over τ at the peak (1 / 2 / 3) | 38 / 77 / 45 | 155 / 2 / 0 |
  | peak F/τ | 1.77 (saturated) | 1.09 |
  | onset hours (UTC) | 12–21 only | spread over the day |

  This contrast is not a gate, and it was not chosen against LOST, since LOST is empty.
- **Conflict with M8.** M8 lost 0.03–0.06 recall_any on accept (about 3–5 of 94 events) and 0.01–0.03 on test. Possible explanations, unproven:
  - train pumps are stronger (saturated F, several layers);
  - the periods differ;
  - accept's n is small.

  Accept and test are not opened to look at which pumps were lost, because that would turn them into tuning sets.
- **Pre-registered candidate: none.** There is no clean condition from train, so the 100102 line stops here. The live stack stays base (no `chief.stealth`; hashes 9aff5e3482f2 and 53e3b662ab96 unchanged).
- **Limitations:**
  - one seed;
  - train only;
  - 2018–19 BTC pairs vs live USDT 2026;
  - the hour pattern may be a label artefact (DET hour is taken at the first matched episode onset);
  - F saturates at the p-value resolution;
  - iforest scores its own fit rows.

  p and F are statistical anomaly scores, not probabilities.
- Review follow-ups (dd4f774):
  - the FA102 filter and the FA102_gone overlap are now the pure helpers `fa102_indices` and `gone_indices`, with unit tests;
  - the variant progress print flushes;
  - the reason (a) docstring now says F_v includes rev 3 for stealth_act.
