# Plan: what zarbor adds next, and what it never will

**Status 2026-12-15.** Milestones 1-4 have shipped in part or whole (each section's
**Progress** line says what); 5 and 6 are not started. Section 7: R0-R4 done, R5 open. Section 8
(the family): F0-F5 done (version 0.7.0); what is left there is the LATER table and "Open work in
the parts". Nothing is active. Each milestone ends with its own
verification, docs and a pushed commit; a milestone is done when its "Done when" list holds,
not when the code compiles.

## Purpose

Fast, verified, hackable tree and linear models for tabular data, as one static binary: for
the owner's own modelling, and as an independent second model in blends. Like the CSV parser,
it is excellent at a defined job and does not try to be everything. Every feature must either
change what a model can learn or help the user improve one; features that only connect zarbor
to other systems are out of scope (below).

## Order

| # | Milestone | Why it matters | Size |
|---|---|---|---|
| 1 | Multiclass | zarbor cannot attempt a 3+-class problem at all today (`MulticlassNotSupported`) | large |
| 2 | Feature importance and SHAP | shows where feature work pays off; features beat tuning by far in past competitions | medium |
| 3 | Sample weights, class weights, starting scores, continued training | rows of unequal importance, imbalanced classes, offsets and stacking; before 4 so every new loss gets them from the start | medium |
| 4 | More losses + more metrics, and choosing the early-stopping metric | training and stopping on what the task is scored by | medium |
| 5 | Monotonic constraints | known-direction effects: better generalisation on small data, required in regulated work | small |
| 6 | Two cheap regularisers: `path_smooth`, `extra_trees` | LightGBM users' tools against overfitting on small or noisy data | small |

Items 3 (class weights onward), 4 (metrics) and 6 were added after a full inventory of the
four reference libraries on 2026-10-08: weights and offsets were in every library's top five
missing items for results.

Size is the number of subsystems touched, not a time estimate. Durations are not given until
a milestone's first stage has been measured.

Shared rules for every milestone, from how zarbor is already kept honest
(docs/correctness.md section 5):

- **Exact parity first.** Where a reference computes the same thing, extend
  `zarbor/parity/parity.py` in the checks repository (zchecks; synthetic data, every value its own bin) until predictions agree
  row for row within 1e-6. Where randomness differs, compare hold-out results over seeds.
- **Settings at their extremes.** Every new knob is tested at its minimum and maximum with the
  mechanism asserted, and every new test is mutation-checked (break the code, watch it fail).
- **Threads.** Anything parallel is tested at 1, 3 and 16 threads, bit for bit.
- **Old models keep working.** A model-format bump keeps every older version loadable.
- **Docs.** guide.md gains the settings; correctness.md gains the parity rows; the arena gains a
  row where a reference exists.
- **Task setting or tuning knob.** Every new setting is classified in guide.md as one or the
  other. A task setting (the loss, weights, constraints, offsets) is chosen from the problem and
  never searched. A tuning knob gets a default that is safe without tuning and, if it moves
  results, a range in `tune`'s default search space.

---

## 1. Multiclass

**Goal.** `--objective=softmax` for every algorithm: one probability per class, classes taken
from the label (strings or integers), as now for binary.

**Design.**
- *Boosting (depthwise, lossguide):* K trees per round, one per class, each fitted to that
  class's softmax gradient `p_k - y_k` and hessian `p_k (1 - p_k)` (times 2 in XGBoost's form;
  check which each reference uses). This is what XGBoost `multi:softprob` and LightGBM
  `multiclass` do. Histograms and splits are unchanged: the builder already grows a tree from
  any gradient pair.
- *Symmetric (CatBoost):* CatBoost's `MultiClass` grows ONE tree per round with a vector of K
  values per leaf, scoring splits over all classes together. That needs vector leaves and a
  multi-dimensional cosine score: a separate stage (1c), after 1a/1b are proven.
- *Linear:* multinomial logistic regression (softmax over K weight vectors), the model
  scikit-learn's `LogisticRegression` fits by default for K > 2. L-BFGS already handles the
  binary case; the parameter vector grows K-fold.
- *Random forest:* K-output regression trees (`g = -onehot(y)`, leaves average the one-hot
  vector) give class frequencies per leaf, which is what scikit-learn's forest averages.
  Like the symmetric case this wants vector leaves, so it comes with 1c.
- *Labels:* `label_encoder.zig` stops refusing K > 2 and stores all classes (sorted, as now).
- *Model format v6:* each tree records its class; a vector-leaf tree records K values per leaf.
- *Metrics:* multi-class log loss and accuracy; early stopping on log loss.
- *Output:* `predict` writes K probability columns named by class (and optionally the argmax).

**Stages.** 1a boosting + labels + format + metrics; 1b linear; 1c vector leaves (symmetric
trees, then the forest).

**Progress.** 1a done 2026-10-08: depthwise and lossguide boosting, labels (text and integer),
model format 6, multiclass log loss and accuracy, `predict`/`cv`/`tune`, stratified folds;
exact parity with XGBoost and LightGBM. 1b done 2026-10-08: multinomial logistic regression
(both solvers, L1 and L2), objective equal to scikit-learn's at the optimum. Refused for now
with softmax: GOSS, linear leaves (their multiclass rules are unchecked), `scale_pos_weight`,
symmetric trees and the forest.

**Done when.**
- XGBoost `multi:softprob` and LightGBM `multiclass`: exact parity on a synthetic 4-class set.
- scikit-learn multinomial logistic: objective equal at the optimum, as for binary.
- CatBoost `MultiClass` (1c): exact parity with sampling off; scikit-learn forest: hold-out
  log loss in the same family as today's binary forest comparison.
- A binary file trained before v6 still loads and predicts byte-identically.
- Arena: a multiclass dataset joins the benchmark (one with no licensing problem).

## 2. Feature importance and SHAP

**Progress.** Done 2026-10-08 (model format 7, `zarbor explain`): every "Done when" item below
holds, plus a brute-force Shapley check (all feature subsets) in the unit tests. Not covered:
linear leaves and CatBoost combinations (refused with a reason).

**Goal.** `zarbor explain` reports, per feature, how much the model uses it, and per row, how
much each feature moved that row's prediction.

**Design.**
- *Gain and split count:* summed over every split node. Needs each node's gain stored at
  train time (the builder computes it and throws it away).
- *SHAP:* TreeSHAP (Lundberg et al., 2018), exact and polynomial-time for tree ensembles. It
  needs each node's *cover* (training hessian or row count reaching it), which the model file
  does not store today. Same format bump as gain (v7, or shared with v6 if 1a has not shipped).
  Linear models: SHAP is `coef * (x - mean)` exactly, on the binned design.
- *Symmetric trees:* expanded to the same node form, so the same TreeSHAP applies.
- *Output:* a ranked importance table on stdout; `--shap=FILE` writes one column per feature
  plus the bias, which sum to the raw prediction.

**Done when.**
- Every row's SHAP values sum to its raw prediction (to f32 rounding): a property test.
- XGBoost `pred_contribs=True` on the parity trees: equal within 1e-6, because zarbor grows
  the same trees. LightGBM `pred_contrib=True` likewise. CatBoost `ShapValues` on symmetric
  trees likewise.
- Gain importance equals XGBoost's `total_gain` on the parity trees.

## 3. Sample weights, class weights, starting scores, continued training

**Progress.** Sample weights done 2026-10-08 for every model: exact XGBoost, LightGBM and
CatBoost parity (CatBoost plain, ordered and with target statistics), scikit-learn's linear
objectives. Balanced class weights done the same day (scikit-learn's definition, weighted
counts as in 1.9). Starting scores (`--init-col`, boosting only) done the same day, exact
against all three libraries. Continued training (`--init-model`) done the same day: 100 + 100
rounds equals 200 byte for byte without randomness (depthwise, lossguide, softmax, symmetric).
Milestone 3 complete.

**Goal.** `--weight-col=NAME`: a column giving each row's weight (dropped as a feature, like
`--split-col`). `--class_weight=balanced` (or explicit per-class weights). `--init-col=NAME`:
each row's starting raw score (XGBoost `base_margin`, LightGBM `init_score`, CatBoost
`baseline`). `--init-model=M.zm`: keep boosting from a saved model.

**Design.** A weight multiplies the row's gradient and hessian, which is how XGBoost, LightGBM
and CatBoost apply it, so splits, leaf values and `min_child_weight` follow automatically.
Separately: the base score becomes a weighted mean; metrics (AUC, log loss, RMSE) become
weighted; the linear loss is weighted; the forest's bootstrap draws by weight as
scikit-learn's `sample_weight` does; GOSS and MVS sample on weighted gradients (check each
reference's exact rule). Open question to settle by reading CatBoost's source, not guessing:
whether its target statistics (CTRs) count rows by weight.

*Class weights* are sample weights computed from the label (balanced: `n / (K * n_k)`, as
scikit-learn defines it), so they cost nothing once weights exist. *Starting scores* replace
the base score row by row: the trees fit what is left, which is how an exposure offset
(`log(exposure)` under Poisson) or stacking on another model's output works. *Continued
training* loads a model, recomputes its raw scores on the training rows, and adds trees; the
binning schema must come from the loaded model so old and new trees agree.

**Done when.** Exact parity with weights for XGBoost, LightGBM (including a weighted GOSS
case) and CatBoost; `base_margin` / `init_score` parity with XGBoost and LightGBM; a model
trained 100 rounds then continued 100 equals a 200-round model where the references agree
that it should (no sampling); scikit-learn's weighted logistic and forest in family; all weights 1 gives
byte-identical models to no weight column; weight 0 is identical to dropping the row
(a property test).

## 4. More losses, and the early-stopping metric

**Progress.** Losses done 2026-10-08 (model format 8): `absolute_error` and `quantile` follow
LightGBM rather than XGBoost (both re-fit leaves to a residual percentile; LightGBM's weighted
percentile is the one with a written rule), `pseudo_huber` and `poisson` follow XGBoost; exact
parity for all four. Flags as built: `--quantile_alpha`, `--huber_slope`. Each loss reports and
early-stops on its own metric. Not yet: the linear model's huber and poisson, and these losses
under symmetric trees (refused). `--eval_metric` done the same day: 12 metrics (`auc`, `aucpr`,
`logloss`, `error_rate`, `accuracy`, `mlogloss`, `rmse`, `mae`, `r2`, `pinball`, `mphe`,
`poisson_nloglik`) drive early stopping, the validation log, `cv` and `tune`; early stopping
matches XGBoost's for every metric it shares, average precision and R² match scikit-learn.
Milestone 4 complete except the linear model's huber and poisson losses.

**Goal.** Losses for the common regression cases, and early stopping on the metric the task
is scored by.

**Design.**
- `absolute_error` (MAE): gradient is the sign of the residual; leaves are re-fitted to the
  median residual of their rows (XGBoost's `reg:absoluteerror` line search). Without the
  re-fit, results are poor; it is part of the loss, not an option.
- `huber` (`--huber_delta`): XGBoost's `reg:pseudohubererror`.
- `quantile` (`--alpha_quantile`): pinball loss with per-leaf quantile re-fit, XGBoost's
  `reg:quantileerror`; predicts a chosen percentile, so two runs give a prediction interval.
- `poisson`: log link for counts (XGBoost `count:poisson`, including its default
  `max_delta_step` of 0.7, which matters).
- `--eval_metric=NAME` for early stopping and reporting: auc, logloss, rmse, mae, quantile
  loss, poisson deviance, multiclass log loss, accuracy, PR-AUC (average precision), error
  rate at a threshold, R². Adding a metric is one function in
  `metric.zig`: the "custom metric" story is that zarbor is meant to be edited.
- Linear: absolute error and quantile have no smooth optimum, so the linear model takes only
  the smooth losses (huber, poisson); the others are refused with a clear error.

**Done when.** Exact parity with XGBoost for each loss on synthetic data (and LightGBM's
equivalents where they compute the same thing); each metric checked against scikit-learn's;
early stopping on each metric stops where XGBoost's does.

## 5. Monotonic constraints

**Goal.** `--monotone=age:+1,price:-1`: predictions never decrease (or increase) as that
feature grows, all else equal.

**Design.** XGBoost's method, which LightGBM's default ("basic") matches: a split on a
constrained feature is rejected if its children's values are out of order, and each child
inherits bounds that keep the whole subtree consistent. Depthwise and lossguide trees only;
numeric features only (a constraint on a categorical is refused). Symmetric trees: CatBoost
has its own method; out of scope until someone needs it.

**Done when.** Exact parity with XGBoost `monotone_constraints` on synthetic data; a property
test sweeps each constrained feature across its range for many rows and finds no violation;
the constraint at both signs and on several features at once.

## 6. Two cheap regularisers

**Goal.** LightGBM's `path_smooth` and `extra_trees`.

**Design.**
- `path_smooth`: a leaf's value is shrunk toward its parent's, more strongly when the leaf has
  few rows (LightGBM's formula, `serial_tree_learner.cpp`/`feature_histogram.hpp`). It also
  changes split gains, so it is in the split scorer, not only the leaf output.
- `extra_trees`: each feature tries one random threshold per node instead of the best one,
  from a seeded stream that does not depend on threads.
- Both are tuning knobs: off by default, and in `tune`'s default space.

**Done when.** Exact parity with LightGBM for `path_smooth`; `extra_trees` in family with
LightGBM's (hold-out over seeds), plus a test that the chosen threshold is random but
reproducible at 1, 3 and 16 threads.

---

## 7. Run records and inspection (2026-12-01)

**Status 2026-12-01: R0-R4 done (R0's format sign-off open); R5 next.** The owner said "continue"
on the outline, recording on by default. The format as built is in [docs/runs.md](runs.md),
which is the source of truth; the design below is the plan as agreed, with what changed while
building noted under it. Shared by zarbor and zneuro: the modules live here (zneuro already
depends on zarbor), zneuro's side is its plan's section "Run records" (R4).

**Owner.** "Each tool needs to output this SHAP / summary of weights as a CSV or other
document that's easy to put thousands of details on. After training, it creates this
document, each training creates its own unique result. Even after 100 trainings it's
probably still a tiny amount of data but still very important for comparison." And: "I want
to be able to reverse engineer what my tools are doing", with reminders that the tools exist.

**Goal.** Every training (zarbor `train`, `cv`, `tune`'s winner; zneuro `train`, `tablecv`)
leaves a run record by default: what was trained, on what, how it scored, and what it relies
on, measured **out of sample** first. A hundred records from both tools read as one table.

**Design.**
- *Where:* a folder `runs/` next to the saved model (`--save`, `--out`), else in the working
  directory; `--runs=DIR` moves it, `--no-record` turns it off. Kaggle work keeps its records
  in `~/workspace/kaggle/work/<competition>/runs/`, never in a repository.
- *Run id:* `YYYYMMDD-HHMMSS-<tool>-<8 hex>`, the hex a hash of settings, data hash and seed,
  so two runs never share a folder and identical runs can be recognised.
- *Files in `runs/<id>/`* (CSV, one header line, long format where it grows with the model so
  runs concatenate without reshaping):

  | File | One line per | Columns |
  |---|---|---|
  | `run.csv` | setting or result | `run_id,key,value`: tool, version, commit, data path and sha256, label, every setting, seed, rows, seconds, scores (train, holdout or out-of-fold) |
  | `features.csv` | raw column x measure | `run_id,column,input,measure,value,sd,sample`: `sample` = `in` or `out`; measures `gain`, `cover`, `splits` (trees), `w1_abs`, `w1_l2` (network, first layer), `shap_mean_abs`, `perm_drop` |
  | `shap.csv` | row | `run_id,row,id,fold,sample,label,pred,bias,<one per raw column>`: values in the model's raw score, summing to `pred` |
  | `predictions.csv` | row | `run_id,row,id,fold,sample,label,pred`: out-of-fold or holdout |
  | `weights.csv` (network only) | first-layer weight | `run_id,input,column,neuron,value` |

  And `runs/index.csv`, appended once per run: id, tool, the main settings, scores.
- *SHAP per raw column for both:* the network's encoded inputs (`Sex=female`, `Age:empty`)
  are summed back to the column they came from, so both tools answer the same question.
  `features.csv` keeps the encoded input in `input` where it applies.
- *Which rows:* out of sample by default (the holdout of `train`, every row out of fold for
  `cv`/`tablecv`); `--record-shap=out|all|off` and a row cap for big tables.
- *One home:* `src/record.zig` (the format, the writer, the index), `src/inspect.zig`
  (model-agnostic permutation importance and sampling SHAP through a `predict` callback).
  zarbor's exact TreeSHAP stays in `explain.zig`; zneuro imports `record` and `inspect`.

**Changed while building (2026-12-01).**
- `shap.csv` is long (`run_id,row,id,fold,output,column,value`, plus a `(bias)` column), not
  one column per raw column: runs with different columns (a `--drop`, another tool) then
  still concatenate. `predictions.csv` gained `output` (the class under softmax) and `raw`
  (the score SHAP sums to).
- `features.csv` for networks: `w1_abs` only (`w1_l2` dropped: it ranks the same).
- The fingerprint hashes the tool, the data's sha256 and every flag except output paths and
  thread counts, in any order; the seed is one of those flags.
- `--record-shap=out|off` (no `all`), `--record-shap-rows=N` (default 5000), and
  `--record-perm=N` shuffles (default 5). `--id-col` carries an id column into the per-row
  files.
- A run that fails still writes `run.csv` (`status=failed`) and an index line (`sample` =
  `failed`): what was tried.
- R3's check is against exact interventional Shapley values (every subset), not TreeSHAP:
  TreeSHAP is path-dependent, so it differs from any interventional estimate on correlated
  columns, and a tolerance against it would test the data, not the code.
- `--init-model` / `--init-col` runs record `run.csv` only: the fitted model alone lacks the
  starting scores, so its per-row files would be wrong.
- Not built: `tune` writes no record (train its winner).
- The record flags and the id column (`record.Flags`, `record.Ids`) live in `record.zig`, so
  zneuro takes the same ones; `weights.csv` gained `fold` and `network` (an ensemble's
  member). Networks also get `w1_abs_mean`: the per-column `w1_abs` sum grows with a text
  column's values (Titanic's Cabin, ~149 inputs, summed 1027 against Sex's 21).

**Phases.**

| # | What | Done when | Status |
|---|---|---|---|
| R0 | Catalog: "Inspecting a model" in both READMEs (question, command, in or out of sample); this format written up in `docs/runs.md` | every listed command runs on Titanic as written; owner signs off the format | done 2026-12-01: both READMEs and docs/runs.md, every command run on Titanic. Format signed off by the owner 2026-12-15 (read as a page; the error map's `--page` goes with the HTML removal) |
| R1 | `record.zig`; zarbor `train` and `cv` write `run.csv`, `predictions.csv`, `index.csv` | two trainings make two folders and two index lines; same settings with another seed, another id; test | done 2026-12-01: `src/test/record_test.zig` (folders, suffix in the same second, index, quoting, fingerprint order-free and sensitive to settings and data); golden masks the `record` line (72/72) |
| R2 | zarbor `features.csv` (gain, cover, splits) and `shap.csv` (TreeSHAP) on out-of-sample rows | each row's SHAP sums to its prediction; the gain equals `zarbor explain`'s | done 2026-12-01: Titanic cv record, all 891 out-of-fold rows sum to `raw` within 1.3e-5; `train` record's gain equals `zarbor explain --model` to every printed digit |
| R3 | `inspect.zig`: permutation importance (repeats, sd) and sampling SHAP, any model | sampling SHAP within noise of exact all-subset Shapley values; sums exact; an unused column exactly 0 | done 2026-12-01: `src/test/inspect_test.zig` (exact SHAP = coefficient x distance from the background mean; sampling within 0.08 at 4000 orders, sums to 1e-9; permutation 0 for an unused column, linear column ~8 var); mutation (a shifted column index) caught. zarbor records `perm_drop` with it |
| R4 | zneuro `train` and `tablecv` write the same files plus `weights.csv` (zneuro plan) | Titanic: a record from each tool; Name and Ticket near zero out of sample | done 2026-12-01 (zneuro plan, R4), with one check not as expected: Name 0 exactly, Ticket +0.028 ± 0.014 (shared tickets carry group survival). Network SHAP sums to the log-odds within 4e-15 on all 891 rows |
| R5 | Reading many runs: `zarbor runs DIR` (summary table, best per setting, spread over seeds) and a comparison page (private Artifact) reading `runs/` | 100 runs of both tools on Titanic shown on one page | |

**Not in this section:** tuning either model; Python checks (zchecks, only if the owner asks).

---

## 8. One model-training family: base, trees, neurons, compare (2026-12-01)

Owner (after an audit of zneuro and its use of zarbor): "Split all the
shared base items off as their own modules. The engines are individual to
their tasks." Then: "I'd think of having zneuro listed under or next to
zarbor as a part of the same 'model training' network. They all kind of
process the same things. And ideally you would always compare them to
each other, not one on its own." Chosen by the owner: **one repository,
zarbor grown into it**; zneuro moves in with its whole history, as
`neurons` (owner's name for the network engine).

Trees and networks share nothing inside the model; they share everything
around it: reading a table, dealing folds, run records, SHAP and
permutation, the error map, a thread pool. Those become base modules,
each importing only `std` and other base modules, so a record, a fold
split or an error map is the same whichever engine made it, and every
table can be run on every engine by default.

Layout (packages; each arrow is a path dependency inside the repository):

| Part | Where | Depends on |
| --- | --- | --- |
| base | `src/base/`, each module exported by name from the root `build.zig` | std |
| trees | the root package as today (`src/`); still exports module `zarbor`, so zscour and zvklab (pinned to older commits) keep working | base |
| neurons | `neurons/` (today's zneuro, own `build.zig` and `build.zig.zon`) | the root package (base), zstrata |
| compare | `compare/` (new) | the root package, neurons |

The root never depends on neurons, so building trees fetches no GPU stack.

Base modules:

| Module | From | Imports |
| --- | --- | --- |
| `pool` | `src/pool.zig` (moved 2026-12-01: `src/base/pool.zig`) | std |
| `csv` | `src/csv.zig` + `vendor/zsift` (moved 2026-12-01: `src/base/csv.zig`; zsift its own base module) | pool, zsift |
| `folds` | `assignFolds` out of `src/cv.zig` (the rest of cv is the tree engine's) (moved 2026-12-01: `src/base/folds.zig`, with `assignGroupFolds`) | std |
| `record` | `src/record.zig`, plus a reader (today only in zneuro's errors_records) (moved 2026-12-01: `src/base/record.zig`, reader in) | csv |
| `inspect` | `src/inspect.zig` (moved 2026-12-01: `src/base/inspect.zig`) | std |
| `errors` | zneuro `src/errors.zig` (groupings of out-of-fold mistakes: z, explains) | std |
| `errmap` | zneuro `src/errors_records.zig` + `errors_page.html` (report, errors.csv, heatmap page from records) | csv, record, errors |

The engines: trees (booster, forest, linear, tree, split, hist, cv's
training part, tune, explain's TreeSHAP) in the root; networks, their
table encoding, hubs and `runrec`'s network side in `neurons/`.

Owner, the same day: "zscour belongs in zarbor. Now this is getting rather
large and complicated. It needs to be mapped meticulously." zscour joins
as the **audit** part (`audit/`).

**The map: [FAMILY-MAP.md](FAMILY-MAP.md).** Every one of the 168 Zig
files of zarbor, zneuro and zscour with what it does, where it goes and
what happens to it; 14 duplicates or overlaps, each given one home; the
conventions that differ; decisions D1-D9 for the owner; and the order of
work F0-F5 with each step's done-check. The map holds the detail; this
table holds the status only.

| # | What (detail in the map) | Status |
| --- | --- | --- |
| F0 | The map; the owner's decisions D1-D4 | done 2026-12-01: zscour relicensed to LGPL (D1), one binary per part with one argument style (D2), pool and sort by measurement (D3), metrics into base (D4); D7 and D8 decided the same day (see F5); D5 and D9 wait; D6 and D10 became LATER-D6 and LATER-D10 |
| F1 | zneuro into `neurons/`, zscour into `audit/`, with their history | done 2026-12-01 on branch `family-f1`, merged into `main` 2026-12-14 (owner): histories kept (`git log -- neurons/` 102 commits, `-- audit/` 18, rewritten copies by git-filter-repo, sources untouched); both depend on the root by path; audit relicensed LGPL (18 SPDX headers, COPYING.LESSER, README, prior-art). Identical output: audit's text and HTML reports byte-identical to zscour's on two Spaceship tables (adversarial validation included); neurons' tablecv (plain, Fourier 4), hubgroups, and errors report, errors.csv, page, predictions, SHAP, weights, features identical to zneuro's (run ids aside); root tests, golden 72/72, neurons tests, every experiment, capability, audit tests all pass |
| F2.0 | the router (`router.zig`), one package with lazy zstrata, data out of git into `~/workspace/zarbor-data/`, `zig build check` (map: "The router, one build, and no data in git") | F2.0a done 2026-12-01 (branch `family-f1`): `router.zig` (modules, programs, third party, repo files, locations, secrets by variable name); one `build.zig` and `build.zig.zon` (zstrata 0.2.0, lazy, only when the repository is built itself; audit moved from zstrata 0.1.0 to 0.2.0); neurons' and audit's own build files removed, their steps now `neurons-*`, `audit-*`, plus `test-all`; audit's mutation tool calls `audit-test`. Checked: test, golden 72/72, test-all, neurons-capability, neurons-experiments, audit-test, check, an audit mutation killed and restored; audit reports byte-identical to zscour's, neurons' scores, records and error map identical to zneuro's (only a seconds column differs). F2.0b done 2026-12-01: `~/workspace/zarbor-data/` made (README inside); moved there, not deleted: the golden fixture and its 72 expected outputs (`fixtures/golden`), 16 neurons histories and 8 page data files (`results/neurons/docs/...`, pages copied beside them), bench results and the arena scoreboard (`results/trees`), the Titanic archive (`archive/`), the empty `~/workspace/kaggle` (its README kept); git no longer tracks them and `.gitignore` keeps data out. Programs find locations **when they run** (`router.locate`): build-time paths were wrong because Zig caches the build's configuration by content and ignores a changed environment variable (found when `ZARBOR_FIXTURES` had no effect). golden checks the fixture's sha256 (router.zig) and refuses a missing or wrong one (both tested); `ZARBOR_RESULTS` sends a neurons history elsewhere at once (tested). All checks pass, outputs identical. F2.0c done 2026-12-01: `tools/rules.zig` (in router.zig `family_tools`), run by `zig build check` and `zig build rules`, with its own unit tests: (1) a path import never leaves its part, (2) router.zig holds no home path, email, password word (in code) or key-shaped string, (3) git tracks only code and documents. Planted once each, all three caught with file and line (a `../../src/csv.zig` import in neurons, a fake `ghp_` token in the router, a tracked CSV), then removed. **F2.0 done** |
| F2 | base modules; the duplicates removed | begun 2026-12-01: `inspect` in `src/base/` (d0b1705), all checks and identical outputs pass. `zig build test-tsan` data races checked: **older than the move**, timing-dependent (same test binary run 6 times: 53b9c6c, before the move, 1 run of 6 with 3 races; family-f1 2 of 6; one `zig build` run happened to be clean before and to race after). Same signature both sides: `csv.RangeSink.put` grows an ArrayList on a worker thread, std `SafeAllocator.remap` lets `PageAllocator` move the block with `mremap`, then writes the footer (`AllocFooter.populate`) or copies at an address another thread's freed block had. The kernel orders the two; the sanitizer does not see `mremap`, so it reads as a race (address reuse). Treated as a false alarm in std, not ours; tsan runs need repeats before a race counts. `pool` in `src/base/` (34 imports in 33 files now by name; the micro benches use the same base module): test, golden 72/72, test-all, neurons-capability, neurons-experiments, audit-test, check, bench-barrier pass, verify.sh IDENTICAL. `csv` in `src/base/` with zsift as its own base module `zsift` (stays at `src/vendor/zsift`, imported by name by csv, its test and audit); audit's identical copy deleted (duplicate #1 gone); 13 importers by name; same checks pass, verify.sh IDENTICAL. `audit-test-tsan` races checked: the original zscour (67c3711) races in 5 of 6 runs with the same signature (`bin_edges` on pool workers -> `SafeAllocator.remap`), so older than the family; left as they are (owner: not fixed for now). `record` in `src/base/` (uses csv), with the reader moved in unchanged from neurons' errors_records (`field`, `text`, `resolveData`; errors_records binds the same names to them); neurons' modules take the base set; a new round-trip test (write a record, read run.csv back, find a relative data path beside the runs folder) caught a planted break in `resolveData`; same checks pass, verify.sh IDENTICAL. The predictions.csv column lookup stays in errors_records until errmap moves (it is tied to the fold-seed sums there). `folds` in `src/base/` (`assignFolds`, `assignGroupFolds` and their `shuffle`, the 149 lines copied byte for byte out of `cv.zig`, which re-exports both names, so no caller changed); same checks pass, verify.sh IDENTICAL; fold tests stay in cv_test until D5. Audit's own 4 folds wait for D6. `radix` in `src/base/` (4 importers by name): base metric sorts with it, so it cannot stay with the trees as the map had it; where it lives decides nothing about D3 (zstrata's sorts are still to be measured against it); same checks pass, verify.sh IDENTICAL. `metric` in `src/base/` (D4): the 21 scoring functions (AUC, average precision, log losses, accuracy, error rate, RMSE, MAE, R², pinball, pseudo-Huber, Poisson, weighted forms; uses radix) copied byte for byte out of `src/metric.zig`, which keeps the objective-tied part (`Metric` enum, `defaultFor`, `fits`, `Ctx`, `evaluate`) unchanged and re-exports all 21; same checks pass, verify.sh IDENTICAL. Neurons' own accuracy (tablecv, hubgroups) moves to base metric with the duplicates (F2 rest). `errors` from neurons into `src/base/` (std only; errors_records and neurons' root import it by name). A test block compiles only from its own module, so its 8 inline tests would have stopped running: `zig build test` now also builds one test per base module (`base-<name>`); counted: neurons-test 125 -> 117, base-errors 8, trees 220 unchanged (no earlier base module had inline tests). Same checks pass, verify.sh IDENTICAL. `errmap` (neurons' errors_records, with `errors_page.html` beside it) in `src/base/` (uses pool, csv, errors, record); it read tables through neurons' `table.readFile(.., null)`, which is a one-thread pool and `csv.readCsv` up to 4 GiB, so a three-line `readTable` does exactly that; neurons keeps the name `zneuro.errors_records`, so no caller changed. Same checks pass, verify.sh IDENTICAL; also the heatmap page, `errors.csv` and the report compared with the original zneuro's on the same records: identical (the page is not in verify.sh). Left for a text change later: hubgroups prints the old path `src/errors_records.zig` in its output (changing it now would change the output). `bins` (duplicate #3) in `src/base/`: compared first. neurons' `table.fitNumber` and errors' `numberKeys` (many-values branch) cut by the same rule (the value at each b*n/bins of the sorted values, kept only above the smallest value and the previous cut; on sorted values "above" and "not equal" are the same test), so one `equalShareCuts` serves both; numberKeys keeps its one-cell-per-value branch for few values. Audit's `target_rate.binEdges` re-aims each cut at an equal share of the rows still unbinned, a different rule (better on a spike), so it stays: one rule for all would change outputs (owner's decision, D10 below). Trees keep their quantiser. New unit test caught a planted `>=`; same checks pass, verify.sh IDENTICAL, heatmap page identical to the original zneuro's. **F2.1 (base modules) done.** F2 rest, 2026-12-02: duplicate #9 (neurons' own accuracy) read and closed without code: per row it is the same rule as base `metric.accuracy` (arg-max, first maximum on ties, strict `>`), so the two cannot drift; only the shapes differ (one-hot answers, a 2-wide slice of a wider output row, integer counts summed over folds), and calling base would add a conversion and a float round trip of the counts, not remove code. Duplicate #7 merged into base `errors`: `KeySpec` (splits `COLUMN[/STOP]`; the empty-name check stays with each caller, so error names are unchanged: hubgroups `BadKey`, the error map `NoKeyColumn`), `cutAt`, `TextIds` (ids by first appearance, owned keys, across files); `textKeys`, the error map's `key=` and hubgroups' `Column.parse`/`assignIds` use them. 2 new tests; a planted break in hubgroups' parse caught; same checks pass, verify.sh IDENTICAL; with three named keys (verify.sh names none) the report, errors.csv and page identical to the original zneuro's, and three malformed keys fail with the same errors. D6 decided by the owner: audit's folds get both abilities, shuffled by a seed and a seed that can be pinned (**LATER-D6**, below). Duplicate #11: audit's mutation tool moved to `tools/mutate.zig` (router `family_tools.mutate`) and given the test step and time limit as arguments by build.zig; one step per part: `mutate` (trees, `test`, 60 s), `neurons-mutate` (`neurons-test`, 150 s), `audit-mutate` (`audit-test`, 30 s as before; paths below `audit/` as before, output lines unchanged). Limits are about six times the measured time of each part's tests after a one-line change (10.4 s, 25.5 s, 1.4 s). Each part: a planted break `killed`, a comment change `SURVIVED`, a missing file `SETUP FAIL`, files restored byte for byte. 2026-12-04: duplicate #8 decided by the owner (move to base, merge the rules later): `csv_profile.zig` is base module `profile` (`src/base/profile.zig`, uses radix and csv), byte for byte, `zarbor.csv_profile` re-exported so no caller changed. Not merged with audit's statistics: the two differ in rule (quartiles interpolated here, the nearest value in audit; missing values counted differently; audit reads its own table), so one rule is **LATER-PROFILE** below. Duplicate #13: one `docs/measurements.md` with a section per part (Trees, Neurons, Audit; headings one level down, no text line changed), neurons' and audit's own files removed, their READMEs and audit's PLAN point to it. Same checks pass, verify.sh IDENTICAL. D3 (pool and sorts measured against zstrata's, #4 and #5): owner 2026-12-04, measured after F3 as its own step (**LATER-D3** below), both kept until then. **F2 done 2026-12-04** |
| F3 | compare | **done 2026-12-04**, phases C1-C6 below: one command reproduces the S1 table on the Spaceship table (the map's done-check), with agreement, reliance and a page. Two-class answers only (more classes and numbers: LATER-COMPARE) |
| F4 | neurons inside (harness, keys, folders, cycles, CLI per command) | **done 2026-12-15**, phases N0-N4 below: no import cycles in neurons (rule 4), the harness and keys in the library, four source folders, one file per command; scores, commands and compare identical |
| F5 | family CLI, one README and PLAN, version; old repositories archived (owner confirms) | **done 2026-12-15**, phases V0-V9 below: one `--key=value` syntax in every program and document, the top README is the family map, one live PLAN, version 0.7.0 with `--version` and `zig build check-all`; zneuro and zscour gone from GitHub |

### F3: compare (planned 2026-12-04)

Owner's choices, 2026-12-04: compare works **through run records** (it runs each engine's own
program on the same table and fold seeds, reads the records back and checks that data, rows
and folds are the same; so it also compares runs made earlier, and a new engine only has to
write a record); with only a table and an answer column it runs **four models** (boosted
trees, random forest, the linear model, the default network; defaults, 5 folds, fold seeds
1-3); the first version shows **everything, with a page** (scores, agreement, what each
relied on).

Compare changes no engine: every phase ends with the family's checks passing and verify.sh
IDENTICAL. The reference is S1 of Spaceship Titanic (`neurons/docs/archive/PLAN-2026-12-15.md`; inputs and the
original records in the archive of `zarbor-data`).

| # | What | Done when | Status |
| --- | --- | --- | --- |
| C1 | `compare` program (`compare/`, router `programs`), reading records: any run folders of any engine are grouped into models and fold seeds (trees: one record with repeats; networks: one record per fold seed and start, the starts averaged), checked for the same data (sha256), rows, answers and folds, and scored with base `metric`; a text table: score per fold seed, mean, range, and the noise floor (the widest range of one model) | on the archived S1 records it prints the S1 numbers (gbdt 80.35 80.42 80.50, forest 80.57 80.13 80.20, network 80.30 79.87 80.10; noise 0.44, the widest range of these three); records of another table, or with one fold changed, are refused (both planted) | done 2026-12-04: `compare records DIR...` (`compare/src/load.zig`, `scores.zig`, `main.zig`; base modules only, no engine linked; steps `compare-run`, `compare-test`, `compare-mutate`). On the 38 archived S1 records it prints every S1 number (gbdt 80.35 80.42 80.50, forest 80.57 80.13 80.20, network 80.30 79.87 80.10, with 8 bins 80.11 79.58 80.08) in 0.07 s, and the trees' and the network's folds are the same row for row under all three fold seeds. The noise floor it prints is 0.53 (the 8-bin network's range; 0.44 for the three baselines alone). It also says that two of the four network setups predicted every row alike (one model under two descriptions). A real record with one row's fold changed is refused with the row named; other data, other answers, missing rows: refused in tests. 6 planted breaks killed, a comment change survived. Two-class answers only for now. Family checks pass, verify.sh IDENTICAL |
| C2 | `compare TABLE ANSWER`: runs the four models through their programs into one runs folder, then C1's table | one command on the Spaceship v0-raw table reproduces the S1 table (F3's done-check in the map), the linear model beside it | done 2026-12-04: `compare TABLE ANSWER [--drop= --pos-label= --fold-seeds= --models= --runs=]` (`compare/src/run.zig`): `zarbor cv` three times (gbdt, random_forest, linear; the fold seeds as repeats) and `tablecv` once per fold seed (the one default setup, three starts), each program found beside `compare`, its output in a log beside the records; default folder `compare-<date>-<time>` in the family's runs location (router). On Spaceship v0-raw, one command, 1 min 57 s: gbdt 80.35 80.42 80.50, forest 80.57 80.13 80.20, network 80.30 79.87 80.10 (S1 exactly), linear 79.09 79.11 79.32; noise floor 0.44; only the linear model is below the best by more than the noise (1.25). 3 planted breaks in the calls killed. Family checks pass, verify.sh IDENTICAL. The network's row is named by its tool and setup (its record has no `model` line; a better name is a record change: LATER-NAME) |
| C3 | Agreement: per pair of models and fold seed, rows both right, only one right, both wrong, against what independent mistakes would give; the rows no model gets right | counts add up to the rows for every pair; two copies of one record agree on every row and two with shuffled answers agree at chance (tests) | done 2026-12-04 (`compare/src/agree.zig`): the four counts, both wrong against independent mistakes, "one of them right" (the most a perfect choice between two could score), rows never right and always right. A model with several starts answers as their average. On the four Spaceship models: every pair is both wrong on 13-15% of rows where independent mistakes would share about 4% (up to 4.0 times chance), 682 rows (7.85%) are wrong for every model under every fold seed, 5,689 (65.44%) right every time: the models fail on the same rows. Tests: counts add up, a model against its copy never disagrees, a constructed pair sits exactly at chance; 4 planted breaks killed (one survived first: the test could not tell an average of starts from the first start; test strengthened) |
| C4 | What each relied on: the importance of every table column per model, side by side, from the records' `features.csv` (same measure for every engine: permutation; each engine's own beside it) | the table for S1; a column missing from one engine's record shows as missing, not as zero (test) | done 2026-12-04 (`compare/src/relied.zig`): per column and model the score lost when shuffled (`perm_drop`) and the column's share of the model's mean \|SHAP\|, the mean over the model's records, the most relied on first; it says whether the shuffled score is the same measure for every model (it is here: compare passes `--eval_metric=accuracy` to the trees). Each engine's own measures (gain, first-layer weights) are not shown: they do not compare. On Spaceship all four lean on CryoSleep, Spa, VRDeck, RoomService; VIP is worth 0.01 to every one. Test: a column one engine lacks is missing, not zero; 4 planted breaks killed |
| C5 | The page: one self-contained HTML file with C1-C4 (the error map's way: a template beside the source, data embedded) | the page opens from a file, shows the same numbers as the text report (checked by a test on the embedded data), read at 1280 px | done 2026-12-04 (`compare/src/page.zig`, `compare_page.html`, router `repo_files.compare_page`): written as `compare.html` into the runs folder by `compare TABLE ANSWER`, or with `--page=FILE`. Scores as dots per fold seed with each model's mean and the noise band of the best; a model x model grid of the rows where two answer differently; one bar column per model for what it relied on (shuffle loss or SHAP share); every picture has its table. Models are told apart by number and position, not colour; one blue for magnitude; the error map's panel and type (D9 still open). The page computes nothing: its data is the report's `Scores`, `Agreement` and `Relied` (test parses the embedded JSON and checks the numbers and the model order). Read at 1280 px, light and dark, no console errors. 4 planted breaks killed |
| C6 | Tests in `test-all`, `compare-mutate`, router and rules entries, README and this table | every check passes; a planted break in each of C1-C4 is caught | done 2026-12-04: `compare-test` is part of `test-all`; `compare-mutate` (21 planted breaks over C1-C5, all killed after one test was strengthened; a comment change survives); router `modules`, `programs`, `repo_files`; `compare/README.md`. check, test, golden 72/72, test-all pass, verify.sh IDENTICAL |

Not in F3: a library route (compare calling the engines in one process: after F4, if wanted),
tuning, any change to what an engine prints or records.

### F4: neurons inside (planned 2026-12-14)

The audit of 2026-12-01 named five things; read in the code on 2026-12-14:

- **Cycles.** `challenges.zig` imports `checkable`, `volumes` and `timestack`, and each imports
  `challenges` back for the `Challenge` and `Set` types; `fit.zig`'s tests import `root.zig`,
  which imports `fit`.
- **Harness.** The table cross-validation loop (`crossValidate`, `classNumbers`, `Score`,
  `n_folds`) lives in the experiment `experiments/tablecv.zig`; `shapes` and `hubgroups` import
  that file, and `hubgroups` has its own second fold loop.
- **Keys.** Key specs moved to base `errors` in F2 (#7); `groupsOf` and `membersOf` (which rows
  share a key, and their member lists) are still inside the `hubgroups` experiment.
- **Folders.** `neurons/src` is 30 files in one folder: engine, table side, grid challenges and
  command line together.
- **CLI per command.** `cli_train.zig` (659 lines) holds `train`, `predict` and `challenge`.

Owner 2026-12-14: go through all phases without stopping; the choices proposed were taken
(hubgroups uses the shared loop through a hook if identical, else keeps its loop; a cycle rule
in `tools/rules.zig`; folders `engine/ table/ challenges/ cli/`). No behaviour changes: every
phase ends with check, test, golden 72/72, test-all, neurons-capability, neurons-experiments,
verify.sh IDENTICAL, `compare` on Spaceship v0-raw printing the same report, and the zneuro
commands (train, predict, challenge, errors, usage) printing and saving the same (times and run
ids aside). LATER-NAME stays later (it changes the record).

| # | What | Done when | Status |
| --- | --- | --- | --- |
| N0 | This map; baselines: compare report, zneuro command outputs | baselines saved outside git | done 2026-12-14: compare on Spaceship v0-raw (`--drop=PassengerId --drop=Name`) and a zneuro command script (usage texts, `challenge spirals 4`, `challenge brackets 8`, `train` and `predict` on 1,499 rows with the model file's hash and the record's files, errors usage, an unknown command), run twice: identical but for times and run ids |
| N1 | Cycles: the shared challenge types in one file the four import; `fit`'s tests import the modules they use; rule 4 in `tools/rules.zig`: no import cycle inside a part | a planted cycle caught with its files named; none left | done 2026-12-14: `neurons/src/challenge_types.zig` holds `Kind`, `Challenge`, `max_rows`, `Set`, `Score` (moved unchanged; challenges.zig re-exports them, so no caller changed); checkable, volumes, timestack import it. `fit.zig`'s tests take `spec`, `Spec`, `trainer` from a local `test_imports` instead of root.zig. Rule 4 found one more in neurons: the experiments `gradients` and `matrix` imported each other; their shared problems and baseline went to `experiments/gradient_problems.zig`. Rule 4 holds for neurons and compare (`cycle_free_parts`); trees and audit have 19 cycles older than the rule (LATER-CYCLES). A planted import of challenges.zig in volumes.zig was caught with both files named; a unit test covers a loop, a self-import and a diamond. All checks pass, verify.sh IDENTICAL, zneuro commands the same |
| N2 | Harness and keys into the neurons library: the fold loop, `Score`, `classNumbers`, `n_folds`, `groupsOf`, `membersOf`; `tablecv`, `shapes`, `hubgroups` import the library | no experiment imports another experiment's file; same outputs | done 2026-12-14: `neurons/src/table_cv.zig` (module `zneuro.table_cv`): `n_folds`, `Score`, `classNumbers`, the shared fold loop `eachFold` (split rows by part, fit the encoding on the training rows, call `ctx.part`) and `crossValidate` on it, with tablecv's test. hubgroups' own loop now runs on `eachFold` (its per-part work in a `Part` hook; the first choice, identical). `neurons/src/groups.zig` (`zneuro.groups`): `Column`, `Key`, `groupsOf`, `assignIds`, `membersOf` (the cap now an argument: hubgroups passes `max_cells - 1`), `freeMembers`, with their two tests. Two more experiment-to-experiment imports found and cut the same way: volhub, timestack, volwindow took volshape's setup from the volshape program (now `experiments/vol_setup.zig`). Left between experiment files: helpers only (history, json, gradient_problems, vol_setup) and gradients' own modes (combo, matrix). 140 test blocks before and after; planted breaks in the library harness and in `membersOf`'s cap killed. All checks pass, verify.sh IDENTICAL, zneuro commands the same |
| N3 | Folders in `neurons/src`: `engine/`, `table/`, `challenges/`, `cli/` | same outputs; FAMILY-MAP and router updated | done 2026-12-15: 31 files moved with `git mv` (engine 18, table 5, challenges 5, cli 3; `root.zig` and `capability.zig` stay, so the build still finds the part from root.zig), relative imports rewritten (`../engine/spec.zig` and so on), router's `zneuro` program at `neurons/src/cli/main.zig`, path pointers in comments, neurons README and PLAN updated (archived plans keep the old paths), FAMILY-MAP's header lists the folders. Rule 4 still holds (no cycle). All checks pass, verify.sh IDENTICAL, zneuro commands the same, compare report the same (seconds aside) |
| N4 | One file per command: `cli/train.zig`, `cli/predict.zig`, `cli/challenge.zig`, `cli/errors.zig`; arguments unchanged (one argument style is F5) | the commands print and save the same | done 2026-12-15: `cli_train.zig` (659 lines) split by its top-level items, bodies unchanged: `train.zig` (usage, parse, train, table training, its record), `predict.zig`, `challenge.zig`, and `shared.zig` for what two or three commands use (options and their parsing, the plain CSV reader, `Place`, `printRun`, `parseLoss`, `report`); `cli_errors.zig` renamed `errors.zig`. All checks pass, verify.sh IDENTICAL, zneuro commands the same, compare report the same. **F4 done** |

Not in this section: behaviour changes of any kind; `zarbor runs` (R5,
which F2's reader makes easier).

Later, after the merge (behaviour changes found or decided during it; each changes outputs, so
none is done while the family must stay identical to the old projects):

| Tag | What | Decided |
| --- | --- | --- |
| LATER-D6 | audit's folds: both abilities, shuffled by a seed (base `folds`) and a seed that can be pinned so a run repeats exactly; today a hash of the row number into 4 folds. No test pins it: changing the hash seed (`0x5eed` in `signal.zig` `fold`) survives `audit-mutate` | owner 2026-12-02: expand later |
| LATER-D10 | one binning rule for every part (base `bins` or audit's re-aiming `binEdges`); compare on spiky columns first | open (FAMILY-MAP D10) |
| LATER-D3 (done 2026-12-14, in zstrata) | pool and float sorts: one home, zstrata's library, measured there on zarbor's jobs (zstrata `docs/archive/LIBRARY-PLAN.md` L3); zarbor takes the library in as a folded copy (L5) | done: base `pool` and `radix` gone; every part uses base module `zstrata` (`src/vendor/zstrata`) |
| LATER-PROFILE | one set of column statistics: base `profile` (`zarbor profile`, the train and cv summary) and audit's `stats`/`analyze` agree on quartile rule, missing values and table reader; changes printed numbers on one side | owner 2026-12-04: merge later |
| LATER-COMPARE | compare beyond two-class answers: several classes (one prediction per output in the records) and number answers (RMSE instead of share right); today such records are refused with the reason | after F4 (the network's table tool is two-class today) |
| LATER-NAME | the network's run record gets a `model` line (as the trees' has), so compare's tables can name it shortly; today its row reads `zneuro-tablecv, <setup>` | later: F4 left it out on purpose (it changes what is recorded) |
| LATER-CYCLES | trees and audit out of their import cycles, then into rule 4's `cycle_free_parts`. Found 2026-12-14: trees 11 (data/schema, bin_edges/data, tree/builder/partition/leaf_linear/symmetric, booster/goss, cli main/train, linear/lin_solve), audit 8 (all through `analyze.zig`: target_rate, strings, signal, discrete, adversarial, assoc, stats, missingness). `zig build rules` with the list emptied prints them | found in F4 N1; not done in F4 (trees and audit are not its scope; trees' benchmarks would need rechecking) |
| LATER-PATH | hubgroups prints the old path `src/errors_records.zig` in its output; becomes `src/base/errmap.zig` | text only |

---

### F5: one family to use (planned and done 2026-12-15)

Owner 2026-12-15: one argument style, `--key=value` (choice A: zarbor's, D2's proposal), in code
and documents, for all 25 programs (zarbor, zneuro, zscour, compare and neurons' 21 experiment
programs, tablecv among them); each major part keeps its own README, and the top README is the
map of the whole family and how its parts connect. D7 (one family PLAN) and D8 (one version,
0.7.0) were decided 2026-12-01.

Measured before planning (2026-12-15): zarbor already parses `--key=value` (`src/cli/args.zig`,
32 lines) and its 72 golden cases use it, so the trees do not change. To change: zneuro's
commands (48 options, `--key value` and `key=value`), zscour (13, `--key value`), the
experiments (24, `key=value` and bare words such as `dry`), compare's calls to tablecv; about 80
document lines (mostly neurons' README). Outside the repository only the check scripts call
them (`zarbor-data/fixtures/family-baseline/verify.sh`, `notes/f4-checks/`); each is updated in
the phase that changes its program.

What may differ after an argument phase, and nothing else: usage texts, and the `command` line
of run records (it stores the arguments as typed). Scores, reports, predictions, models,
errors.csv, compare's tables: identical. Every phase ends with the F4 checks (check, test,
golden 72/72, test-all, neurons-capability, neurons-experiments, verify.sh IDENTICAL, zneuro
commands, compare on Spaceship) and a commit.

| # | What | Done when | Status |
| --- | --- | --- | --- |
| V0 | Baselines: every program's usage text and the F4 baselines | saved outside git | done 2026-12-15: usage texts are fixed strings, so git (c49b683) is their baseline; outputs: the F4 baselines (`notes/f4-checks/`, outside git), the zneuro one kept as `cli-baseline-f4` |
| V1 | One parser: `src/cli/args.zig` becomes base module `args`, iterating a process's arguments or a slice (zneuro passes slices to its commands); `--key value` (a known key followed by a word) is refused with the spelling to use instead | unit tests: value with `=` inside, empty value, bare flag, positional, the refusal; zarbor's golden 72/72 unchanged | done 2026-12-15: `src/base/args.zig` (`parse`, `Iterator`, `SliceIterator`, `missingValue`), 3 tests (base-args); zarbor's seven commands import it by name, its program gets the base set; golden 72/72 |
| V2 | zneuro on `args`: `train`, `predict`, `challenge`, `errors`, `place`, `bench` take `--key=value`; flags stay bare (`--keep-best`) | its usage texts in the new style; cli.sh rewritten, outputs the same but usage and `command` | done 2026-12-15: train and challenge options are one `setValue` (a bare key it knows gets `--KEY takes a value: write --KEY=VALUE`), `errors` takes `--table=` `--key=` `--skip=` `--bins=` `--nulls=` `--top=` `--out=` `--page=`, `place --out=FILE`, `bench --KEY=N`; verify.sh's errors line rewritten. All checks pass, verify.sh IDENTICAL, compare the same; zneuro outputs the same but five usage texts and the record's `command` line (the model file's hash the same) |
| V3 | zscour on `args` (`--train=FILE` ...); verify.sh's zscour line rewritten | audit reports identical (text and html) | done 2026-12-15: zscour's options are `--KEY=VALUE` (`--no-adversarial` a flag, `-h`/`--help` kept), a known key typed bare gets the hint; its report hints name the new spelling (`--top=0 shows all`, `--fold=spelling merges them`, `pass --target=NAME`, `--id=NAME`). On Spaceship v0-raw and v1-worked the text report differs from the original zscour's in the `--top=0` line only, the html not at all; verify.sh compares with that one change applied. All checks pass |
| V4 | The 21 experiments and tablecv on `args` (`--runs=DIR`, `--dry`, ...); compare calls tablecv in the new style; verify.sh's tablecv and hubgroups lines rewritten | compare report identical; verify.sh IDENTICAL | done 2026-12-15: rule kept from zarbor and zneuro: required arguments and words that choose the experiment stay positional (`TABLE.csv LABEL`, `placecost collect N`, `gradients matrix`, `volshape focus`), optional settings are options (`--runs=`, `--fold_seed=`, `lifewalk --detectors=N --decay=F --seed=N`, `patchview --boards=N`, `selfplay --window=N`), switches are flags (`--dry`, `--cpu`, `--plain`, `--dropout`, `--ratchet`). tablecv, hubgroups, shapes read through `args.option` (the word without its dashes, so their matching is unchanged); selfplay and lifewalk through `args.parse`. Usage texts, doc comments, build.zig's tool list (also its step names: `zig build neurons-NAME`) and combo's header (`gradients combo --dry`) follow. compare passes tablecv `--runs=` `--bins=0` `--fourier=0` `--fold_seed=` `--drop=` and parses its own options with `args`; its unit test caught the old call. All checks pass, verify.sh IDENTICAL, zneuro the same; compare's report the same but its three tablecv command lines |
| V5 | Documents: every example command in READMEs, docs/guide.md, docs/runs.md and the live plans in the new style (archived plans keep their history) | a search for the old forms finds them only in docs/archive | done 2026-12-15: neurons README (about 60 lines: examples, option tables, the build steps as `zig build neurons-NAME`), audit README, measurements (zscour and zneuro rows); zarbor's own docs were already in the style. Kept as they are: other programs' options (hyperfine's `--warmup 1`), zarbor values that look like words (`[plain]`), records of how things were (FAMILY-MAP row 14, this plan's history rows). A 26th program found on the way: `bench-gentable` (`--rows=N --seed=N --from=TABLE --label=COLUMN --drop=... --swap=F --mix=F`), its tables byte-identical under both spellings (pure 2,000 rows and real-based 3,000). Old forms left in neurons' and audit's own PLANs, archived in V7. check, test, golden 72/72 |
| V6 | READMEs: the top README is the family map (parts, what each is for, how they connect: base, trees, neurons, audit, compare, the folded zstrata library), every program with one line and a link; each part's README keeps its detail, stale text fixed (neurons' pointer to `src/errors.zig`, moved to base in F2) | every program and command reachable from the top README || done 2026-12-15: the top README is the family map: the parts and the diagram, what ties them (one run record, one fold dealer, one option syntax, one build), every program and command in one table with a link to its part, build and test, the documents. The trees' text moved to `src/README.md` (links adjusted; two stale lines fixed: the pool comes from the folded zstrata copy, the CSV parser is base `csv`; the speed chart, out of git since 2026-12-01, named by its place in the data folder instead of a broken image). neurons, audit and compare READMEs link back to the map; neurons' two pointers to `src/errors.zig` name base `errors` |
| V7 | One PLAN (D7): docs/PLAN.md gains a section per part with what is still open there; neurons/docs/PLAN.md and audit/docs/PLAN.md go to docs/archive with a pointer | one live plan; nothing open lost (each open item listed in the move commit) | done 2026-12-15: both part plans in their part's docs/archive; section "Open work in the parts" holds neurons' 6 open notes + the heatmap read, audit M9, M10 and the working rules; every pointer re-aimed (engine/GPU work to the 2026-11-30 archive, table work to 2026-12-15); check, rules, test, golden 72/72 pass |
| V8 | One version (D8): 0.7.0 in build.zig.zon, every program prints it with `--version`, records carry it; `zig build check-all` runs every fence (test-all, golden, neurons-capability, rules); test-tsan stays separate (its old false alarms) | check-all passes; `--version` the same in all 25 | done 2026-12-15: version 0.7.0, base module `version` (src/base/version.zig; router entries lose their own versions); all 23 installed programs print `NAME 0.7.0 (COMMIT)` (zarbor, zneuro, zscour, compare, 17 experiments, bench-gentable, bench tools; "25" and "21 experiments" were miscounts: neurons has 17 experiment programs); records carry 0.7.0 (zarbor, zneuro train, tablecv, shapes, hubgroups); check-all = test-all + golden + neurons-capability + rules, passes; golden re-baselined for the one new usage line (3 cases); phase run: all checks, verify.sh IDENTICAL, CLI differs only in usage (`zneuro --version`), compare 0 |
| V9 | Close: FAMILY-MAP status, F5 done; zneuro and zscour GitHub repositories deleted by the owner (checked) | the owner confirms | done 2026-12-15: both repositories gone from GitHub (checked: `gh repo view` cannot resolve either, and neither is in the account's list); FAMILY-MAP status says F5 done. **F5 done.** |

### LATER-D3: one pool, one set of float sorts (planned 2026-12-04)

**Done 2026-12-14, in zstrata.** zstrata's L3 kept its pool (same machine code as base's for
`parallelFor`; P1's 1.4-1.5% on neurons' tablecv did not repeat when the stack sizes were
alternated, so it was build layout) and its `radix`, which gained base's skip of a byte every key
shares and then beat `sortHigh32` on every AUC and profile job (zstrata `docs/archive/LIBRARY-PLAN.md`,
L3 result). zstrata's L5 folded the library into `src/vendor/zstrata` (STAMP checked by every
build) and made it base module `zstrata`: base `pool`, `radix`, their tests (now in zstrata),
`bench/pools.zig`, `bench/pool_zstrata.zig` and the `-Dpool` switch are gone; metric and profile
call `sort.radix` on the same keys; neurons' `gpu` is built from the copy. The phases below are
kept as the record of the plan.

**Paused 2026-12-14 (owner), and its direction changed.** The owner decided that zstrata's library
is the single home for the pool and the sorts (and the GPU layer), replacing "base stays
std-only, base never imports zstrata". P1's result (base's pool never slower, 1.4-1.5% faster on
neurons' full tablecv) goes to zstrata as the form to keep; P2-P5 are re-planned there (zstrata
`docs/archive/LIBRARY-PLAN.md`), and zarbor then takes the library in like every other project. zarbor
work waits until that plan says so.

Decision D3 (FAMILY-MAP): measure base's and zstrata's on the same jobs, keep the faster for
every part. Owner 2026-12-04: base stays std-only, so whatever wins lives in the base module and
base never imports zstrata.

What is there today (read 2026-12-04):

- **Pool.** zstrata's pool started as zarbor's: same design, same `init`, `parallelFor`,
  `TaskFn`. zstrata's adds a 1 MiB worker stack, `chunkFor`, a check in safe builds against two
  submitters or nesting, and `seq_cst` on the two stores and loads of the sleep handshake (base
  has `release`/`acquire`/`acq_rel` there). Trees, base and compare use base's; neurons uses
  zstrata's.
- **Sorts.** Base `radix.sortHigh32`: an f32 key in the high half of a u64, a count per pass
  (AUC, the profile). zstrata `sort.floats` and `sort.floatIndex`: f32 or f64, every pass's
  digits counted in one read, key and index as a record; audit uses them (f64). Neither has what
  the other's callers need, so "the faster" is asked per job, not per file.

> **Not open:** this P1-P5 table was the plan before the work moved to zstrata; it was done there
> (zstrata L3 and L5, see "Done 2026-12-14, in zstrata" above). The empty status cells are not pending.

| Phase | What | Done when | Status |
|-------|------|-----------|--------|
| P1 | Pool, measured. One bench program (`bench/pools.zig`, not part of base) runs both pools on the same jobs: an empty round (the barrier's cost), a round of short items (a histogram's shape), a memory-bound round, and a round after an idle gap (wake from sleep); at 2, 4, 8, 16 threads. Then the real jobs with each pool behind the same call: `zarbor cv` boosted trees and forest on the Spaceship table and the 500k-row bench table, and neurons `tablecv`. hyperfine, warm-up, 10 runs | a table of medians with spread per job and pool in docs/measurements.md; the noise floor (same pool twice) stated; a verdict per job: faster, slower, or inside the noise | done 2026-12-14 (docs/measurements.md D3). Rounds: every job inside the noise floor (base against base2 up to 12%), order flips between runs. Real jobs (`-Dpool=base\|zstrata` build switch, `bench/gentable.zig` for the 500k table): trees cv gbdt and forest on Spaceship and 500k inside the noise; neurons tablecv full base's 1.4-1.5% faster in both orders, dry inside the noise. No job where zstrata's is faster: P2 keeps base's |
| P2 | Pool, one kept. Base `pool` takes the kept form; what zstrata's has and base lacks comes over if it costs nothing measurable (the check in safe builds, `chunkFor`, the stack size, the stricter ordering); neurons imports base `pool` | no part imports zstrata's `Pool`; pool tests (zstrata's three come with it) pass; `neurons-capability`, test-all pass; verify.sh IDENTICAL; scores of the P1 jobs unchanged | |
| P3 | Sorts, measured. `bench/sorts.zig`: the three jobs as their callers do them (AUC: f32 score with a label or row number, 133k and 1M rows; profile: f32 column values, 668k rows; audit: f64 column sort and f64 rank order, 500k rows), each with base's way and zstrata's way where both can do it; on random values, on few distinct values, on already sorted; and on the columns of the real-based bench table (`bench/gentable.zig from=` Spaceship, docs/measurements.md) | the same table as P1 for sorts; every method's output checked equal to `std.mem.sort`'s before it is timed | |
| P4 | Sorts, one home. Base `radix` holds the fastest way per job, f32 and f64, with the tests of both; audit's two calls go to base; no part imports `zstrata.sort` | audit links zstrata no more unless something else needs it (then said here); audit's reports byte-identical (verify.sh IDENTICAL); golden 72/72; a planted break in each kept sort is caught | |
| P5 | Written down: docs/measurements.md, FAMILY-MAP D3 decided, router `third_party` (what of zstrata is still used: the Vulkan layer) | check, test, golden, test-all pass | |

Not in this step: changing what a pool round or a sort computes (no output changes), a new pool
design, sorting in parallel. If a measurement shows a gap worth a new design, it becomes its own
entry with a target and a stop rule.

## Open work in the parts (2026-12-15)

The parts' own plans are archived (F5, V7): `neurons/docs/archive/PLAN-2026-12-15.md`
(and the older `PLAN-2026-11-30.md` beside it) and `audit/docs/archive/PLAN-2026-12-15.md`. What was
open in them is here; nothing else in them was open.

**Neurons** (open notes, not milestones; the measurements are in the neurons archive):

- Flat boards on the card are 1-6% slower than before D3, deep 32,32,32 stacks 8% (the delta
  kernel).
- The hub's two card kernels sum serially: a hub costs 35-40% on the card.
- The hub's remaining errors sit at the 20% / 30% thresholds; a hub that carries more than an
  average (a maximum, a few learned summaries) is untried.
- The reach-2 ball window was timed, never tested against a rule.
- 8x8 flat boards on one CPU thread are 4-6% slower than before D1 (the pool is at parity).
- Retrained on an exactly right flat shape, some random rules score below the 5x5 they were read
  from (V1; one seed).

**Audit** (zscour; M0-M8 done):

| # | What | Module | Status |
|---|---|---|---|
| M9 | Drift scores beside KS/TV: PSI, Wasserstein (min-max scaled), Cramér's V; levels under 1% of train pooled; no score below 10 values a side | `drift` | stub, its test skipped |
| M10 | LoOP outlier rows (Gower distance), mixed Unicode scripts and zero-width characters, date columns and date leakage | — | not started |

An audit milestone is done when: `zig build test` is green; every new test is mutation-checked with
`zig build audit-mutate` (break, watch it fail, restore); the airline data runs in ReleaseFast and
the output is read; time and peak RSS are in [measurements.md](measurements.md) (section "Audit");
the text report shows it (the HTML report was removed 2026-12-15, W3 H2). Thresholds taken from another tool are re-read from
its source when implemented (prior-art.md is a reading list). Missing values are never silently
replaced by 0. The report stays one screen per section on a 20-column dataset.

## W3: the HTML removed, and one test folder (2026-12-15)

The owner's loose-ends answers (2026-12-15): zarbor writes no HTML pages any more (each command keeps
its text and CSV output; one family page may be rebuilt later), and every test of the program lives
in one `test/` folder at the top, a sub-folder per part. Helpers a moved test needs become `pub`
(owner). Each phase ends at a save point: checks as at H0, commit, push.

| # | What | Done when | Status |
|---|---|---|---|
| (before H0) | Refold the zstrata copy (it reported `behind` since zstrata 80cbb67, comments only) | `stamp` silent; check-all | done 2026-12-15 (662bdbc): check-all 80/80 steps, 504/505 tests (1 skipped) |
| H0 | Baseline: check-all, golden, the text/CSV output of every page-writing command | saved, and a second capture identical | done 2026-12-15: check-all as above, golden 72/72; `zarbor-data/fixtures/w3-h0/capture.sh` (zscour on Spaceship v0-raw and v1-worked, tablecv twice, zneuro errors report + errors.csv, compare records; times, run ids and commit masked) into `w3-h0/h0`, repeated identical |
| H1 | Safety copy: tag `pre-w3-20261215`, bundle verified | | done 2026-12-15: tag on 662bdbc (pushed); `archive/bundles/zarbor-pre-w3-20261215.bundle` okay, sha256 baaaffb748123951..., a clone matches (357 commits) |
| H2 | Audit report: `--html`, `html.zig` and its tests out; usage, README, FAMILY-MAP | zscour text identical to H0; check-all (test count down by the removed tests only, listed) | done 2026-12-15: `--html` gone (now an unknown option), `--out` writes no report.html; strings.zig lost its HTML escaping (`visibleHtml`, used by the page only). check-all 80/80, 495/496: the 9 tests of html.zig, nothing else. Capture identical to H0. Left: target_rate still builds rows for the target column, which only the page drew (noted in its comment) |
| H3 | Error map page: `zneuro errors --page`, the page writer, `errors_page.html`, router `error_page` out; the report and errors.csv stay | as H2 | done 2026-12-15: `--page` gone (unknown option), base errmap lost the page writer and the per-row averages only it used (183 lines), `errors_page.html` (238) and the router entry gone; neurons README and the open note "the heatmap page awaits the owner's read" removed. check-all 80/80, 495/496 (the page had no tests). Capture identical to H0. Left: base `errors.cells` (one cell's rows, error rate, leftover) has no caller now but its own test |
| H4 | Compare page: `--page`, the default compare.html, `page.zig`, `compare_page.html`, its test out; the text report stays | as H2 | done 2026-12-15: `--page` gone from both forms (unknown option), `compare TABLE ANSWER` writes no compare.html, `page.zig` (177 lines, 1 test) and `compare_page.html` (245) and router `compare_page` gone (RepoFiles keeps the shaders only); READMEs. check-all 80/80, 494/495 (page.zig's one test). Capture identical to H0 |
| H5 | Bench page and `neurons/docs/view/`: `writePage`, the view pages and the data programs only they use | `git ls-files \| grep -i html` empty; check-all; golden 72/72; FAMILY-MAP item 12 and D9 closed | done 2026-12-15: bench `tools figure` and its page writer (384 lines) gone (`arenaDir` stays: solver-stress uses it); `neurons/docs/view/` (3 pages) gone; `lifewalk` and `patchview` (page data only) gone with their build steps; `volwindow`, `timestack` and `volhub` keep their experiment, printed tables and docs/history TSV and lose only their page-data writers (and the arrays only those read); `json.zig` and history `writeJson` gone (no caller left). `git ls-files \| grep -i html` empty; check-all 80/80, 494/495 (none of these had tests); golden 72/72; `check` and `neurons-experiments` build; capture identical to H0. FAMILY-MAP item 12 and D9 closed. **H done** |
| T0 | Test layout and the list of helpers made `pub`, for the owner's look | the owner says go | done 2026-12-16: owner chose **A (import by name)**; `pub` helpers fine (Zig visibility only, nothing exposed: the code is open source anyway); vendor tests stay with their copies ("things stay according to their module/folder") |
| T1 | Baseline: every test name per step; tag + bundle | names saved | done 2026-12-16: `zig build <step> -Dtest-list` (new: build.zig `addTest` wrapper + `test/list_runner.zig`, prints names, runs nothing). Names in `zarbor-data/fixtures/w3-t1/`: test 252, neurons-test 132, audit-test 88, compare-test 9, test-all 481, check-all 495 (= 494 passed + 1 skipped). Duplicates are the anonymous `test {}` blocks of two roots (`main.test_0`, `tests.test_0`). Names carry the path from their root (`test.bin_test.test.…`): the diff compares from the file's own name on; anonymous `test_N` blocks of roots that go away are the listed exception. check-all 80/80; tag `pre-w3t-20261216` (pushed), bundle `archive/bundles/zarbor-pre-w3t-20261216.bundle` okay, sha256 5a9e8f41..., a clone matches (365 commits) |
| T2 | trees: `src/test/*` -> `test/trees/`, root `test/trees/all.zig` (was `src/tests.zig`) | names as T1 | done 2026-12-16: 19 files `git mv`, `@import("../x.zig")` -> `@import("zarbor").x`; `src/root.zig` exports 7 more files (bin_edges, builder, symmetric, and for the coverage list label_encoder, leaf_linear, partition, schema); test-tsan gets its own tsan `zarbor` module. No helper needed `pub`. Names: check-all 495, diff = only the root's anonymous block (`tests.test_0` -> `all.test_0`). check-all 80/80, test-tsan 215/215, check ok |
| T3 | base: the inline tests of `args`, `bins`, `errors`, `version` -> `test/base/<module>.zig`, root `test/base/all.zig` | names as T1 | done 2026-12-16: tests cut from the end of each module, each test file names the module (`const errors = @import("errors")`) plus aliases for what its tests use; no helper needed `pub`. build: one `base` test build replaces the per-module ones, which stay only for the folded copies (`base-zstrata`, `base-zsift`: their tests stay with them). Names: check-all 496 = T1 + the new root's anonymous block. check-all 60/60 (the 11 empty per-module test builds gone), check ok. **Found, older than W3:** test-tsan reports a data race in `csv_test` "a file large enough to parse on many workers" in some runs: after T3 2 of 5 runs of the binary, before W3 (3529884) 1 of 6; the same open zsift race (zsift README, test-tsan, 2026-12-15). `zig build test-tsan` caches a passing run, so a green step says little |
| T4 | neurons: the inline tests of 25 files in `neurons/src` -> `test/neurons/<same folder>/<file>.zig`, the experiments' tests (8 programs) -> `test/neurons/experiments/`, the capability gate `neurons/src/capability.zig` -> `test/neurons/capability.zig` (whole file; still its own ReleaseFast build) | names as T1 | done 2026-12-16 (+ after T5: checkable's `negamax` and `UnionFind`, used only by tests, moved into its test file instead of `pub`; my move tool had counted a helper's mention of its own name as a use): one test build, root `test/neurons/all.zig`, reaching the library as `zneuro` and the experiments as one module `experiments` (`neurons/experiments/experiments.zig`, was `tests.zig`; each experiment is still its own program). Helpers that only tests used moved with them. Root exports `rowmath`. `fit.zig`'s `test_imports` struct gone (its tests use `zneuro`). Test bodies' own `@import("x.zig")` rewritten to the name. Made `pub` (33): conv around/forwardPlain/backwardPlain; checkable factorial/permutation/permutationIndex; runner TaskState/Shared/Slot, cardFor/pickBackup/cpuBusy/winCpu/winCard/endRace/sinceStart/deinit; vk_trainer GradTiling (+ ofLayer), maxRows; assemble Line; model version/encodeFull; volumes alive; combo Row/markFronts; hubgroups membersOf/freeMembers; shapeproof Mode/shape_mode/dropout_mode/has. Names: check-all 495, diff = anonymous root blocks only (`root.test_0`, 2x `tests.test_0` -> 3x `all.test_0`). check-all 58/58, check ok, neurons-experiments builds |
| T5 | audit: the inline tests of 14 files -> `test/audit/<file>.zig`, root `test/audit/all.zig` (main.zig's coverage block gone) | names as T1 | done 2026-12-16: the tests reach audit's files as one module `audit` (`audit/src/audit.zig`; the program's root stays main.zig); audit-test and audit-test-tsan share one helper (`auditTests` in build.zig). Test-only helpers moved with them (analyze's `Fixture` among them). Made `pub` (21): adversarial noise/files; assoc Col/standardise/spearman; bars eighths/full/drawn; clean cleaned; discrete order; report columnLine; signal fold/PredGroup/aucFromGroups/nameOf; stats histogram; strings count; table bom; target_rate binEdges/share/feature. Names: check-all 495, diff = anonymous root blocks only (`main.test_0` gone, 4x `all.test_0`). check-all 58/58, check ok. **Found, older than W3:** `audit-test-tsan` fails in every run, before W3 too (3529884: exit 66, 9 reports in adversarial's tests; after T5 3 of 3 runs, 12-24 reports, same tests). The same 2-byte write as the csv race (T3): the open zsift race, likely. Not in check-all, so it went unseen |
| T6 | compare + tools, then the rules check, READMEs, FAMILY-MAP D5, the tablet's Windows test | the test names before and after the same | done 2026-12-16 except the tablet's answer: compare's tests -> `test/compare/` (module `compare`, `compare/src/compare.zig`; made `pub`: agree model, load seed1); rules.zig's -> `test/tools/rules.zig` (module `rules`; made `pub`: contains, findCycles, isCodeOrDocument, partOf, resolve, secrets, stampPaths). **Rule 5** in `tools/rules.zig`: a tracked Zig file outside `test/` (folded copies aside) with a top-level `test` block breaks `zig build rules` (planted one in src/hist.zig: `rule 5 (tests live in test/): src/hist.zig:309 ...`, exit 1); its `testBlockLine` has a test (rules' tests 5 -> 6, in `check`). No test block outside `test/` and `src/vendor/`. Names: check-all 495, diff = anonymous root blocks only. check-all 58/58, check ok, ReleaseFast build ok; test-tsan: the csv race again (1 of 3 runs), nothing else. Docs: README (layout paragraph, `-Dtest-list`), src/README, neurons/README (126 tests), FAMILY-MAP line 15, "Where tests live", D5 decided. **W3 T done** 2026-12-16: tablet T14 at 787c68c: rules clean, stamp check passes, test-all 479/480 (1 skipped); only the 12 known Args/vdso program compile errors remain on Windows |

**Windows (tablet T12, e9b93d9):** check had 15 rules breaks, all in `src/vendor/zstrata` (rule 3 x4, rule 5 x11): `tools/rules.zig` joined git paths with the system separator (`stampPaths`, `resolve`), so on Windows the folded copy's files never matched `git ls-files` and two rules tests failed. Older than W3 (the joins date from before 2026-12-15; rule 5 only added breaks of the same cause); fixed: git paths joined with '/'. test-all 477/480: two tests expected '/' where the code joins with the system separator (`test/compare/run.zig` program path, `test/trees/record_test.zig` runs root), older; the tests now build the expected path the same way. T13 (6e69b54): test-all passes on Windows; check still failed: Git for Windows' default `core.autocrlf=true` checks the folded copy out with CRLF, so STAMP lines end in `\r` (`zstrata-stamp check`: BadPathName) and the rules' exemption misses. Fixed: `.gitattributes` `src/vendor/** -text` (checked out byte for byte), allowed by rule 3. Still open: the known `std.process.Args`/vdso compile errors of the programs on Windows.

**Open after W3 T:** the capability gate's count is told three ways: `test/neurons/capability.zig` has 14 test blocks, neurons/README says "13 real problems" (line 23) and "12 checks" (line 284). Older than W3; to settle by reading which blocks are problems and which are limits.

### T0 proposal: the test layout (2026-12-15, for the owner's look; nothing moves before "go")

**Today:** 480 test blocks outside the golden runner (counted by `test` lines): trees 214 in 19
files in `src/test/` plus `src/tests.zig`'s one, base modules 17 inline (4 files), neurons 134 inline (27 files) and 12 in
experiments (9 programs), audit 88 inline (15 files), compare 9 (6 files), tools 5 (`tools/rules.zig`).
Plus 24 in the folded copies `src/vendor/zstrata` and `src/vendor/zsift`.

**Layout:**

    test/
      trees/        today's src/test/*_test.zig (git mv), and src/tests.zig's role
      base/         the base modules' inline tests, one file per module
      neurons/      neurons/src's inline tests, one file per source file
        experiments/  the experiment programs' inline tests
      audit/        audit's inline tests
      compare/      compare's inline tests
      tools/        tools/rules.zig's tests
      golden/       stays as it is

Each folder has one root file (`test/<part>/all.zig`) that lists its files, and `zig build test`,
`neurons-test`, `audit-test`, `compare-test` keep their names and now run these roots. `test-all`
and `check-all` are unchanged for the owner.

**One Zig rule decides how a moved test reaches the code:** a file can only `@import` files inside
its module's own folder. Today's trees tests use `@import("../data.zig")`, which works only because
their root, `src/tests.zig`, sits in `src/`. From `test/trees/` that path is outside. Two ways:

- **A (recommended): by name.** Each test root imports the parts as the named modules they already
  are (`zarbor`, `zneuro`, `audit`, `compare`, the base modules), and a test writes
  `zarbor.data` instead of `@import("../data.zig")`. Trees' root (`src/root.zig`) exports 3 more
  files (`bin_edges`, `builder`, `symmetric`). Tests then see what a module exports, and the top
  folder stays clean.
- **B: by path.** One root file per part at the repository's top (`test_trees.zig`, ...), whose
  folder (the top) contains everything, so tests keep `../../src/data.zig`-style paths. Fewer
  edits, but 6 new files at the top, and Zig refuses a file reached both by path and as a named
  module in one test build, which the base modules would hit.

**Helpers made `pub`** (owner 2026-12-15: allowed). About 67 names the code itself uses and a moved
test calls (a text scan; the compiler confirms the exact list at each move). Test-only helpers
declared in these files (about 33, e.g. `analyzed`, `makeData`) move with the tests and stay
private there.

| file | becomes `pub` |
|---|---|
| `audit/src/adversarial.zig` | analyzedThreads, files, noise |
| `audit/src/analyze.zig` | Fixture |
| `audit/src/assoc.zig` | Col, spearman, standardise |
| `audit/src/bars.zig` | drawn |
| `audit/src/clean.zig` | cleaned |
| `audit/src/report.zig` | columnLine |
| `audit/src/signal.zig` | PredGroup, aucFromGroups, fold, nameOf, noise |
| `audit/src/strings.zig` | count |
| `audit/src/table.zig` | bom |
| `audit/src/target_rate.zig` | binEdges, feature, share |
| `compare/src/agree.zig` | model |
| `compare/src/load.zig` | seed1 |
| `neurons/experiments/combo.zig` | Row, markFronts |
| `neurons/experiments/hubgroups.zig` | freeMembers, membersOf |
| `neurons/experiments/shapeproof.zig` | Mode, dropout_mode, has, shape_mode |
| `neurons/src/capability.zig` | ch, run |
| `neurons/src/challenges/checkable.zig` | Challenge, UnionFind, negamax, permutation, permutationIndex |
| `neurons/src/challenges/volumes.zig` | alive |
| `neurons/src/engine/assemble.zig` | Line |
| `neurons/src/engine/conv.zig` | Conv, Grid, around, backwardPlain, forwardPlain |
| `neurons/src/engine/cpu.zig` | Spec |
| `neurons/src/engine/eval.zig` | Spec |
| `neurons/src/engine/placement.zig` | Backend |
| `neurons/src/engine/reference.zig` | Spec, gradCheckDrop |
| `neurons/src/engine/rowmath.zig` | Spec |
| `neurons/src/engine/runner.zig` | Shared, Slot, TaskState |
| `neurons/src/engine/sweep.zig` | Spec |
| `neurons/src/engine/trainer.zig` | Spec |
| `neurons/src/engine/vk_trainer.zig` | GradTiling, Spec, gpu |
| `neurons/src/table/model.zig` | Spec, version |
| `tools/rules.zig` | contains, findCycles, isCodeOrDocument, partOf, resolve, secrets, stampPaths |

**Two exceptions to "every test moves", for the owner:**
1. The folded copies `src/vendor/zstrata` and `src/vendor/zsift` (24 tests) are zstrata's and
   zsift's code: editing them breaks their stamp check, and their tests belong to those projects.
   Proposed: they stay with the copies and are not run from `test/`.
2. Each step keeps every test it moves: T1 saves every test name per step, and each move must show
   the same names passing (a name diff, empty).

**Order** (each its own save point): T1 baseline (names per step) + tag + bundle; T2 trees;
T3 base; T4 neurons (+ experiments); T5 audit; T6 compare + tools, then `tools/rules.zig` fails a
test found outside `test/`, the READMEs' layout sections, FAMILY-MAP D5 closed, one Windows
`zig build test` on the tablet.

## Out of scope: use a big library for these

| Feature | Why not | Use instead |
|---|---|---|
| GPU training | zarbor already matches or beats the references on CPU at the sizes it targets | XGBoost/CatBoost GPU |
| Distributed or out-of-memory training | data that does not fit one machine is not zarbor's job | XGBoost/LightGBM distributed, Spark |
| Sparse input, LightGBM's feature bundling | speed and memory only, for very wide mostly-zero data | LightGBM |
| Python/R/scikit-learn bindings | integration, not results; the CLI's CSV in, CSV out covers the owner's use | the reference libraries |
| ONNX/PMML/other export | deployment into other systems | the reference libraries |
| Ranking objectives | a different problem shape (queries, groups); add only if a task needs it | LightGBM `lambdarank`, XGBoost `rank:*` |
| DART | small, occasional gain at a large speed cost | XGBoost/LightGBM `dart` |
| Tweedie and other specialist losses | added only when a task needs one; each is one objective in the same machinery | XGBoost |
