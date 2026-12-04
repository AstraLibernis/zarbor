# zarbor

Gradient-boosted trees (XGBoost-, LightGBM- and CatBoost-style), random forests and
regularised linear models for tabular CSV data. Written in Zig, with no dependencies.
Cross-validation and hyperparameter search are built in, so the whole loop runs in one
process.

    zig build -Doptimize=ReleaseFast

    ./zig-out/bin/zarbor train.csv --label=y --save=m.zm        # train, hold-out score
    ./zig-out/bin/zarbor predict test.csv --model=m.zm --out=p.csv
    ./zig-out/bin/zarbor cv   train.csv --label=y --folds=5
    ./zig-out/bin/zarbor tune train.csv --label=y --trials=60 --confirm=3
    ./zig-out/bin/zarbor profile train.csv                     # what is in the file
    ./zig-out/bin/zarbor explain test.csv --model=m.zm --shap=s.csv   # importance, SHAP values

## What it does

| | |
|---|---|
| **XGBoost-style** (default) | depthwise trees; reproduces XGBoost's trees through 500 rounds |
| **LightGBM-style** | `--grow_policy=lossguide --max_depth=0 --max_leaves=31`, GOSS, linear leaves, optimal categorical splits |
| **CatBoost-style** | `--grow_policy=symmetric`: oblivious trees, ordered target statistics, combinations, MVS/Bayesian bootstrap, ordered boosting, permutations |
| **Random forest** | `--algo=random_forest`; better and 2-3x faster than scikit-learn's on the benchmark |
| **Linear** | `--algo=linear`: logistic or linear regression with L1 + L2; scikit-learn's optimum, 3x faster |
| **Binning** | four policies (XGBoost's, LightGBM's, CatBoost's, uniform), any number of bins |
| **cv** | pooled out-of-fold score, repeated fold seeds, grouped folds |
| **tune** | random, grid, Bayesian (TPE) and bandit search; warns when a winner sits at the edge of its range; re-scores leaders on unseen folds |

Binary classification and regression. Models save to one file holding the model and its
binning schema, so new data is binned exactly as in training. Results are bit-identical at
any thread count.

## Inspecting a model

What a model learned, not only how it scored. **In** = measured on the rows the model trained
on (what it used); **out** = on rows it never saw (what it needs to generalise). A column that is
high *in* and near zero *out* was memorised.

| Question | Command | Sample |
|---|---|---|
| What did every run train, and how did it score? | `runs/index.csv` (every `train` and `cv` writes a record; [docs/runs.md](docs/runs.md)) | |
| Which columns did the trees split on most? | `zarbor explain --model=m.zm` (gain, cover, splits); `features.csv` of a record | in |
| How much did each column move each row's prediction? | `zarbor explain data.csv --model=m.zm --shap=s.csv` (exact TreeSHAP); `shap.csv` of a record | the rows given; the record: out |
| What does the model predict for rows it never saw? | `zarbor cv ... --oof=oof.csv`; `predictions.csv` of a record | out |
| How much score is lost without a column? | `perm_drop` in a record's `features.csv` (`--record-perm=N`) | out |
| Is a difference between two settings more than fold noise? | `zarbor cv ... --repeats=N` | out |

    zarbor cv train.csv --label=Survived --drop=Name --drop=Ticket --id-col=PassengerId --eval_metric=accuracy
    # -> record  runs/20261201-132306-zarbor-cv-e09123a9

On Titanic that record shows `PassengerId` 4th by mean |SHAP| and last by `perm_drop`
(-0.008: shuffling it helps): the trees memorise passenger numbers.

## Is it right? Is it fast?

Given the same data and settings, zarbor grows the same trees as XGBoost, LightGBM and
CatBoost, to the 6-decimal print precision. On a 535k-row benchmark (2026-10-07) its model
work is faster than XGBoost, LightGBM and scikit-learn, and than CatBoost except under
CatBoost's default settings (2026-10-08 for the CatBoost rows):

| | reference | AUC gap | speed |
|---|---|---:|---:|
| gbdt depthwise | XGBoost | 0.000016 | 1.39x faster |
| gbdt leafwise | LightGBM | 0.000008 | 1.16x faster |
| random forest | scikit-learn | zarbor ahead by 0.0033 | 2.0x faster |
| logistic regression | scikit-learn | 0.000013 | 3.8-6.6x faster |
| linear regression | scikit-learn | 0.0001% of RMSE | 1.7x faster |
| symmetric trees | CatBoost | 0.000047 | 1.26x faster |
| ordered boosting | CatBoost | 0.000055 | 1.16x faster |
| CatBoost's default settings | CatBoost | 0.000138 | 1.7x slower |
| CSV parsing | pandas | | 4.7x faster |

![zarbor against the standard implementation of each model: model time and accuracy gap](bench/arena/fig_light.png)

Evidence, method and the known differences are in [docs/correctness.md](docs/correctness.md).
The comparisons against the reference libraries are Python second-source checks. They are not
part of this repository: they live in the private checks repository `AstraLibernis/zchecks`,
folder `zarbor/`, where `zarbor/parity/parity.py` reruns the tree-for-tree checks in under a
minute. Nothing in zarbor's build, tests or tools calls them.

## When to use it

For the best score with the least effort, LightGBM or CatBoost are mature and well tuned.
zarbor is worth reaching for when:

- **you are blending.** An independent implementation decorrelates errors. On House Prices, a
  zarbor + LightGBM blend beat either alone in 20 of 20 fold seeds (−0.00206 RMSE); two zarbor
  configurations blended gained nothing.
- **the model is a random forest or a linear fit**, where zarbor is faster and at least as
  accurate.
- **you want one static binary**, no Python environment, with CV and search in-process.
- **you want to know what the reference actually computes.** Building zarbor found, among
  other things, that LightGBM ranks GOSS rows by `|g*h|` (its docs say `|g|`) and skips
  features in descendants after one bad node.

It is deliberately not everything those libraries are: binary and regression targets on dense
tables, on one machine, from the command line. Multiclass, feature importance and SHAP, sample
weights, more losses and monotonic constraints are planned; GPU, distributed training,
language bindings and export formats are out of scope. See [docs/PLAN.md](docs/PLAN.md).

## Documentation

- [docs/guide.md](docs/guide.md): every command and setting, and what zarbor does with your
  data: CSV rules, missing values, categoricals, binning, memory, cv, tune.
- [docs/correctness.md](docs/correctness.md): parity with each reference, speed, the stress
  run, how the code is tested, open questions.
- [docs/measurements.md](docs/measurements.md): the measured numbers behind code-level
  decisions.
- [docs/runs.md](docs/runs.md): the run record every training writes, file by file.
- [docs/PLAN.md](docs/PLAN.md): purpose, the next five features in order, and what is out of
  scope.
- [docs/archive/](docs/archive/README.md): design notes, pre-registered experiments and
  investigations, kept as history.

## Build and test

Requires Zig 0.17.0.

    zig build -Doptimize=ReleaseFast   # the binary; plain `zig build` is Debug, several times slower
    zig build test                     # unit tests
    zig build golden                   # CLI end to end on Titanic vs test/golden/expected
    zig build test-tsan                # ThreadSanitizer
    zig build check                    # compile every artifact, test and benchmark

## Layout

- `src/cli/`: the `zarbor` command, one file per subcommand, using the library only through
  `src/root.zig`.
- Data: `csv.zig` parses (on vendored [zsift](https://github.com/AstraLibernis/zsift)),
  `base/profile.zig` describes, `data.zig` and `bin_edges.zig` bin, and `schema.zig` re-bins new
  files.
- Trees: `tree.zig`, `builder.zig`, `hist.zig`, `split.zig`, `partition.zig`, `symmetric.zig`
  (CatBoost-style), `leaf_linear.zig`.
- Models: `booster.zig` (+ `goss.zig`), `forest.zig`, `linear.zig` (+ `lin_solve.zig`);
  `fitted.zig` puts them behind one interface, and `model.zig` is the file format.
- Settings and evaluation: `config.zig`, `objective.zig`, `metric.zig`, `cv.zig`, `tune.zig`.
- Runtime: `base/pool.zig` (thread pool, a base module imported as `pool`), `prof.zig` (`--profile=1`).
- Tests: `src/test/`; end to end, `test/golden/`. Benchmarks: `bench/` (Zig; `zig build tools`
  runs `bench/tools.zig`). The table above was measured by `zarbor/arena/arena.py` in the checks
  repository (`AstraLibernis/zchecks`, private); its recorded result is
  `bench/arena/scoreboard.json`, from which `zig build tools -- figure` writes
  `bench/arena/scoreboard.html`. `bench/arena/fig_light.png` is a screenshot of that page, committed
  2026-10-08 and made with a headless browser (playwright's chromium, by the former
  `bench/arena/render_figure.py`); the project no longer regenerates it.

## License

LGPL-3.0-or-later · Copyright (C) 2026 AstraLibernis

zarbor is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See `COPYING.LESSER`, which builds on the GNU General Public License in `COPYING`.

In short: any program, open or closed, may use this library, but the library itself and every change to it stay free.

Versions up to and including commit `155f317` were released under the MIT License; copies obtained under those terms keep them.

Contributions are welcome under the [Developer Certificate of Origin](https://developercertificate.org/): sign off each commit with `git commit -s`. You keep the copyright on your contribution.
