# compare

Part of the zarbor family: how the parts connect, and every program, in [../README.md](../README.md).

Every engine of the family on the same table and the same folds, side by side. A model's
score alone says little: compare shows it next to the others, with the noise drawn in.

```
zig build -Doptimize=ReleaseFast

zig-out/bin/compare TABLE.csv ANSWER [--drop=COLUMN]...    train four models, then compare
zig-out/bin/compare records DIR... [--page=FILE]           compare run records made earlier
```

`compare TABLE.csv ANSWER` trains boosted trees, a random forest, the linear model (all
`zarbor cv`) and the default network (`tablecv`), each on its defaults, on the same 5 folds
under fold seeds 1 to 3. Each program writes run records ([docs/runs.md](../docs/runs.md))
into one folder; compare reads them back. `compare --help` lists the options.

## What it prints (and puts on the page)

1. **Right out of fold**: per model the share of rows right under each fold seed, the mean
   and the range, and the **noise floor**: the widest range of one model over the fold
   seeds. A gap between two means smaller than that is not a difference.
2. **Who is right on which rows**: per pair of models, rows both get right, only one, both
   wrong, against what independent mistakes would give; the rows no model ever gets right.
3. **What each model relied on**: per table column the score lost when it is shuffled, and
   its share of the model's mean |SHAP|, from each record's `features.csv`.

The page is one HTML file (`compare.html` in the runs folder, or `--page=FILE`) with the
same numbers; open it in a browser.

## What it refuses

compare works through run records only, so it compares whatever wrote one, and it links no
engine. Records are refused, with the reason, unless they are of one data file (by sha256)
and answer column, with the same rows and answers, and under each fold seed the same fold
for every row. Two-class answers only for now.

## Reading the records

- A model is what a record trained, apart from the fold seed and the start: its tool, its
  `model` and `setup` lines and every flag that changes what is trained.
- Trees put their repeats into one record; networks write one record per fold seed and
  start. Both become starts of one model; a score is the mean of the starts.
- Two models that predicted every row alike are reported as one model under two
  descriptions.

## Files

```
src/main.zig           the command line
src/run.zig            the engines' programs, called with the same folds
src/load.zig           records into models, fold seeds and starts; the refusals
src/scores.zig         the scores table and the noise floor
src/agree.zig          agreement between pairs of models
src/relied.zig         shuffle loss and SHAP share per column
src/page.zig           the page: compare_page.html with the data embedded
```

Tests: `zig build compare-test`. A planted break: `zig build compare-mutate -- <file> <old>
<new> <label>` (paths below `compare/`). Plan and status: [docs/PLAN.md](../docs/PLAN.md)
section 8, F3.
