# Run records

Every training leaves a record of what was trained, on what, how it scored, and what the model
relied on. `zarbor` (`train`, `cv`) and `zneuro` (`train`, `tablecv`) write the same format,
through one module (`src/record.zig`), so the records of both tools read as one table.

The point is comparison: a hundred runs is still a small amount of data, but it is what shows
whether two models learned the same thing, whether a setting changed what a model uses, and
which columns a model memorised rather than learned.

## Where

```
runs/
  index.csv                          one line per run
  20261201-131847-zarbor-cv-1f3d142c/
    run.csv  predictions.csv  shap.csv  features.csv  [weights.csv]  [trials.csv]
```

- `runs/` beside the saved model (`--save`, `--out`), else in the working directory.
  `--runs=DIR` puts it elsewhere; `--no-record` writes nothing.
- The folder name is `YYYYMMDD-HHMMSS-<tool>-<fingerprint>` (UTC). The fingerprint is a hash
  of the tool, the data file's sha256, and every flag that changes what is trained, in any
  order. Output paths and thread counts are left out. Two runs with the same fingerprint
  trained the same thing; a second run within the same second gets `-2`.
- Kaggle work keeps its records in `~/workspace/kaggle/work/<competition>/runs/`, never in a
  repository.

## Files

Every line of every file starts with the `run_id`, so files from many runs concatenate
(`tail -n +2 runs/*/features.csv`) into one table. Files that grow with the model are in long
format (one line per row × column × measure), so runs with different columns still line up.

| File | One line per | Columns |
|---|---|---|
| `index.csv` | run | `run_id,tool,started,data,data_sha256,label,model,metric,score,sample,rows,seconds,fingerprint` |
| `run.csv` | setting or result | `run_id,key,value` |
| `predictions.csv` | row × output | `run_id,row,id,fold,sample,label,output,pred,raw` |
| `shap.csv` | row × output × column | `run_id,row,id,fold,output,column,value` |
| `features.csv` | column × measure | `run_id,column,input,measure,value,sd,sample` |
| `weights.csv` (networks) | first-layer weight | `run_id,fold,network,layer,input,column,neuron,value` |
| `trials.csv` (`tune`) | trial, best first | `run_id,rank,score,folds,ms,steps,params` |

### `tune`

`tune` records its winner. The re-run that verifies the winner (the same folds, from scratch) is
explained fold by fold, as `cv` records its folds: `predictions.csv` holds the winner's
out-of-fold predictions, `shap.csv` and `features.csv` its explanations. `run.csv` holds the
winner's settings as applied (`cfg.*`) and as searched (`tune.best`), the search
(`tune.search`, `tune.trials`, `tune.seed`), the searched score and `score.oof` from the re-run.
`trials.csv` lists every full-fidelity trial; `steps` is the rounds kept under early stopping.

### `run.csv`

`tool`, `version`, `commit` (`git describe` of the build), `started`, `data`, `data_sha256`,
`fingerprint`, `command` (the arguments as typed), one `arg.<flag>` per flag, then every
setting actually used, defaults included (zarbor: `cfg.gbdt.tree.max_depth` and so on), the
model, row counts, scores (`score.valid`; `score.oof` and `score.oof.<repeat>` for cv) and
`seconds`. `per_row_files` or `shap_skipped` say why a file is missing.

### `predictions.csv`

Only rows the model did not train on: the holdout of `train`, every row out of fold for `cv`
(and again per repeat). `row` is the 0-based data row of the training file, `id` the
`--id-col` value, `fold` the fold (repeat × folds + fold; 0 for a holdout), `label` the
encoded answer, `output` the class under softmax (else 0), `pred` the natural-scale prediction
(a probability for a classifier), `raw` the raw score (log-odds for logistic).

### `shap.csv`

SHAP values of the same out-of-sample rows (at most `--record-shap-rows`, default 5000;
`--record-shap=off` turns them off). One line per row, output and column, plus a column
`(bias)`: for each row and output, the values plus the bias equal `raw` exactly.

- zarbor: exact TreeSHAP (path-dependent, as XGBoost's `pred_contribs`); exact for linear models.
- zneuro: sampling SHAP (`src/inspect.zig`), interventional, against a background of training
  rows. A network's encoded inputs (`Sex=female`, `Age:empty`) are one column: the raw table
  column they came from, so both tools answer the same question.

### `weights.csv` (networks)

Every first-layer weight: `fold` as in `predictions.csv`, `network` the member of an ensemble
(0 for one network), `layer` 0, `input` the encoded input (`Sex=female`, `Age empty`), `column`
the table column it came from, `neuron` the first hidden unit, `value` the weight. With
`--fourier` an input's bands share its name.

### `features.csv`

One line per column and measure; `sample` says what it was measured on.

| measure | sample | what it says |
|---|---|---|
| `gain` | in | trees: loss reduction from splits on the column, summed over the model |
| `cover` | in | trees: training weight (hessian) that reached those splits |
| `splits` | in | trees: how many splits test the column |
| `w1_abs` | in | networks: absolute first-layer weights summed over neurons (mean over an ensemble's members and over folds); one line per encoded input, and per column (`input` = `(column)`) the sum over its inputs |
| `w1_abs_mean` | in | networks, per column: `w1_abs` divided by the column's inputs. The sum grows with a text column's values; the mean does not |
| `shap_mean_abs` | out | mean \|SHAP\| over the out-of-sample rows and outputs |
| `perm_drop` | out | the score lost when the column is shuffled across the out-of-sample rows (`--record-perm=N` shuffles, default 5); negative means shuffling helped |

`sd` is the spread: over folds for cv, over shuffles for a single model's `perm_drop`, empty
where there is one value. `input` is the model input for networks (one line per encoded input
for `w1_abs`), else the column again.

`perm_drop` is in the run's metric (`index.csv`): zarbor's `--eval_metric` (AUC by default for
a classifier), a network's accuracy, or for a network on numbers the mean squared error.

**Sampling SHAP's background.** A network's absent columns take values from training rows.
For a column whose values are all new out of sample (a name, out of fold), every explained
row reads "other" while the background rows read known values, so its SHAP measures "a known
value or not", while its `perm_drop` is exactly 0. On Titanic: `Name` 0.72 and 0.

**Reading them together.** `in` measures say what the model used while fitting; `out` measures
say what it needs on rows it has not seen. A column high in `gain` or `shap_mean_abs` but near
zero (or negative) in `perm_drop` is memorised: an identifier, a ticket number, a name.

## Measurements that are not here

- `zarbor explain` computes the same importance and SHAP for a saved model on any data.
