// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The CLI's usage text. Its own file so `main.zig` and `train.zig` both print it
//! without importing each other (rule 4).

pub const usage =
    \\usage: zarbor <train.csv> --label=<column> [options]
    \\
    \\  --algo=NAME         gbdt | random_forest | linear   (default gbdt)
    \\  --label=NAME        target column (required)
    \\  --pos-label=NAME    class of a string target to encode as 1
    \\                      (default: classes sorted, so "No"<"Yes" -> Yes=1)
    \\  --drop=NAME         exclude a column; repeatable
    \\  --valid-frac=F      fraction held out for validation (default 0.2)
    \\  --split-seed=N      seed for the validation split (default 1)
    \\  --max-bytes=N       CSV size cap in bytes (default 1<<31)
    \\  --split-col=NAME    column assigning rows to train(<0.5)/valid(>=0.5);
    \\                      overrides --valid-frac, and is dropped as a feature
    \\  --extra-train=FILE  more labelled rows (e.g. a competition's original
    \\                      dataset), added to training only, never validated on
    \\  --extra-weight=W    weight of each --extra-train row (default 1)
    \\  --weight-col=NAME   per-row weights (numeric, >= 0); dropped as a feature
    \\  --init-col=NAME     per-row starting raw score (one per class under softmax,
    \\                      comma-separated); dropped as a feature; pass it to
    \\                      predict too
    \\  --init-model=M.zm   keep boosting a saved gbdt model on this file; saves
    \\                      its trees followed by the new ones
    \\  --save=FILE         write the trained model to FILE
    \\
    \\other commands:
    \\  zarbor predict <data.csv> --model=M.zm [--out=P.csv] [--id-col=id]
    \\  zarbor blend   <data.csv> --models=A.zm,B.zm [--weights=1,2] [--out=P.csv]
    \\  zarbor info    --model=M.zm
    \\  zarbor profile <data.csv>   what is in the file, before any model
    \\  zarbor cv      <train.csv> --label=<column> [--folds=5]
    \\  zarbor tune    <train.csv> --label=<column> [--search=random]
    \\  zarbor explain [data.csv] --model=M.zm   importance and SHAP values
    \\  zarbor --version   the family's version and the build's commit
    \\
    \\predict and blend bin the new data with the schema stored in the model,
    \\so categorical levels map to the same bins they did in training. Pass
    \\--label=NAME as well to score against a labelled holdout; it is decoded
    \\with the model's own class order, not the holdout file's.
    \\
    \\Any Config field is also a flag, e.g.:
    \\  --n_rounds=800 --learning_rate=0.05 --max_depth=7 --lambda=2.0
    \\  --grow_policy=lossguide --max_leaves=64 --subsample=0.8
    \\  --colsample_bytree=0.8 --early_stopping_rounds=50 --n_threads=16
    \\  --eval_metric=logloss   what early stopping, cv and tune score by
    \\
    \\XGBoost-style is the default; LightGBM-style is:
    \\  --grow_policy=lossguide --max_leaves=64 --sampling=goss
    \\
    \\Each algo sets its own defaults for anything you do not pass:
    \\  --algo=random_forest   bagged, unshrunk, 1024-leaf trees, sqrt(p)/split
    \\  --algo=linear          L-BFGS + L1/L2 on the binned design matrix
    \\
++ @import("runrec.zig").usage;
