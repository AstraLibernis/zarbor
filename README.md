# zarbor

A family of tabular models for CSV data, written in Zig: gradient-boosted trees, random
forests and linear models; neural networks on the CPU or the GPU; a data audit before any
model; and a comparison that trains them all on the same folds. The parts share one base, one
run record and one way to type options.

    zig build -Doptimize=ReleaseFast        # every program into zig-out/bin/

## The parts and how they connect

```
                     ┌────────────────────────────────────────────────────┐
                     │ base  (src/base/)                                  │
                     │ args · csv · folds · record · metric · inspect ·   │
                     │ profile · bins · errors · errmap · zstrata (pool,  │
                     │ sorts, GPU layer: a folded copy of that library)   │
                     └───────▲──────────────▲──────────────▲──────────────┘
                             │              │              │
          ┌──────────────────┴──┐   ┌───────┴────────┐  ┌──┴───────────────┐
          │ trees  (src/)       │   │ neurons        │  │ audit  (audit/)  │
          │ zarbor: gbdt,       │   │ (neurons/)     │  │ zscour: what is  │
          │ forest, linear      │   │ zneuro + tools │  │ wrong in the CSV │
          └──────────▲──────────┘   └───────▲────────┘  └──────────────────┘
                     │ zarbor cv            │ tablecv
                     └──────────┬───────────┘
                     ┌──────────┴──────────────────────┐
                     │ compare  (compare/)             │
                     │ every engine, same folds, one   │
                     │ scoreboard, agreement, reliance │
                     └─────────────────────────────────┘
```

| Part | Folder | Programs | Read more |
| --- | --- | --- | --- |
| trees | `src/` | `zarbor` | [src/README.md](src/README.md), [docs/guide.md](docs/guide.md) |
| neurons | `neurons/` | `zneuro`, 17 experiment programs | [neurons/README.md](neurons/README.md) |
| audit | `audit/` | `zscour` | [audit/README.md](audit/README.md) |
| compare | `compare/` | `compare` | [compare/README.md](compare/README.md) |
| base | `src/base/` | (modules every part imports by name) | [docs/FAMILY-MAP.md](docs/FAMILY-MAP.md) |

What ties them together:

- **One run record.** Every training (`zarbor train` and `cv`, `zneuro train`, `tablecv`,
  `hubgroups`, `shapes`) writes the same folder of small CSV files under `runs/`: what was
  trained, how it scored, out-of-fold predictions, SHAP, permutation importance, weights
  ([docs/runs.md](docs/runs.md)). compare and `zneuro errors` read them back.
- **One fold dealer.** Base `folds` deals rows the same way for every engine, so a fold seed
  means the same split for trees and networks, and compare can line them up row by row.
- **One option syntax.** Positionals for data files and command words, `--key=value` for
  options, `--flag` for switches (base `args`). A key typed without its value is answered with
  the spelling: `--steps takes a value: write --steps=VALUE`.
- **One build.** `router.zig` names every part, program and module; `build.zig` builds them
  all; `zig build rules` checks that parts import each other only by name, with no import
  cycles, and that no data is in git.

## Every program

| Program | Command | What it does |
| --- | --- | --- |
| `zarbor` | `zarbor TRAIN.csv --label=COLUMN [--algo=gbdt\|random_forest\|linear]` | train, score on a held-out share, save a model |
| | `zarbor predict TEST.csv --model=M.zm --out=P.csv` | a saved model's predictions |
| | `zarbor blend ...` | several saved models' predictions, blended |
| | `zarbor cv TRAIN.csv --label=COLUMN [--repeats=N]` | cross-validation in one process; a run record |
| | `zarbor tune TRAIN.csv --label=COLUMN --trials=N` | hyperparameter search (random, grid, TPE, bandit) |
| | `zarbor profile TRAIN.csv` | what is in the file, column by column |
| | `zarbor explain TEST.csv --model=M.zm [--shap=S.csv]` | importance and exact TreeSHAP |
| | `zarbor info --model=M.zm` | what a saved model holds |
| `zneuro` | `zneuro train TABLE.csv --label=COLUMN` (or `DATA.csv --inputs=N`) | train a network, save it; a run record |
| | `zneuro predict MODEL DATA.csv` | a saved network's answers, or its score |
| | `zneuro challenge KIND LEVEL` | a problem with a known answer, trained and scored |
| | `zneuro errors RECORD... [--key=COLUMN]` | where a model is wrong, from its run records |
| | `zneuro info`, `zneuro place`, `zneuro bench` | the GPU; CPU against card; a timing job |
| `zscour` | `zscour DIR` or `zscour --train=FILE --test=FILE` | audit the CSV files before any model |
| `compare` | `compare TABLE.csv ANSWER [--drop=COLUMN]...` | trees, forest, linear and network on the same folds, side by side |
| | `compare records DIR...` | the same from run records made earlier |
| `tablecv` | `tablecv TABLE.csv LABEL [--fold_seed=N] [--drop=COLUMN]...` | a network cross-validated on a raw table (compare runs it) |
| experiments | `hubgroups`, `shapes`, `gradients`, `allchallenges`, `shapeproof`, `selfplay`, `volshape`, ... | neurons' measuring tools; the list with options: [neurons/README.md](neurons/README.md), `zig build --help` |
| `bench-gentable` | `zig build bench-gentable -- [--rows=N] [--from=TABLE --label=COLUMN]` | a seeded table for training and timing |

Each program prints its usage when run without arguments.

## Build and test

Requires Zig 0.17.0. The family has one version, in `build.zig.zon` (0.7.0); every program prints
it, with the commit it was built from, for `--version`, and every run record stores both.

    zig build -Doptimize=ReleaseFast    # every program; plain `zig build` is Debug, several times slower
    zig build check                     # compile everything; the family's rules
    zig build check-all                 # every fence: test-all, golden, neurons-capability, rules
    zig build test-all                  # every part's unit tests
    zig build golden                    # zarbor end to end against expected outputs
    zig build neurons-capability        # what the networks are measured to do (ReleaseFast)

Every test lives in `test/`, one folder per part: `test/trees/`, `test/base/`, `test/neurons/`
(with `experiments/` and the capability gate), `test/audit/`, `test/compare/`, `test/tools/`;
`test/golden/` is the end-to-end fence. A test reaches the code by module name (`zarbor`,
`zneuro`, `audit`, ...), and `zig build rules` fails on a test block anywhere else. The folded
copies in `src/vendor/` keep their own tests. `zig build <step> -Dtest-list` prints a step's
test names without running them.

## Documents

- [docs/FAMILY-MAP.md](docs/FAMILY-MAP.md): every file of the family, where it came from and
  why it is where it is; the decisions behind the layout.
- `plans/zarbor/PLAN.md`: what is done, what is next, what is out of scope. Outside this repository: since 2026-12-16 every plan (and the archived part plans, `plans/zarbor/archive/`) lives in the owner's central plans folder.
- [docs/runs.md](docs/runs.md): the run record, file by file.
- [docs/measurements.md](docs/measurements.md): the measured numbers behind code decisions.
- [docs/guide.md](docs/guide.md) and [docs/correctness.md](docs/correctness.md): the trees'
  commands and settings, and their parity with XGBoost, LightGBM, CatBoost and scikit-learn.

## License

LGPL-3.0-or-later · Copyright (C) 2026 AstraLibernis

zarbor is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See `COPYING.LESSER`, which builds on the GNU General Public License in `COPYING`.

In short: any program, open or closed, may use this library, but the library itself and every change to it stay free.

Versions up to and including commit `155f317` were released under the MIT License; copies obtained under those terms keep them.

Contributions are welcome under the [Developer Certificate of Origin](https://developercertificate.org/): sign off each commit with `git commit -s`. You keep the copyright on your contribution.
