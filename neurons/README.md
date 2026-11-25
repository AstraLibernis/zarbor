# zneuro

Neural networks in Zig that scale from one CPU core to the whole GPU. One
network spec and one parameter layout; several backends (a plain reference,
a fast CPU one, Vulkan compute on the GPU), chosen by measurement.

The training methods are always the same; only the data and the targets
change. Every method here earned its place by a measurement (most in
zweave), recorded in `docs/PLAN.md` under "What users taught it".

Status and milestones: `docs/PLAN.md`. Numbers: `docs/measurements.md`.

```
zig build test                 # reference, gradient checks, GPU smoke test
zig build run -- info          # which GPU it would use
```

## Train on any data

A CSV file, one example per row: the first N columns are the inputs, the
rest the targets (a header line is skipped).

```
zneuro train data.csv --inputs 32 --layers 128,128 --loss softmax --out model.zn
zneuro predict model.zn new.csv          # outputs, or error and share right if targets are included
```

| Option | Default | What it does |
| --- | --- | --- |
| `--layers 64,64` | 64,64 | hidden layer widths |
| `--act relu\|tanh\|leaky_relu\|sigmoid\|softplus\|elu\|identity` | relu | hidden activation (ReLU beat tanh on every problem measured) |
| `--optimizer adam\|momentum`, `--momentum 0.9` | adam | the update rule; momentum is plain gradient descent with momentum |
| `--weight-decay W` | 0 | decoupled (AdamW): every step pulls each parameter toward zero by lr·W·w |
| `--dropout D` | 0 | while training, each hidden output is zeroed with chance D (kept ones scaled by 1/(1-D)); predictions use the whole network |
| `--schedule constant\|step:EVERY:FACTOR\|cosine[:MIN]` | constant | learning rate times FACTOR every EVERY steps, or half a cosine down to MIN of it |
| `--loss mse\|softmax\|softmax:A,B` | mse | numbers, one choice among the targets, or several choices |
| `--lr --batch --steps --seed` | 0.003, 32, 20000, 1 | nudge size, examples per nudge, most nudges |
| `--holdout 0.1` | 0.1 | share held back to watch; 0 turns early stopping off |
| `--check-every 100 --patience 20` | | stop after 20 checks without a new best (3 stopped on plateaus: spirals 91% vs 99.8%) |
| `--keep-last` | off | end at the last step instead of the best checked one |
| `--no-shuffle` | off | keep the file's order (rows are shuffled by default) |
| `--ensemble P` | 1 | P networks from different starts, averaged when predicting |
| `--backend cpu\|vk` | cpu | where to train |

## As a library

```zig
const zneuro = b.dependency("zneuro", .{ .target = target, .optimize = optimize }).module("zneuro");
```

| Method | Module | For |
| --- | --- | --- |
| Train with shuffling, a held-back part, early stopping, best point kept | `fit.fit` | every problem |
| Shuffle, split, augment by index maps (symmetries), replay window of rounds | `data` | preparing data; loops that make their own data |
| Snapshot and restore the whole trainer (both backends) | `Trainer.snapshot`, `save`, `restore` | keeping the best point; refusing a worse network (ratchet) |
| Targets from episodes: final result, one-step TD, or the lambda-return | `targets.lambdaReturn` | sequences, games, trajectories |
| Ensemble prediction (probabilities averaged) | `eval.predictMean` | populations |
| Save and load a trained model | `model.encode`, `model.decode` | using a model later |
| Learning-rate sweep, best of a population, held-out loss | `sweep`, `eval` | tuning |

Shaders are compiled with glslc from the per-user shaderc (`%USERPROFILE%\.local\shaderc`
on Windows; set `VKPREFIX` to point elsewhere).

LGPL-3.0-or-later (`COPYING.LESSER`, with the GPL in `COPYING`).
