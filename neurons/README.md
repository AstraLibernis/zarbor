# zneuro

Part of the zarbor family: how the parts connect, and every program, in [../README.md](../README.md).

Neural networks in Zig that scale from one CPU core to the whole GPU. One
network spec and one parameter layout; several backends (a plain reference,
a fast CPU one, Vulkan compute on the GPU), chosen by measurement.

The training methods are always the same; only the data and the targets
change. Every method here earned its place by a measurement (most in
zweave), recorded in the archived plan under "What users taught it".

Status: open work is in the family plan, [`../docs/PLAN.md`](../docs/PLAN.md) (section "Open work
in the parts"). The table work of 2026-11-30 to 2026-12-01, its findings, the standing lessons and
how results are kept: `docs/archive/PLAN-2026-12-15.md`.
Numbers and findings: the archived plan of 2026-11-24 to 2026-11-30,
`docs/archive/PLAN-2026-11-30.md`, which is what "docs/PLAN.md" with a
section or milestone name means below and in the code (N1-N4 timings also
in `../docs/measurements.md`, section "Neurons").

```
zig build neurons-test                 # reference, gradient checks, card against reference, experiment logic (148 tests)
zig build neurons-capability           # what zneuro can do: 13 real problems trained and scored (ReleaseFast)
zig build neurons-run -- info          # which GPU it would use
zig build neurons-allchallenges -Doptimize=ReleaseFast && zig-out/bin/allchallenges   # every challenge, 3 settings each, CPU + card
```

Passing runs print nothing but their results; a failing capability check
prints what it measured against what it needed.

## Measuring tools, with a history

The tools with a history file append their results to `docs/history/*.tsv`
in this repository (wherever they are run from), stamped with the date and
commit, so a later run shows what moved. Build with `zig build neurons-experiments`
(always ReleaseFast) and run `zig-out/bin/TOOL`. A bad argument prints the
usage and exits 2.

| Tool | Answers | History |
| --- | --- | --- |
| `allchallenges` | every challenge with the old, the fast and the best setting: score and time per pass | `allchallenges.tsv` |
| `gradients combo [--dry]` | speed x accuracy: the strongest settings combined per kind of data, the Pareto front per problem, what moved since the last run | `gradients-combo.tsv` |
| `shapeproof [--dry]` | do patch shapes help, against learning what to ignore, more neurons, unshared weights, walls (grid rules, 2-50 boards) | `shapeproof.tsv` |
| `shapeproof --dropout [--dry]` | shapes against dropout on one challenge from 1 to 200 boards | `shapeproof-dropout.tsv` |
| `patchview [--boards=N] [--dry]` | data for the patch page (docs/view/patches.html): each grid rule's true cells, a trained 5x5's weight map, the read-off shape, test boards | `docs/view/patches.json` |
| `blockspeed [fill \| profile \| volume]` | time per step of blocks on one thread, the pool and the card; `profile`: GPU time per kernel; `volume`: blocks on 8x8x8 and 16x16x16 grids (CPU) | (../docs/measurements.md; volume: docs/archive/PLAN-2026-11-30.md D1) |
| `gradients [KNOB]`, `gradients matrix` | one setting at a time against every problem | (docs/archive/PLAN-2026-11-30.md) |
| `blocksweep [size\|batch] [plain\|cpu]` | block sizes and batches on the grid rules | (docs/archive/PLAN-2026-11-30.md) |
| `selfplay [--ratchet] [--dry]` | tic-tac-toe self-play rounds to a ceiling, graded by the oracle | `selfplay-two.tsv` |
| `placecost collect N \| repeat N \| fit` | job shapes timed as the runner does; a cost model fitted on them | `placecost-shapes.tsv` |
| `goebel [OUT.csv]` | can a network build the Göbel square packing from scored parts | |
| `tablecv TABLE.csv LABEL` | a network on a raw table over zarbor's five parts; `--fold_seed=`, `--drop=`, `--bins=`, `--fourier=`; the score on its own training rows beside (a gap that grows means memorising); where each run is wrong | `tablecv.tsv` |
| `hubgroups TABLE.csv LABEL --runs=DIR` | a learned hub over groups you name (`--key=Ticket`, `--key=Name/,` for a surname), against no group and random groups of the same sizes; what the network reads from the group | `hubgroups*.tsv` |
| `shapes TABLE.csv LABEL --runs=DIR` | 17 network shapes on a raw table, each with a run record | `shapes.tsv` |

## Try it on a problem with a known answer

```
zneuro challenge spirals 8                     # which of 8 spiral arms a point is on
zneuro challenge maze 16                       # wall or open in a 16x16 maze: 62% of pixel centres from raw x, y
zneuro challenge maze 16 --fourier=6 --layers=128,128,128 --schedule=cosine   # every pixel centre (redrawn exactly), 96% of points
zneuro challenge galaxy 8 --fourier=6 --layers=128,128,128 --schedule=cosine  # 4 windings
zneuro challenge life 16 --blocks=8,8 --layers=none --batch=16 --backend=vk    # Game of Life, every board right
zneuro challenge rule 3 --blocks=8,8 --layers=none --batch=16                  # a reach-2 star rule (rules: square, plus, x, star, wind)
zneuro challenge brackets 12 --rows=3000         # balanced or not: 4,094 of the 4,096 strings (`--act=tanh`: 4,095)
zneuro challenge tictactoe 1 --rows=3000 --layers=128,128,128   # a best move: 96% of all 4,520 positions, 93% of the 2,330 it never trained on
zneuro challenge connect 8 --blocks=16,16,16,16 --layers=64 --batch=16 --steps=8000 --backend=vk   # are two cells joined
```

Kinds: spirals, maze, galaxy, noisy, smooth, life, rule (`src/challenges/challenges.zig`); with exact answers on every input: tictactoe, brackets, connect, parity, sorting (`src/challenges/checkable.zig`). `zneuro challenge` lists the levels.

Exact-answer kinds tested on every input also score the inputs training
never drew, on a second line: the full score counts inputs the network
trained on, the second is generalisation (`parity 12 --rows=3000
--act=tanh --lr=0.01`: 1.0000 on the 1,976 it never saw; `tictactoe 1` at the
default 20,000 rows draws all but 62 positions).

Every `zneuro train` option works here too: try a setting on a challenge
first, then use it on your own data. Measured over every challenge and
option (`gradients matrix`, docs/archive/PLAN-2026-11-30.md), the kind of data decides. "Fast"
and "best" come from the speed x accuracy fronts of `gradients combo`
(settings combined, seconds per run measured on CPU threads all busy, at
`--batch=64 --steps=30000`; history in docs/history/gradients-combo.tsv):

| Your data | Fast and near-best | Best (slower) | Avoid |
| --- | --- | --- | --- |
| Fine detail from a few coordinates (pictures, mazes, positions) | `--fourier=3 --schedule=cosine` on the default 64,64 (maze 16: 0.9994 in 2.4 s); for smooth detailed images (the galaxy) keep `--layers=128,128,128` (64,64 had 4.6x the error) | `--fourier=3 --layers=128,128,128,128 --schedule=cosine --patience=50` (galaxy 8: 0.9859 in 26 s) | `--act=tanh/sigmoid/softplus/elu` |
| Few rows with noise | `--act=softplus --layers=64` (0.9525 in 1.1 s); or ReLU with `--weight-decay=1` (0.945 in 0.44 s) | `--act=sigmoid --ensemble=4 --layers=64` (0.9548 in 3.6 s) | `--fourier`, `--holdout=0`; **never sigmoid or softplus with weight decay 1** (sigmoid: −0.02 of the variance explained against 0.95) |
| A smooth formula, many clean rows | the defaults (ReLU, one net: 0.9991 in 2.1 s) | `--act=softplus --fourier=3 --ensemble=4` (0.9999 in 27 s) | `--dropout`, `--weight-decay` |
| Sharp classes (which spiral arm) | `--fourier=3` on the defaults (8 arms: 0.9995 in 3.7 s, defaults 0.9961) | the same with `--patience=50` (0.9997 in 5.1 s) | smooth bends, `--weight-decay` |
| A grid where each place follows the same local rule (boards, images, cellular automata) | `--grid=HxWxC --blocks=8,8 --layers=none --batch=16 --backend=vk`: shared weights make every cell an example (Life exactly from 30 boards, on any board size); one 3x3 block per cell of the rule's reach | few boards (under ~20): a patch that matches the rule's neighbourhood; when unknown, read it off a trained 5x5 (`conv.weightMap` / `conv.maskFrom`); plenty of boards: the plain square (equal or better) | walls and locally connected blocks (learn nothing on boards); dropout (helps only from 3 to 20 boards, costs precision past 50); 4x the channels (worse); 4,4 blocks on reach-2 rules |
| Counting logic over bits or symbols (parity, balanced brackets) | `--act=tanh` (parity 12: 0.9997 against ReLU's 0.91; brackets 16: 0.9952 in 0.8 s) | `--act=tanh --lr=0.01`, wider (`--layers=256,256` for 16 bits: 0.91) | ReLU (parity 16 stays at chance) |
| Game positions (who wins, a best move) | the defaults (tic-tac-toe moves: 0.966 in 0.4 s) | `--ensemble=4` (moves 0.982 in 2.1 s); 256x3 + ensemble 4 for the winner (0.942) | |
| A question about the whole grid (are two cells joined, how many regions) | stacked blocks: `--blocks=16,16 --layers=none` (connect 0.86 in 1.6 s) | `--blocks=32,32,32,32 --layers=64 --batch=16` (regions 0.942, connect 0.941 with 16x6) | blocks with no dense layer on counting questions (regions 0.59) |

Times in the table are from one machine and one run, to compare rows with each other; they are not
what a run will take elsewhere.

Dropout, momentum, a larger learning rate and short patience helped nowhere. The capability gate
(`src/capability.zig`) holds the measured abilities and the known limits.
A change that loses an ability fails it; one that moves a limit is news for
docs/archive/PLAN-2026-11-30.md.

## Train on any data

A CSV file, one example per row: the first N columns are the inputs, the
rest the targets (a header line is skipped).

```
zneuro train data.csv --inputs=32 --layers=128,128 --loss=softmax --out=model.zn
zneuro predict model.zn new.csv          # outputs, or error and share right if targets are included
```

### A raw table: text, empty fields, a named answer column

A network reads only numbers, so a table with text has to be turned into
numbers first. `--label` does that inside zneuro (`src/table/table.zig`) and
saves how it was done in the model file, so `predict` reads another raw
table exactly as the training one was read:

```
zneuro train train.csv --label=Survived --out=model.zn
zneuro predict model.zn test.csv         # columns found by name; one line per row under a header of the classes
```

| In the table | Becomes |
| --- | --- |
| a number column | one input: the value minus the training mean, over the training spread |
| an empty number field | the value input is 0 (the mean); if training had empty fields in that column, one more input says "empty" |
| a text column | one input per value seen in training, plus one input "other" for an empty field or a value training never saw |
| `--bins=B` | each number column also as up to B bins, one input each, cut so each holds about the same number of training rows |
| the answer column | one output per class (the default), or a number with `--loss=mse` |

Nothing is judged for you: an identifier or a name column goes in like any
other, with one input per different value. `--drop=COLUMN` leaves a column
out; `--max-levels=L` leaves out text columns with more than L values. The
table is read by zarbor's reader (quoted fields, empty fields, text or
number decided per column), which zneuro uses as a dependency.

`zig build neurons-tablecv && zig-out/bin/tablecv TABLE.csv LABEL` scores a
network on a raw table over the five parts zarbor's `cv` uses, the
encoding fitted on the other four parts each time. Numbers can go in
smooth (the default), also in bins (`--bins=N`) or with Fourier bands
(`--fourier=N`): a network reads a number as one smooth scale and misses
local stretches; four bands let it see them, and fine bins mostly let it
memorise (docs/archive/PLAN-2026-12-15.md "Numbers without smoothness").

### Inspecting a model

What a network learned, not only how it scored, in the same files as
zarbor's trees so the two can be read side by side (zarbor's
[docs/runs.md](https://github.com/AstraLibernis/zarbor/blob/main/docs/runs.md)).
**In** = measured on the training rows (what it used); **out** = on rows it
never trained on (what it needs). High *in* and near zero *out*: memorised.

| Question | Where | Sample |
| --- | --- | --- |
| What did every run train, and how did it score? | `runs/index.csv`: every table `train` and every `tablecv` setup and start writes a record | |
| What does it predict for rows it never saw? | `predictions.csv`: `train`'s held-back rows; `tablecv`'s every row out of fold | out |
| How much does each column move each row's prediction? | `shap.csv`: sampling SHAP per table column (a column's encoded inputs as one), summing to the log-odds | out |
| How much score is lost without a column? | `perm_drop` in `features.csv` | out |
| What did the first layer weigh? | `weights.csv` (each weight named by input and column); `w1_abs`, `w1_abs_mean` in `features.csv` | in |
| Where is it wrong, and does that point at something it missed? | `errors.csv` (every cross-validated run of `tablecv` and `hubgroups`), `zneuro errors RECORD...`, `--page=FILE.html` | out |

    zneuro train train.csv --label=Survived --drop=Name --drop=Ticket --id-col=PassengerId --out=m.zn
    # -> record runs/20261201-133317-zneuro-train-7d6657bd
    zig-out/bin/tablecv train.csv Survived --runs=runs

### Where it is wrong

SHAP says what a model uses; it is silent about what the model misses. The
error map groups the out-of-fold mistakes by every column, every pair of
columns (numbers in equal-count bins) and any key you name, and asks two
questions of each grouping (base module `errors`, `src/base/errors.zig` at the repository root):

| Measure | Question | A fix it points at |
| --- | --- | --- |
| wrong the same way | inside a group, is the model too high (or too low) for all? | a hub over that key (passengers who share something) |
| confident and wrong | do mistakes beyond the model's own doubt gather in some cells? | look at those cells: odd cases, data errors, a missing interaction |

Each grouping gets **z** (how sure: the analysis-of-variance F test over its
cells, as a normal score, lowest over the fold seeds) and **explains** (how
useful: the share of the error a row's group-mates could account for). A
**chance bar** (the best z any grouping reaches with the errors shuffled
across rows) separates real from noise. Measured anchors: Titanic's
tickets explained 8-11% and a ticket hub gained 0.6-1.1 points, and the
weak spot fell from 10.7% to 3.0% with it; Spaceship Titanic's cabin
numbers explained 1.4% and the fix gained about 0.2; under about 0.5%
nothing was measurable.

    zneuro errors runs/RECORD... [--key=Name/,] [--table=FILE] [--page=map.html]

Every `tablecv` and `hubgroups` record gets one line and an `errors.csv`
(`--errors=off` to skip); `--page=` writes a heatmap page: every column
against every other on a fixed 0-10% scale, click for a pair's cells.
It is base module `errors` (std and base `bins` only), so every part imports it by name.

On Titanic's every-column network (tablecv, five parts) the records show
what the score alone does not: `Name` drops exactly 0 when shuffled (out
of fold every name is new, so every row reads "Name other"), while `Ticket`
keeps +0.028 ± 0.014 (passengers who travelled together share a ticket).
Read `Name`'s SHAP (0.72) with that in mind: the background rows are
training rows, whose names are known, so it measures "a known name or not".

Record options (`--no-record`, `--runs=DIR`, `--record-shap-samples=N`,
`--record-perm=N`, `--record-weights=first|all|off`, `--id-col=COLUMN`):
`zneuro train` with no arguments lists them.

| Option | Default | What it does |
| --- | --- | --- |
| `--layers=64,64` | 64,64 | hidden layer widths |
| `--act=relu\|tanh\|leaky_relu\|sigmoid\|softplus\|elu\|identity` | relu | hidden activation (ReLU for regions and boundaries: pictures, mazes, which class; tanh or softplus for counting logic such as parity and brackets, and for smooth or noisy numbers; which one wins depends on the kind of data, see the guide above) |
| `--optimizer=adam\|momentum`, `--momentum=0.9` | adam | the update rule; momentum is plain gradient descent with momentum |
| `--weight-decay=W` | 0 | decoupled (AdamW): every step pulls each parameter toward zero by lr·W·w |
| `--dropout=D` | 0 | while training, each hidden output is zeroed with chance D (kept ones scaled by 1/(1-D)); predictions use the whole network |
| `--schedule=constant\|step:EVERY:FACTOR\|cosine[:MIN]` | constant | learning rate times FACTOR every EVERY steps, or half a cosine down to MIN of it |
| `--fourier=F` | 0 | each input scaled to [-1, 1] by the data's range, plus sin and cos at F doubling frequencies; saved with the model, so `predict` applies it |
| `--loss=mse\|softmax\|softmax:A,B` | mse | numbers, one choice among the targets, or several choices |
| `--lr --batch --steps --seed` | 0.003, 32, 20000, 1 | nudge size, examples per nudge, most nudges |
| `--holdout=0.1` | 0.1 | share held back to watch; 0 turns early stopping off |
| `--check-every=100 --patience=50` | | stop after 50 checks without a new best (3 stopped on plateaus; 50 beat 20 on 7 of 8 challenges and tied the 8th) |
| `--keep-last` | off | end at the last step instead of the best checked one |
| `--no-shuffle` | off | keep the file's order (rows are shuffled by default) |
| `--ensemble=P` | 1 | P networks from different starts, averaged when predicting |
| `--backend=cpu\|vk` | cpu | where to train. Blocks (conv layers) belong on the card: one block network beats the whole CPU running 15 jobs at once from 2.9x (batch 8) to 14x (batch 256), wide blocks included (32,32,32: 9.4x); small wall networks are faster on the CPU (docs/archive/PLAN-2026-11-30.md "The card's conv kernels, tiled", "What fills the card") |

## As a library

```zig
const zneuro = b.dependency("zneuro", .{ .target = target, .optimize = optimize }).module("zneuro");
```

| Method | Module | For |
| --- | --- | --- |
| The whole training path in one call: encode, build, fit, keep what predicting needs | `recipe.train` (`Recipe`, `Trained`) | every problem: what `zneuro train` and `challenge` use |
| Input encoding: scaled inputs plus Fourier bands, kept in the model | `data.Encoding` | fine detail from few inputs (pictures, mazes, positions) |
| Problems with known answers and exact scores, as ladders (spirals, maze, galaxy, noisy, smooth, life, rule); games, grammar, graphs and algorithms tested on every input (tictactoe, brackets, connect, parity, sorting) | `challenges`, `checkable` | trying a setting; the capability gate |
| Many settings x seeds on every CPU thread and the card at once: placed by trial, planned for the finish, idle card races slow CPU runs | `runner.run`, `challenges.runMany` (`Job`, `Outcome`) | sweeps and experiments (allchallenges, gradients, matrix, combo, shapeproof, blocksweep) |
| Several independent runs as one population (each stops and keeps its best on its own; run p equals a lone run with seed + p) | `Recipe.runs`, `shuffle_seed`, `Trained.member`; `fit` `independent` | filling the card with seeds instead of a bigger batch |
| Score rows where the trainer runs (card: its own big batch; CPU: the pool) | `Trainer.setEvalData`, `evalLoss` | held-back checks, final losses |
| Stop or watch a training run from another thread | `fit` `cancel`, `progress` (`recipe.Where`) | schedulers, user interfaces |
| Build a whole from parts the network scored, with your exact fit check: greedy or repair | `assemble.greedy`, `assemble.repair` | packings, placements, anything built piece by piece |
| Blocks (conv layers) with any patch shape, on the CPU and the card; read which neighbourhood a trained block uses | `spec.Patch`, `Conv.mask`, `conv.weightMap`, `conv.maskFrom` | grids: train a big square block, read its map, keep that shape |
| Volumes: grids D boards deep, blocks with 3D windows and named 3D shapes (every backend; the card 10-25x the whole CPU) | `Grid.d`, `Conv.kd`, `spec.Solid`, `spec.Mask` (128 bits), `Recipe.block_solid`, `--grid=DxHxWxC --block-solid=NAME` | rules that read a neighbourhood in three dimensions; see docs/archive/PLAN-2026-11-30.md D1, D2, D3 |
| Hubs: every cell also reads the average of the whole grid (every backend) | `Conv.hub`, `Recipe.block_hub`, `--block-hub` | rules with a whole-grid term ("too crowded overall"): about 5x fewer wrong cells; an average cannot say odd or even (docs/archive/PLAN-2026-11-30.md H1/H2) |
| Locally connected blocks: the same window, every cell its own weights (reference and CPU; the card refuses) | `Conv.shared = false`, `Recipe.block_shared`, `vk_trainer.Trainer.supports` | the control for what sharing buys (it learned nothing in `shapeproof`) |
| Grid rules with any neighbourhood, random ones nobody picked; the patch each seed's block reads off | `challenges.Rule.mask`, `randomRule`, `Job.read_mask` / `Outcome.mask` | testing shapes without choosing them |
| GPU time per kernel of a training step | `vk_trainer.Trainer.profileStep` | finding where the card's time goes |
| Train with shuffling, a held-back part, early stopping, best point kept | `fit.fit` | every problem |
| Shuffle, split, augment by index maps (symmetries), replay window of rounds | `data` | preparing data; loops that make their own data |
| Snapshot and restore the whole trainer (both backends) | `Trainer.snapshot`, `save`, `restore` | keeping the best point; refusing a worse network (ratchet) |
| Targets from episodes: final result, one-step TD, or the lambda-return | `targets.lambdaReturn` | sequences, games, trajectories |
| Ensemble prediction (probabilities averaged) | `eval.predictMean` | populations |
| Save and load a trained model | `model.encode`, `model.decode` | using a model later |
| A raw table as numbers (text, empty fields, bins), kept in the model | `table` | `--label` tables |
| Run records in zarbor's format: predictions out of fold, SHAP, permutation, weights | `runrec` | every table run |
| Where a model is wrong: groupings of its out-of-fold mistakes, z and explains (std only) | `errors` | the error map; importable by zarbor |
| The error map from run records: report, `errors.csv`, the heatmap page | `errors_records` | `zneuro errors`, `tablecv`, `hubgroups` |
| A hub on the first N blocks only | `Recipe.hub_blocks` | group hubs over a table's rows |
| Learning-rate sweep, best of a population, held-out loss | `sweep`, `eval` | tuning |

Shaders are compiled with glslc from the per-user shaderc (`%USERPROFILE%\.local\shaderc`
on Windows; set `VKPREFIX` to point elsewhere).

## Versions

- **Since 0.1.0, tables** (unreleased, 2026-11-30 to 2026-12-01): raw
  tables (`--label`, `table`); run records (`runrec`, zarbor's format);
  group hubs over named keys (`hubgroups`, `Recipe.hub_blocks`); `tablecv`
  with fold seeds, dropped columns, bins, Fourier bands and the
  own-rows score; the error map (`errors`, `errors_records`,
  `zneuro errors`, heatmap page) written by every cross-validated run.
  Findings (Titanic, Spaceship Titanic, now archived): docs/archive/PLAN-2026-12-15.md.
- **Since 0.1.0** (unreleased, 2026-11-25): tiled conv kernels on the card
  (wide blocks 0.58x → 9.4x the CPU's 15 jobs at once); the loss kernel one
  wave per row; CPU held-back scoring fixed for populations of 4+ (an
  `@min` type narrowing wrapped to zero tasks); every challenge score
  higher-is-better (`Score.unexplained` keeps the error share); locally
  connected blocks; random grid rules; model files v5 (v4 still load);
  the placement key sees block geometry; the measuring tools above, with
  their histories.
- **0.1.0** (2026-11-25), the first tagged version: dense and conv layers on
  the reference, CPU and Vulkan backends; populations, independent runs,
  scoring on the device; `fit` with early stopping; `recipe`, `challenges`,
  `zneuro.runner` (every CPU thread and the card); model files v4; the
  capability gate (12 checks). Built and tested with Zig 0.17.1 (tag
  `zig-0.17.1`), on zstrata 0.2.0.

`zig build neurons-experiments` compiles every experiment without running it.

LGPL-3.0-or-later (`COPYING.LESSER`, with the GPL in `COPYING`).
