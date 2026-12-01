# zneuro plan

Neural networks in Zig that scale from one CPU core to the whole GPU: one
spec, three backends (reference, CPU, Vulkan), the backend chosen by
measurement.

**State (2026-11-30): no open milestones.** The plan of 2026-11-24 to
2026-11-30 is archived, complete, in
[`docs/archive/PLAN-2026-11-30.md`](archive/PLAN-2026-11-30.md): every
measurement, table and finding is there. Code comments and the README that
cite "docs/PLAN.md" with a section or milestone name (N1, D3, H2, "What
fills the card", ...) mean that file. A new idea starts a new section
here: phases with a check that says each is done, then the build.

## Tables: a network on raw competition data (2026-11-30)

Owner: take a Kaggle competition that runs easily on boosted trees and
give the same data to a network; the encoding of text and empty fields
belongs in zneuro, saved with the model, not in a separate preparation
step. The competitions are kept outside every repository, as Kaggle gives
them (`~/workspace/kaggle/competitions/`, made by `zkaggle competitions
pull`).

| # | What | Done when | Status |
| --- | --- | --- | --- |
| E1 | `src/table.zig`: fit an encoding on a table's rows, apply it to any table (zarbor's reader as a dependency) | the same rows encoded twice are identical; an unseen value and an empty field each land on a defined input; tests | done |
| E2 | The encoding in the model file (version 8); `zneuro train --label`, `predict` on a raw table | train on Kaggle's `train.csv`, predict on its raw `test.csv` with no step between | done: Titanic, 418 lines for 418 passengers |
| E3 | `tablecv`: the network on the five parts zarbor's `cv` uses, both Titanics | a table of both, with the spread | done, below |

How a table becomes inputs is in the README ("A raw table"). Results of E3
(accuracy, the competitions' own measure; five parts, the encoding fitted
on the other four each time; network: the defaults, two walls of 64, three
starts; trees: zarbor's defaults, `--eval_metric=accuracy`; EPP
performance, nothing else running; `docs/history/tablecv.tsv`):

| Share of rows right | Titanic (891 rows) | spread between parts | Spaceship Titanic (8,693 rows) | spread between parts |
| --- | ---: | ---: | ---: | ---: |
| The same answer for every row | 61.62% | | 50.36% | |
| "Women survive, men do not" | 78.68% | | | |
| Trees, every column (`--max_cat_levels=65000`) | 78.56% | 2.77 | 78.55% | 0.37 |
| Trees, without text columns over 255 values | 79.12% | 3.42 | 78.43% | 0.25 |
| Network, every column | 81.22% (79.91 to 82.49) | 2.59 | 78.73% (78.59 to 78.83) | 0.87 |
| Network, every column, numbers also in 8 bins | 80.13% (79.01 to 81.03) | 2.76 | 79.10% (78.96 to 79.32) | 0.77 |
| Network, without text columns over 255 values | 81.67% (81.26 to 82.27) | 2.14 | 79.14% (79.02 to 79.29) | 0.72 |
| Network, without those, numbers also in 8 bins | 81.71% (81.14 to 82.15) | 2.78 | 79.02% (78.88 to 79.18) | 0.80 |

In brackets: the least and most of the three starts. Inputs: Titanic 1,420
with every column and 137 without Name and Ticket; Spaceship Titanic
12,243 and 27 (without Cabin and Name).

- Titanic: the network is 2.1 to 3.2 points ahead of the trees in every
  row, on 891 rows where one part differs from another by about 2.7
  points. Not compared part by part, and neither side was tuned: a lead
  to test, not a result.
- Spaceship Titanic: all within 0.7 points, the size of the spread
  between parts. Level.
- The columns with a different value in nearly every row (Name, Ticket,
  Cabin) cost the network nothing in score on either table and 4 to 50
  times the training time (Spaceship Titanic: 43 s against 0.9 s a start).
- Bins for the number columns: no clear gain on either table.

Not done: tuning either side, a submission to Kaggle, a page.

## Run records: what each training relied on (2026-12-01)

Owner: every training leaves its own record (SHAP, a summary of the
weights, out-of-sample scores) as CSV, so a hundred trainings of both
tools can be compared and the tools reverse engineered. The plan, the
file format and the shared modules (`record.zig`, `inspect.zig`) are in
zarbor's `docs/PLAN.md`, section 7; zneuro imports them, nothing copied.

| # | What | Done when | Status |
| --- | --- | --- | --- |
| R4 | `zneuro train` and `tablecv` write zarbor's run record, plus `weights.csv` (first layer, each input named by the encoding) | a Titanic record next to a zarbor one; Name and Ticket near zero out of sample | done 2026-12-01, one check not as expected (below) |

R4 as built (`src/runrec.zig`; zarbor's `record` and `inspect`, nothing
copied): every table `train` records its held-back rows (the ones early
stopping watched; `Trained.order` now says which file rows they were),
every `tablecv` setup and start records all rows out of fold
(`runs=DIR|off`). Per table column: sampling SHAP (32 orders each way, 100
training rows as background) on the log-odds as zarbor's trees, and
permutation importance on accuracy; the first layer in `weights.csv` and
`w1_abs`, `w1_abs_mean`. Checks on Titanic: the network's SHAP sums to its
log-odds within 4e-15 on all 891 out-of-fold rows; `train` with the same
flags gives the same fingerprint.

The done check, every column, five parts (`tablecv ... dry`, one start):

| Column | `perm_drop` (accuracy lost) | mean \|SHAP\| |
| --- | ---: | ---: |
| Sex | 0.173 ± 0.027 | 1.80 |
| Pclass | 0.043 ± 0.028 | 0.98 |
| Age | 0.034 ± 0.022 | 0.61 |
| Ticket | **0.028 ± 0.014** | 1.36 |
| Name | **0 exactly** | 0.72 |
| PassengerId | -0.008 ± 0.017 | 0.17 |

- Name: 0, as expected: out of fold every name is new, every row reads
  "Name other", so shuffling changes nothing. Its SHAP is the background's
  doing (training rows, whose names are known): "a known name or not".
- Ticket: not near zero. Passengers who travelled together share a ticket,
  so a held-out passenger's ticket can match a training one's and carry
  that group's fate. A signal the trees cannot use (zarbor refuses a text
  column that wide), not a memorised identifier.
- `w1_abs_mean` is 2.4 to 2.6 for every column after 300 steps: the first
  layer is still mostly its random start, so `in` weights say little here.

## Group hubs: a learned hub over a chosen group (2026-12-01)

Owner: "I would like to implement a learned hub over specified group. It
doesn't need to automatically attempt yet. First we test it and point at
different groupable hub items to see what it finds." The network learns
what to read from the group; which passengers form a group is chosen (a
key: ticket, surname, cabin). Not in scope: the network choosing its own
groups (attention); hubs over hidden layers (they need a masked average:
padding cells' hidden values are not zero).

Design: one board per passenger, a row of G cells (1 x G grid). Cell 0 is
the passenger; cells 1.. are the other members of their group (at most
G - 1), the rest padding (all zeros). Each cell: the passenger's table
encoding, a "present" input, and "survived" / "died" inputs filled only for
members in the training part, never for cell 0. Only cell 0 has a target
(a zero target gives a zero gradient, so other cells cost nothing). One
block of 1 x 1 cells with a hub over the inputs (an exact sum over the
members: padding is zero), then a 1 x 1 output per cell. Leakage: a
passenger's answer is never in its own board; a held-out passenger's answer
is in no board of its fold.

| # | What | Done when | Status |
| --- | --- | --- | --- |
| G1 | `Recipe.hub_blocks`: the hub on the first N blocks only (0: all, as before) | spec test: hub only where asked | done 2026-12-01 (test; an off-by-one mutation caught) |
| G2 | `experiments/hubgroups.zig`: boards per fold from a group key (ticket, surname, cabin; random groups of the same sizes as the control) | tests: own answer never in own board, held-out answers in no board of their fold, padding all zero | done 2026-12-01 (a board showing its own answer is caught) |
| G3 | Runs on Titanic, zarbor's five folds, 3 starts: keys none / ticket / surname / cabin / random, each with members' features only and with features and fates; a run record each; what it relies on (own columns shuffled; the group, the fates, each column of the members knocked out) | the table and the records; random groups gain nothing (else leakage) | done 2026-12-01, below |
| G4 | Page: what each key finds | owner reads it | |

G3, Titanic (Name and Ticket left out as inputs; one block of 32 with the
hub, boards of 8; 3 starts, records in `~/workspace/kaggle/work/titanic/runs-hub/`):

| Group | Members show | In a group | Right | Removing the group costs | Hiding fates costs |
| --- | --- | ---: | ---: | ---: | ---: |
| none | | 0 | 81.63% | | |
| ticket | features | 344 | 81.78% | 2.2 pts | |
| ticket | features and fates | 344 | 82.23% | 2.5 pts | 0.3 pts |
| surname | features | 357 | 81.71% | 2.1 pts | |
| surname | features and fates | 357 | 82.19% | 2.0 pts | 0.2 pts |
| cabin | either | 103 | 81.4-81.6% | ~0 | ~0 |
| random (control) | either | 344 | 81.3-81.4% | -0.3 to -0.6 (removing helps) | 0 |

- No leakage: random groups gain nothing and are better removed.
- Ticket and surname groups are leaned on (2-2.5 points) but add only
  about 0.6 over no group: the group mostly replaces what the own columns
  said. Single member columns each cost under 0.5 points (SibSp, Parch,
  Pclass first); the rest of the group's weight is presence, i.e. group
  size, which the hand-made TicketGroup column also gave (inferred from the
  gap, not measured apart).
- Fates are a small add-on: 0.2-0.3 points; on passengers in a ticket group
  81.5% to 82.4%. One hidden block over an average of 8 cells may read them
  weakly; a deeper read needs hubs over hidden layers (a masked average).

Hubs over a hidden layer with the plain average (padding cells enter it),
before building a masked one (`arch=`, records `runs-hub-deep_first`,
`runs-hub-deep_all`): two blocks of 32, the hub on the first only, or on
both. Ticket group, members' features and fates, 3 starts:

| Network | Right | Fates add (vs features only) | Hiding fates costs | Removing the group costs | Random groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| one block, hub on inputs | 82.23% | +0.45 | 0.3 pts | 2.5 pts | 81.44% |
| two blocks, hub on the first | 81.86% | -0.15 | 0.0 | 2.8 | 80.92% |
| two blocks, hub on both | **82.75%** | **+0.93** | **0.6** | 3.1 | 81.33% |

- The second hub, over a hidden layer, reads the fates twice as much and
  gives the best score of the day; depth alone (hub on the first block
  only) does not. The random control stays below no group.
- So the network copes with padding cells entering the average (it can
  learn biases that make an empty cell's output zero): the masked average
  is not needed for this. Not built; revisit if a table with bigger or
  more uneven groups shows the plain average failing.
- 82.75 against 82.23 is under the folds' spread (~2.5 points) on the same
  folds: a lead, not a result.

Kaggle (2026-12-01, owner: "put it into a submission and see what kaggle
says"): `hubgroups train.csv Survived submit=test.csv out=FILE
arch=deep_all`, trained on all 891 rows, ticket groups across both files
(152 of 418 test passengers share a ticket with a training passenger), three
starts averaged. Public score **0.79186** (submission 59213453), the
owner's best on Titanic (before: 0.78947, a random forest, 2025-09). As
expected from 82.7% cross-validated after choosing among many settings on
the same folds.

## Shapes on a table (2026-12-01)

Owner: "test all of the different shapes and 3d and all that stuff (if
possible). I'm curious how the shape of the NN changes how it thinks or if
it does." Run as one measurement, no milestones: `experiments/shapes.zig`
(17 shapes x 3 starts on zarbor's five folds, tablecv's `crossValidate`, a
run record per shape and start), `docs/history/shapes.tsv`. Records in
`~/workspace/kaggle/work/titanic/runs/` with the trees' (`zarbor cv`, same
folds). Page: https://claude.ai/artifact/7sqEAzskGUDf4CS8Fe31PN

Not tested: blocks over 2D or 3D grids. They read neighbouring cells, and a
table row has none (its inputs are in an arbitrary order; 137 is prime, so
no 2D or 3D grid). Control: blocks 8, 8 over the inputs laid out in a line
(`tablecv.crossValidate` now gives a table with blocks a 1 x inputs x 1 grid).

Titanic, Name and Ticket left out (137 inputs), default training (Adam
0.003, batch 32, up to 20,000 steps, early stopping), mean of three starts:

| Finding | Number |
| --- | --- |
| Best and worst shape | ensemble of 5 82.2%, 1 x 16 82.0% ... 2 x 256 80.6%, linear 80.2% |
| Spread of one shape's three starts | up to 1.7 points; folds differ by ~2.5 |
| Same answer: two different shapes (first starts) | 93.6% |
| Same answer: one shape, two starts | 93.5% |
| Same answer: a network and the trees | 88.0% (86.0 to 89.3) |
| Passengers right in all 51 networks / wrong in all 51 | 553 / 73; 265 ever change |
| Accuracy lost shuffling Sex | 16.4 (4 x 64) to 20.5 (linear) points; trees 15.9 |

- Shape changes the answers no more than a new random start does: between
  shapes 93.6% alike, within a shape 93.5%. The trees differ from every
  network more (88%) than the networks differ from each other.
- Every shape ranks the columns the same way (Sex far ahead, then Pclass,
  Age). The linear network leans hardest on Sex; hidden layers move a few
  points to Pclass and Age (class-and-sex combinations). Every shape beats
  the trees on these columns (79.1%); no shape clearly beats another.
- The blocks control scores like the dense shapes (81.7%) at 15 times the
  time: on a table, a block is a dense layer with fewer weights.

## What was built (all in the archive)

| Milestones | What | Result |
| --- | --- | --- |
| N0-N4 | Spec, reference, CPU and Vulkan backends, populations, placement by measurement | every backend matches the reference; the runner places many runs on every CPU thread and the card |
| N9, L4 and the experiments of 11-24 to 11-26 | Training methods (fit, early stopping, schedules, dropout), blocks (conv layers), patch shapes, checkable challenges, self-play | the README's guide "which settings for which data" |
| V1 | Patch page (`patchview`, docs/view/patches.html) | the read-off shape never missed a cell a rule needs |
| D1 | Volumes: grids with depth, 3D windows, 128-bit masks, named 3D shapes | depth costs nothing; a window costs its cell count |
| D2a-D2d | 3D rules; stack shapes; which window learns which rule; time as the third axis | all or nothing: a window learns a rule only if it holds the cells the rule reads; the stack's outer shape does not matter; time as channels equals time as depth and is cheaper |
| V2 | Volumes page (docs/view/volumes.html): rotatable 5x5x5, slices, results | |
| H1-H2 | Hubs: every cell also reads the average of the whole grid | about 5x fewer wrong cells on rules with a whole-grid term; nothing on local rules; an average cannot say odd or even |
| D3 | Volumes, solid windows and hubs on the card | the card 10-25x the whole CPU on volumes |

Added after the archive (2026-11-30, owner: "a walkthrough visual of how
the NN is thinking and playing your life game ... how is the NN learning
what to weigh or ignore"): `lifewalk` writes docs/view/lifewalk.json for
docs/view/lifewalk.html. A 58-number network (two detectors on a 5x5
window, 8x8 boards) learns Life exactly; its weights are saved at 37
moments and the page runs the network itself. Trained, it reads as the
rule: one detector fires when the 8 neighbours number more than 3 (each
weighted 1.61, the cell itself 0), the other when the cell and its
neighbours number fewer than 3 (all nine weighted -1.39); either one
votes dead; the outer ring's 16 weights end at 0.00 with no weight decay.
Not every start gets there: of eight starts with two to four detectors,
two stuck at 88% of cells right. Two lopsided rules (wind, a random one)
on the same page: each block's weight settles on the rule's own cells.

Parked by the owner: zweave as a user of zneuro; a goal in Life ("which
5x5 starting shape fills the most", 2026-11-30), kept on the local branch
`parked/life-goal`: the exact answer for all 2^25 shapes works, the
search does not compile. Closed, not done: N5-N8
(small networks in registers, matrix units, data past video memory, more
layer types); the archive lists them as ideas.

## Standing lessons

The short form; the archive has the measurements behind each.

- Small jobs stay on the CPU: every GPU dispatch costs about 0.07 ms
  before any work. The card needs one big step, not many small jobs.
- Large jobs win on the card only if the data lives there; many steps go
  into one submit, and a submit stays far below the driver's ~2 s reset.
- Zig leaves float loops scalar: explicit 16-wide code where it counts.
- The CPU's 16 threads are 8 cores: measure parallel throughput.
- Many runs: plan for the finish, measure progress, let the idle card
  race the slowest CPU runs (`zneuro.runner`).
- Options measured alone must be measured together before a guide
  combines them.
- Sharing weights across cells is the lever on grids; a shape is a prior
  that pays only while data is scarce.
- A check that two code paths agree tests consistency, not meaning: keep
  a test that knows the right answer (counting tests caught what the
  gradient checks could not).
- A speed claim needs the old build next to the new one, runs
  interleaved; `zig build test` printing "failed command" under "stderr"
  is not a failure (the exit code is).

## Open notes (not milestones)

- Flat boards on the card are 1-6% slower than before D3, deep 32,32,32
  stacks 8% (the delta kernel; archive, D3).
- The hub's two card kernels sum serially: a hub costs 35-40% on the card.
- The hub's remaining errors sit at the 20% / 30% thresholds; a hub that
  carries more than an average (a maximum, a few learned summaries) is
  untried.
- The reach-2 ball window was timed, never tested against a rule.
- 8x8 flat boards on one CPU thread are 4-6% slower than before D1 (the
  pool is at parity).
- Retrained on an exactly right flat shape, some random rules score
  below the 5x5 they were read from (V1; one seed).

## How results are kept

Every experiment appends to `docs/history/NAME.tsv` (date, commit, whether
the tree had changes). The pages under `docs/view` read json written by
the experiments (`patchview`, `volwindow`, `volhub`, `timestack`).
