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
| E1 | `src/table/table.zig`: fit an encoding on a table's rows, apply it to any table (zarbor's reader as a dependency) | the same rows encoded twice are identical; an unseen value and an empty field each land on a defined input; tests | done |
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

R4 as built (`src/table/runrec.zig`; zarbor's `record` and `inspect`, nothing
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

## Spaceship Titanic: does a group hub match a carefully worked forest? (2026-12-01)

On Titanic the hub network (0.79186 public) reached the level of an
extensively worked random forest (0.78947), but 891 rows cannot separate
differences of that size (folds' spread ~2.5 points). Spaceship Titanic
settles it: 8,693 training rows, 4,277 test, `Transported` balanced
(4,378 / 4,315), and groups built into `PassengerId` (`gggg_pp`): 3,888
passengers share a group, the largest has 8, so boards of 8 cells hold
every group whole.

Owner (2026-12-01): baselines for both first; then "careful person" tuning
of zarbor's gbdt or random forest, whichever scores better; do not chase a
top score, the goal is not spending hours on it. Then build and explore the
hubs: we choose a few groups, the network chooses what to include and how
much to weigh it.

Data: `~/workspace/kaggle/competitions/spaceship-titanic/` (pure copy);
ours in `~/workspace/kaggle/work/spaceship-titanic/` (prepared/, runs-*/,
submissions/). Same five folds and seeds for every model, 3 repeats.

| # | What | Done when | Status |
| --- | --- | --- | --- |
| S1 | Baselines, raw columns (Cabin split into deck / number / side, nothing else): zarbor gbdt, zarbor random forest, zneuro default network; 5 folds x 3 repeats, a run record each | the three scores and the spread between repeats (the noise floor: a smaller difference does not count) | done 2026-12-01, below |
| S2 | Careful-person work on the better of gbdt / forest only: the usual hand features (group size, total spend, cryosleep means zero spend, surname group size, group-mates' answers from outside the scored fold only) and a short tune. Time-boxed: one pass of features, one tune, stop | the forest score the network must match; prepared files and records kept | done 2026-12-01: **80.90%**, below |
| S3 | `hubgroups` beyond Titanic: answer and key columns as arguments, a `group` key (PassengerId before `_`) beside surname, cabin, random | leakage tests pass on the new keys (a board shown its own answer is caught) | done 2026-12-01: `key=COLUMN[/STOP]`, `only=`, `fold_seed=`, `drop=`; Titanic's keys the default; a cut on a number column refused; test added |
| S4 | Hub runs on a few chosen groups (group, surname, cabin; random as the control), members' features with and without their answers, `one` and `deep_all`; same folds and repeats as S1; knock-outs show what the network chose to read | the table; random groups gain nothing (else leakage) | done 2026-12-01: no key gains, below |
| S5 | Verdict: plain network, hub network, plain trees, worked trees; a gap counts only above the S1 noise and if it recurs across repeats. Optionally one Kaggle submission each for the best network and the best trees (the public board scores about half the test rows, ~1 point of noise) | the table and a written conclusion here; then stop | done 2026-12-01 (no submissions), below |

Not in scope: the network choosing its own groups (attention), a masked
average, tuning past S2's time box.

S1, accuracy out of fold, 5 folds stratified, fold seeds 1-3
(`prepared/v0-raw`: PassengerId and Name dropped; records `runs-s1/`,
`runs-s1-net/`, logs `s1-trees.log`, `s1-net.log`):

| Model | seed 1 | seed 2 | seed 3 | mean | range |
| --- | ---: | ---: | ---: | ---: | ---: |
| zarbor gbdt (defaults) | 80.35 | 80.42 | 80.50 | **80.42** | 0.15 |
| zarbor random forest (defaults) | 80.57 | 80.13 | 80.20 | 80.30 | 0.44 |
| zneuro default net (2 x 64), 3 starts | 80.30 | 79.87 | 80.10 | 80.09 | 0.43 |
| same, numbers also in 8 bins | 80.11 | 79.58 | 80.08 | 79.92 | 0.53 |

- Noise floor: **0.45 points** (the widest range of one model over the
  three fold seeds). All three baselines sit inside it: on raw columns
  the network is level with the trees.
- gbdt is the better tree model (and 6x faster): S2 works on gbdt.
- Found on the way: groups and cabins never cross files (0 of 3,063 test
  groups and 0 cabins appear in train); surnames do (1,536 shared). So on
  Kaggle's test no passenger has a group-mate with a known answer. Answers
  of group-mates can only come through surnames; group and cabin hubs can
  read members' features only. Cross-validation that shows group-mates'
  answers must keep groups whole in a fold (as the test does) or it
  measures something the test never offers.
- `tablecv` gained `fold_seed=N` and `drop=COLUMN` for this.

S2, gbdt only (`prepared/make_v1.py` -> `v1-worked`: GroupSize, Solo,
SurnameSize, TotalSpend, NoSpend; HomePlanet / Deck / Side filled from
group-mates; CryoSleep filled False when there is spending, missing
spending 0 when asleep; no answers used. Group-mates' answers left out:
the test never has them, see above). Records `runs-s2/`, logs `s2-*.log`,
every trial `s2-tune.csv`.

| gbdt | seed 1 | seed 2 | seed 3 | mean |
| --- | ---: | ---: | ---: | ---: |
| raw columns, defaults (S1) | 80.35 | 80.42 | 80.50 | 80.42 |
| hand features, defaults | 80.35 | 80.73 | 80.50 | 80.53 |
| hand features, tuned | 80.88 | 81.19 | 80.64 | **80.90** |
| raw columns, same tuned settings | | | | 80.87 |

- One random search, 40 trials on fold seed 1, 33 s; the top three
  re-scored on unseen seeds 2-3 (winner 80.59 there with nested early
  stopping; 80.92 with its 107 rounds fixed). Seed 1 was the search's
  own, so 80.90 leans slightly optimistic.
- The hand features add ~0.1 (inside the noise); the tune adds ~0.4-0.5,
  at the noise floor. A careful person gets ~81% here and stops.
- What the trees use (perm_drop, out of fold): CryoSleep 4.2 pts, the
  spending columns 1-3 each, CabinNum 1.8, Deck / Side 1.3. Group size,
  Solo and SurnameSize ~0: knowing how big the group is says nothing.
  A hub must find something else in the group (its members' features)
  to gain.

Target for S4: the network has to reach 80.90% (worked gbdt) on the same
fold seeds; a gap under 0.45 points is a tie.

S4 (`prepared/make_hub.py` -> `v0-hub`: v0-raw plus key columns Group =
PassengerId before `_`, Surname = last word of Name, Cabin = the whole
field; none are inputs, each has thousands of values). Boards of 8: groups
and cabins fit whole; 1,172 passengers have surnames shared by more than 8
(capped at 7 others). Records `runs-hub-one/`, `runs-hub-deep_all/`, logs
`s4-features.log`, `s4-fates.log`. Mean of fold seeds 1-3, 3 starts each:

| Group key | Members show | `one` | `deep_all` | Removing the group costs | Hiding answers costs |
| --- | --- | ---: | ---: | ---: | ---: |
| none | | 80.34 | 80.25 | | |
| Group | features | 80.23 | 80.18 | 0.0 to -0.1 | |
| Cabin | features | 80.25 | 80.25 | 0.0 to -0.1 | |
| Surname | features | 79.94 | 79.89 | -0.1 to -0.2 | |
| Surname | features and answers | 79.80 | 79.81 | -0.1 to -0.3 | 0.0 |
| random (Group sizes) | features | 80.09 | 79.84 | -0.1 | |
| random (Surname sizes) | features and answers | 79.79 | 79.75 | -0.1 to -0.3 | 0.0 |

- No key helps, with either network. The trained networks ignore the
  group: removing it changes the score by 0.0 to 0.3 points (it slightly
  *helps*), no single member column is worth more than 0.5. On Titanic
  the same knock-out cost 2-3 points.
- Why: group-mates here barely share an outcome. Pairs within a group
  agree 55.5% of the time, within a cabin 57.4%, within a surname 52.3%
  (chance 50%). Titanic's tickets were families that lived or died
  together; Spaceship's groups are not. The hub has nothing to find, and
  it correctly learns to read nothing (the random control behaves the
  same, so no leakage).
- Surname is a little worse than none (-0.4): a board of 7 loosely
  related strangers is noise the network must learn to ignore.

## S5 verdict (2026-12-01)

| Model (5 folds x fold seeds 1-3) | Right |
| --- | ---: |
| zarbor gbdt, hand features + one tune (S2) | **80.90** |
| zarbor gbdt, defaults, raw | 80.42 |
| zneuro net, no group (hubgroups `one`) | 80.34 |
| zarbor random forest, defaults, raw | 80.30 |
| zneuro net + best group hub (Cabin) | 80.25 |
| zneuro default net (tablecv) | 80.09 |

- Settled: the hub is not a general win. It found real structure on
  Titanic because Titanic's groups share fates; on Spaceship Titanic, where
  they barely do, it adds nothing and the network learns to switch it off.
  The Titanic result says more about Titanic's tickets than about hubs.
- On raw columns the network is level with both tree models (within the
  0.45 noise floor). The worked gbdt leads the best network by 0.56 to
  0.81 points: just above the floor, and nearly all from the tune, not
  from the hand features (the same tune on raw columns: 80.87).
- What the hub is good for: telling whether a chosen group matters. A
  knock-out near zero, or a random control level with the real key, says
  the grouping carries no signal; that is a finding in itself.
- Kaggle (2026-12-01, owner: "Send a NN submission and compare"): models
  trained on every training row, files in
  `kaggle/work/spaceship-titanic/submissions/`:

  | Submission | Cross-validated | Public score |
  | --- | ---: | ---: |
  | zneuro 2 x 64, raw columns, 3 starts averaged (`zneuro train --seed 1/2/3`, ref 59219285) | 80.64 | **0.80313** |
  | zarbor gbdt, hand features + tune (ref 59219295) | 80.90 | 0.79892 |
  | owner's best before (2025-12-22, ref 49266375) | | 0.80453 |

  The public board scores about half the 4,277 test rows (~1 point of
  noise): the network's 0.42 lead over gbdt is a tie, as in cross-
  validation. Both sit with the owner's earlier eight submissions
  (0.799-0.805). One net trained with `--ensemble 3` leaned to False
  (44.9% True on its own training rows; all three nets share one
  held-back tenth and stopped at step 600), so three separate trains
  were averaged instead, as cross-validation did. zarbor writes text ids
  such as `0013_01` as numbers (1301): the files were joined to the real
  ids by row order.

## Boosted networks: is there a pattern in what the network gets wrong? (2026-12-01)

Owner: "a boosted NN? like take away all the things the first NN does wrong
and let it see if there are any connections of what's left over?" As gbdt
does with trees: a later stage sees every row, its target is what the
stages before it left over (the first network's answer is its starting
point), earlier stages stay fixed. Not a network trained on the wrong rows
only: on a new passenger nobody knows whether the first network is wrong.

Two cautions known before starting (Spaceship Titanic, S1-S5 above):
leftovers must be measured on rows a network did not train on (on its own
training rows it has memorised the answers), and ~1,260 of gbdt's ~1,660
wrong rows are also wrong for the network (different models, same 14% of
passengers: probably not learnable from these columns).

| # | What | Done when | Status |
| --- | --- | --- | --- |
| B0 | Quick look, no new code: zarbor gbdt starting from the network's out-of-fold answer (`--init-col`), same fold seeds; trees search the leftovers. Caveat: the starting scores of a fold's training rows came from networks that saw that fold (mild stacking leakage), so a gain here is an upper bound | score vs the network alone (80.34) and gbdt alone (80.90) | done 2026-12-01: nothing left over, below |
| B1 | zneuro: a starting score per row (as zarbor's `--init-col`): the network's output is added to it | test: a starting score that is already right leaves nothing to learn | |
| B2 | Boosted networks: stage 1 a normal network; each later stage a small network from the stages before, with shrinkage; training rows' starting scores out of fold inside each fold (no leakage); a few stages | scores on fold seeds 1-3 | |
| B3 | Against an equal-compute control: an ensemble of as many networks (`Recipe.ensemble`); boosting often wins only by averaging several models | kept only if it beats the single network and that ensemble by more than 0.45 points; else marked tried; stop | |

Not in scope: weighting hard rows up (AdaBoost style): with this many
unlearnable rows it would mostly amplify noise.

B0 (Spaceship Titanic; starting score = the out-of-fold log-odds of the
three no-group networks of `runs-hub-one`, averaged; zarbor gbdt on the
raw columns, early stopping on a nested tenth; records
`kaggle/work/spaceship-titanic/runs-b0/`, log `b0.log`):

| Fold seed | 3 networks averaged | + trees on the leftovers |
| --- | ---: | ---: |
| 1 | 80.78 | 80.74 |
| 2 | 80.70 | 80.54 |
| 3 | 80.43 | 80.75 |
| mean | **80.64** | **80.68** |

- The trees find nothing in what the networks leave over (+0.04, with the
  leakage in their favour). Early stopping often kept 1-12 rounds: the
  first few trees already made it worse on rows they had not seen.
- Side finding: the three starts averaged score 80.64, against 80.34 for
  one network: averaging adds 0.3. That is 0.26 below the worked gbdt
  (80.90), inside the noise floor: an average of three plain networks
  ties the careful-person trees. (Training is deterministic: the
  no-group runs repeated in the fates pass match to the last digit.)
- B1-B3 not started: a second network would search the same leftovers
  the trees just searched. Built only if the owner wants the tool for
  another table.

## Numbers without smoothness: can the network see local stretches? (2026-12-01)

A leftover screen (notes 2026-12-01; scratch Python) found the network's
out-of-fold errors move together among cabin neighbours (same deck and
side, nearby numbers): 0.03-0.044 against 0.00 for shuffled numbers, all
three fold seeds. The network reads a number as one smooth scale and
misses local stretches; trees cut it. Owner: "smooth scales vs levels is
always the NN weakness ... can we not tell the NN how to not use
smoothness?" and "be careful so it doesn't memorize or overfit".

Ways in zneuro already: bins (`table` one-hot of equal-count stretches;
8 bins were too coarse, S1) and Fourier bands (`Recipe.fourier`, sine and
cosine of each input, up to 16). Not built: piecewise-linear encoding
(Gorishniy et al. 2022).

Guards against memorising: every score out of fold; early stopping on a
held-back tenth (the default); each setting also reports accuracy on its
own training rows, and the gap; the winner chosen on fold seeds 1-3 is
re-scored on unseen seeds 4-5; a gain counts above 0.45 points only.

| # | What | Done when | Status |
| --- | --- | --- | --- |
| E1 | `tablecv`: `bins=N`, `fourier=N` (one setting instead of the four setups) and accuracy on its own training rows; sweep bins 32 / 128 / 512 and Fourier 4 / 8 / 16 on `v0-raw`, fold seeds 1-3 | the table with the train / held-out gap per setting | done 2026-12-01, below |
| E2 | Best setting: re-scored on fold seeds 4-5; leftover screen again (cabin neighbours): has the signal dropped to the control's level? | screen before vs after; seeds 4-5 confirm or not | done 2026-12-01: pattern gone, no gain |
| E3 | Only if E1-E2 fall short: piecewise-linear encoding in `zneuro.table` | same checks; else marked tried; stop | not needed: Fourier 4 already sees the stretches; they are worth ~0.2 |

E1 (Spaceship Titanic `v0-raw`, 3 starts each; records
`kaggle/work/spaceship-titanic/runs-e1/`, log `e1.log`). Held out = out
of fold; own training rows = each part's network on the rows it trained
on:

| Numbers given as | Held out, seeds 1-3 | Own training rows | Gap |
| --- | ---: | ---: | ---: |
| plain | 80.09 | 82.41 | 2.3 |
| **Fourier 4** | **80.28** | 81.81 | 1.5 |
| Fourier 8 | 79.51 | 81.29 | 1.8 |
| Fourier 16 | 79.02 | 80.91 | 1.9 |
| 32 bins | 79.87 | 83.19 | 3.3 |
| 128 bins | 79.59 | 83.06 | 3.5 |
| 512 bins | 79.28 | 83.89 | 4.6 |

- Bins memorise: the finer, the higher on its own rows and the lower held
  out. More Fourier bands are harder to train from (lower on both).
- E2: cabin-neighbour leftovers (blocks of 5 / 20 / 100 numbers): plain
  0.041 / 0.034 / 0.033, Fourier 4 0.013 / 0.001 / 0.002 (control 0.00):
  with four bands the network learns the local cabin stretches itself.
- Unseen fold seeds 4-5: plain 80.42, 80.25; Fourier 4 80.28, 80.00. Over
  five seeds a tie (80.17 vs 80.22). The stretches are real and now seen,
  and worth about 0.2 points: as the screen's size said (3-4% of what the
  network gets wrong). Nothing kept; Fourier 4 is a fair setting for this
  table (smaller gap), not a win.
- `tablecv` gained `bins=`, `fourier=` and the own-training-rows score
  (`score.train` in the record).

Leftover screen after E2 (owner: "So hubs won't increase this anymore?
... Run that check"). Scratch Python, not in the repository (a Zig tool if
the method is kept): the correlation of out-of-fold errors (answer minus
chance) between pairs in one group, against 20 random groupings of the
same sizes; z = how many control spreads above.

| Table, network | Grouping | Errors move together | z |
| --- | --- | ---: | ---: |
| Titanic, no group (counter-test) | Ticket | **0.392** | **7.3** |
| | Surname | 0.171 | 3.1 |
| | Cabin (71 pairs) | -0.171 | -1.5 |
| | Pclass + Sex + Embarked | -0.002 | -0.5 |
| Spaceship, Fourier 4 (seeds 1-3) | Cabin (same cabin) | 0.032-0.033 | 1.7-1.8 |
| | Group (PassengerId) | 0.023-0.027 | 1.3-1.7 |
| | Cabin block of 5 | 0.013 | 1.4-1.5 |
| | Cabin block of 20 | 0.000-0.002 | -0.2-0.3 |
| | Surname, booking order, planet + destination + sleep | ~0 | < 1 |

- The check agrees with the hub runs where hubs were tried: on Titanic it
  ranks ticket, then surname, with cabin and plain column groupings at
  nothing, as the hubs found (G3).
- On Spaceship nothing is left: every grouping is under 2 control
  spreads, and the largest is a tenth of Titanic's ticket. No hub on
  these groupings can add more than noise here.
- Use: run the screen before building a hub on a new table; a hub is
  worth trying only for a grouping well above its random control.

## Where it is wrong: grouping a model's mistakes (2026-12-01)

Owner: "We need the model to output both its measurements (weights) and
where it's wrong vs right as data that can be grouped and understood."
Run records already hold the weights, SHAP and every row's out-of-fold
prediction; missing is the grouping of the mistakes. The standard name is
error analysis (an error heatmap: error rate in each cell of two columns;
SliceFinder / SliceLine search slices); ours adds whether mistakes move
together inside named groups (tickets), which no slice tool looks at.
Prototypes: `kaggle/work/tools/leftover_screen.py`, scratch
`pair_matrix.py` (Titanic tickets z 7.3, Spaceship cabin number x side
z 25, nothing after Fourier 4).

Owner: built in zneuro, as a module zarbor can take later: `src/errors.zig`
imports only `std`, so zarbor can import the file by path (as
`gpu.zig` / `pool.zig` are shared), not copy it.

Two measures per grouping (a column, a pair of columns with numbers in
equal-count bins, or a named key such as `Ticket`, `Name/,`), each against
random groupings of the same sizes (z = how many control spreads above):
- **bunching**: do the wrong answers gather in some cells (error rate
  varies by cell)? The heatmap's measure.
- **moving together**: inside a group, are the leftovers (answer minus
  chance) on the same side? The hub's measure.
Only out-of-fold rows: on training rows the mistakes are memorised away.

| # | What | Done when | Status |
| --- | --- | --- | --- |
| X1 | `src/errors.zig` (std only): keys per row from columns, pairs, named keys; both measures with random controls; cells of a pair for a heatmap | tests: a weak spot planted in noise is found; pure noise gives no z above 4 over many groupings; exact sums on a small hand example | done 2026-12-01: 5 tests (planted groups of 4, correlation ~0.2: z > 6; 50 unrelated groupings: all |z| < 4.5); the bin test caught an empty first cell when most values tie at the minimum (spending columns), fixed |
| X2 | `zneuro errors RECORD...`: reads run records (their predictions and the data file they name), merges fold seeds, ranks groupings by the lowest z over the records with the size beside it, writes `errors.csv` | reproduces the prototypes: Titanic Ticket on top; Spaceship CabinNum x Side on top for the plain net, nothing solid for Fourier 4 | done 2026-12-01, below |
| X3 | Always on: `tablecv` and `hubgroups` write `errors.csv` into each record and print the top 5; `--no-errors` off | a normal run shows its weak spots with no extra command | done 2026-12-01, below |
| X4 | Heatmap page from `errors.csv` (column x column, how much worse than average) | owner reads it | built 2026-12-01 (`page=FILE.html`, template `src/errors_page.html`): Titanic https://claude.ai/artifact/Sj2aZxQZP7jd2E1nh7MRZ5, Spaceship https://claude.ai/artifact/9oVybwKWM4mmAFUNhApX27; fixed colour scale 0-10% so pages compare; owner's read pending |

Not in scope: mixings beyond pairs; acting on the findings (the owner
chooses a hub or an encoding); zarbor's copy (later, by import).

X2 (`src/cli/cli_errors.zig`; `zneuro errors RECORD... [table=] [key=] [skip=]`;
0.4 s for 153 groupings x 3 fold seeds x 2 measures x 20 controls on
8,693 rows, the Python prototype took 13 s for less). Records with the
same fold seed are averaged; a zarbor `--repeats` record splits by fold.

- Design fix found on the first run: raw wrongness bunches wherever the
  answer is hard (HomePlanet x Spa z 300+: coin-flip passengers), which
  every model shows. Bunching now counts the wrong answers beyond the
  model's own doubt (`wrong - min(chance, 1 - chance)`): cells where it
  is confident and wrong. After the fix nothing on Spaceship bunches.
- Spaceship plain net (records `runs-e1`, fold seeds 1-3, `table=`
  v0-hub): CabinNum x Side on top of "wrong the same way", lowest z 19.8
  (44.3, 25.0, 19.8); PassengerId (booking order) ranks with it, as group
  numbers follow cabins.
- Spaceship Fourier 4 net: top lowest z 2.7 (Surname x Cabin) among 153
  groupings: nothing solid. The false-alarm bar for X3 lies between
  (to be set from runs on shuffled answers).
- Titanic no-group net (`runs-hub`, fold seed 1, `key=Name/,`): Sex x
  Ticket 0.639 (z 11.3), Ticket 0.391 (z 8.2), surname pairs 0.29-0.31
  (z 5.4-5.5): the prototype's sizes (0.642, 0.392). Confident-and-wrong
  also by Ticket and by Cabin.
- Size is a ratio to the variance over all rows, not a bounded
  correlation: small cells can exceed 1 (Titanic Sex x Cabin, 39 pairs).

X3 (`src/errors_records.zig`: the report as a library; `afterRecord`
called by `tablecv` and `hubgroups` after each record, `errors=off` to
skip; one line per record, `errors.csv` in the record). Three changes
found on the way:
- **Chance bar**: the same groupings on leftovers shuffled across rows
  (5 times); the best z any grouping reaches there. 1.3 with three fold
  seeds (lowest over seeds), 3.4-4.1 with one.
- **z from the F test**: with one fold seed the bar first came out at
  12.7. The random-grouping control (20 draws) gave inflated z for
  groupings of few, very uneven cells (VIP: 97% in one): the statistic
  is skewed there and 20 draws misjudge its spread; the minimum over
  three seeds had hidden it. Replaced by the one-way analysis of
  variance over the cells (rows in no cell one more cell), F as a normal
  score (Paulson). Steadier (CabinNum x Side 9.5, 9.5, 9.2 where the
  draws gave 44, 25, 20), no random draws, 17x faster (0.14 s). Test:
  two cells 97/3 under skewed noise, 200 tries, all |z| < 4.
- **Explains** (how useful, beside z for how sure): the share of the
  error a row's cell-mates could account for, (m - 1) r^2 / (1 + (m - 2) r)
  per row. Above the bar, groupings rank by it. Titanic Sex x Ticket
  10.8%, Ticket 7.7%; Spaceship plain net cabin / booking order 1.1-1.4%;
  after Fourier 4 the groupings above chance explain 0.1%: real, useless.
- The hub check in numbers (Titanic, `hubgroups` 300-step trial): Sex x
  Ticket explains 10.7% with no hub, **3.0%** with the ticket hub, 10.9%
  with the random-groups hub. The tool sees the hub absorb the blind
  spot it pointed at.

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

## Shared base, networks as one engine (2026-12-01)

The owner chose, after an audit: everything model-agnostic (table
reading, folds, run records, SHAP and permutation, the error map, a
thread pool) becomes named base modules in zarbor's repository; trees and
networks are engines that import them. The plan and its phases are in
zarbor's docs/PLAN.md section 8 (B1-B4); B3 and B4 change this
repository: `src/errors.zig` and `src/errors_records.zig` move to the
base, and the table harness, keys, folders, import cycles and
`cli_train` are reorganised here.

## How results are kept

Every experiment appends to `docs/history/NAME.tsv` (date, commit, whether
the tree had changes). The pages under `docs/view` read json written by
the experiments (`patchview`, `volwindow`, `volhub`, `timestack`).

Titanic and Spaceship Titanic are closed (owner, 2026-12-01: "bin the
titanic data sets and submissions"). Every `kaggle/work/titanic/...` and
`kaggle/work/spaceship-titanic/...` path above (records, prepared tables,
models, submission files, error pages) is now inside
`~/workspace/archive/kaggle-titanic-work-2026-12-01.tar.zst`; the
competition copies were deleted (`zkaggle competitions pull` brings them
back). The results stay in this file. Declined the same day: a generator
of planted answers for testing the error map ("pitting a NN vs a
generator"); the knock-out calibration (hide a real column, see whether
the map finds it) was proposed instead and not taken up.
