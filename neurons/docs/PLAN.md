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

## Open: a network with a goal in Life (2026-11-30)

Owner: "Give it a goal of finding which cell shape fills the most"; a
shape is a starting pattern in a 5x5 box on an empty board, "fills" is the
live cells at the end of a fixed run (both chosen by the owner).

| # | What | Done when | Status |
| --- | --- | --- | --- |
| G1 | The exact truth: every one of the 2^25 starting shapes run forward (bit-parallel Life, 64x64 board, dead past the edge), its live cells at the end | the fast step equals `challenges.lifeStep` cell for cell; block 4, blinker 3, glider 5; the best shapes listed | |
| G2 | The goal under a budget: the network learns to predict a shape's fill from the shapes simulated so far, picks which to simulate next, repeats; against random picking with the same budget | best shape found and how many of the true top 100, both ways, several runs | |
| G3 | A page: the winners growing, what guided the network | published | |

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

Parked by the owner: zweave as a user of zneuro. Closed, not done: N5-N8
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
