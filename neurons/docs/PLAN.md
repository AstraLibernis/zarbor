# zneuro plan

Neural networks in Zig that scale from one CPU core to the whole GPU. One API,
two backends (CPU and Vulkan compute), and the backend chosen by measurement,
not by habit. Rebooted on 2026-11-24 after the first zneuro was deleted; the
measured lessons it left behind are the starting point (below).

The first intended user was zweave M3 (a small network that turns a task's
examples into search weights); parked by the owner on 2026-11-30 ("Remove
zweave as an item for now"), so it is not a milestone below. The lessons
zweave's experiments left in the library stay.

## What the measurements already say

From zstrata-bench (dense layer M4, weight update M5, Adam M6, GPU vs CPU) and
zstrata's speed playbook:

- **Small jobs stay on the CPU.** Every GPU dispatch costs about 0.07 ms before
  any work. At small sizes the CPU won every job, by up to 35x.
- **Large jobs win on the card only if the data lives there.** Dense layer 4x,
  Adam 12x over 16 threads with data resident; with a round trip each step the
  card loses to the CPU.
- **Batch GPU work into one submit.** Per-submit cost is ~45 us on Windows;
  256 dependent dispatches in one submit cost 0.85 us each.
- **Zig leaves float loops scalar.** Explicit 16-wide code was 6-12x faster in
  every model job.
- **Small networks: weights in registers** up to width 192; pack several small
  networks per subgroup below width 64 (zvklab M10, 2-7x).
- **One submit must stay well under ~2 s** or the driver resets the device
  (zvklab trap): size submits by measured time.

Measured in zneuro itself (2026-11-25, "What fills the card" below):

- **The card needs one big step, not many small jobs.** Work per step =
  networks x batch x (cells, for blocks). Below ~100k cell-rows a step the
  card idles; past it, blocks run a flat ~5.3x the whole CPU. Populations
  fill it as well as batch does.
- **The CPU's 16 threads are 8 cores.** 15 jobs at once give ~0.57 of
  15x one thread. Measure parallel throughput; never divide by threads.
- **Small walls belong on the CPU**; big walls gain at most ~1.5x on the
  card with today's untiled dense kernels.
- **Keep the card's host side off one CPU thread.** Scoring held-back
  rows on the CPU was most of a card run (2.64 s → 0.57 s once the card
  scored them itself, in its own big batch).
- **Many runs: plan for the finish, not throughput.** Longest run first,
  each to the side that finishes it sooner, then steal from the far end
  of the other side's list (`zneuro.runner`): block sweeps 1.6-1.7x faster.
- **Estimates are wrong; measure progress.** The idle card races the CPU
  runs with the most time left, a task's seeds as one population, and the
  first copy wins; time left comes from steps done, not from a trial
  (wide nets were estimated 2.7x short). Size sweep 216-236 s, every
  challenge ~25 s.
- **Options measured alone must be measured together** before a guide
  combines them: sigmoid and weight decay each help few noisy rows; together
  they collapse (0.65 of the variance against 0.06).

## Design

- **Spec**: a stack of layers, dense ("walls") and conv ("blocks", on a grid,
  since 2026-11-24), each with an activation, and a loss (mean squared
  error, or softmax over groups of outputs with soft targets).
- **Population**: P networks of the same spec trained side by side on the same
  data, each with its own seed and learning rate. P = 1 is an ordinary network.
- **Trainer**: upload data once; `train(steps)` runs that many Adam steps
  without returning to the host; read parameters or predictions back on demand.
- **Backends**: `reference` (plain scalar loops: the oracle), `cpu` (16-wide,
  zstrata pool), `vulkan` (compute shaders, whole training runs in one submit).
- **Placement**: by measurement of the real job: `placement.trial` (one
  job, `zneuro place`) and `zneuro.runner` (many runs on every CPU thread
  and the card). There is no `Backend.auto`; the planned one became these.
- **Correctness**: every backend matches the reference within tolerance after
  a few steps; the reference's gradients match finite differences. Reductions
  run in a fixed order, so a backend is deterministic run to run.

## Milestones

| # | What | Gate | Status |
| --- | --- | --- | --- |
| N0 | Repo, spec, reference backend, gradient check, Vulkan smoke test | finite-difference check passes; the card answers | done 2026-11-24 |
| N1 | Fast CPU backend (16-wide, pool) | matches reference; speed measured vs reference | done 2026-11-24: 13x / 78x |
| N2 | Vulkan backend, one-submit training | matches reference; speed measured | done 2026-11-24: card 1.9x CPU at 1 M params, CPU 2x at zweave size |
| N3 | Populations of P networks | P nets agree with P separate runs | done 2026-11-24: bit-identical; card wins from ~256 small nets |
| N4 | Placement by measurement | the measured winner is picked on the grid | done 2026-11-24: trials of the real job, cached (`placement.trial`); right on every clear case. Many runs: `zneuro.runner` (2026-11-25) |

Marked off by the owner on 2026-11-30 ("mark all of them off"): N5 to N8,
the "toward the whole GPU" steps. None was started; they are not
milestones any more. Kept here as ideas, each with what was measured
elsewhere, should a project ever need one:

| # (closed, not done) | What | Why it was listed |
| --- | --- | --- |
| N5 | Small networks fast on the card: weights in registers, several small nets per subgroup, wave64 | zvklab M10 measured 2-7x from packing nets below width 64; wave64 doubles fp32 |
| N6 | Matrix units (cooperative matrix, fp16/bf16 with fp32 sums) for big layers | zvklab measured 210 TFLOP/s fp16 against 49.8 fp32 |
| N7 | Data bigger than video memory: streaming, and buffers past 4 GiB | the 16 GB card and the 4 GiB per-buffer wall (zvklab open item) |
| N8 | More layer types (embeddings first; zvklab had per-network tables) | only when a project asks |

### N9: the training methods zweave measured (2026-11-24, owner: "Apply all we've learned to zneuro ... The methods are always the same. The data and target are what change.")

Done: `fit` (shuffle, held-back part, early stopping, best point kept),
`data` (shuffle, split, augment by index maps, replay window),
`Trainer.snapshot/save/restore` on both backends, `targets.lambdaReturn`,
`eval.predictMean`, `model` files, and the `zneuro train` / `predict`
commands. zweave now uses these instead of its own copies, and reproduces
its recorded results exactly.

Checked with the command alone, only data and targets changing: tight
spirals (2 inputs, 2 classes) 100% held back with ReLU in 0.13 s (tanh
stopped at 63%); 40,000 positions of 4×4 three-in-a-row with the solver's
exact win/draw/loss 92.4% held back (always "win" scores 83%), 94.7% with an
ensemble of 4.

Measured but left in zweave (specific to games): look-ahead search,
league of past champions, curriculum of start positions.

### L4: new training abilities (2026-11-24, owner chose "L4 New abilities first")

Done on the reference, CPU and card, each matching the reference:
activations leaky ReLU, sigmoid, softplus, ELU (bends whose slope follows
from the output; GELU/SiLU would need the pre-activations kept); decoupled
weight decay; SGD with momentum; learning-rate schedules (step, cosine) in
`fit`; inverted dropout with one mask hash shared by every backend. All on
`zneuro train`. Whether each one helps is measured below, per task.

Measured with `zig build l4 -Doptimize=ReleaseFast -- PATIENCE`
(experiments/l4.zig) (retired 2026-11-29; the source is at commit 2c44a36: `git show 2c44a36:experiments/l4.zig`): three problems with known answers, each scored on
5,000 clean test rows never trained on; the `zneuro train` method (shuffle,
10% held back, best point kept); one change from the baseline (ReLU 64,64,
Adam, lr 0.003, batch 32, at most 20,000 steps); mean of 5 seeds.

- **spirals**: two arms, three turns, 2,000 points; share of test points right.
- **noisy**: y = sin(2·x0)·x1 + x2² over 5 inputs (2 unused), only 300
  rows with noise sd 0.3, 128,128 network; mean squared error against the
  true function.
- **smooth**: y = x0·x1 + sin(π·x2)·x3, 20,000 clean rows; mean squared error.

**Early-stopping patience was the biggest effect.** At the old default (3
checks of 100 steps) clean problems stopped on plateaus:

| patience | spirals right | noisy error | smooth error |
| ---: | ---: | ---: | ---: |
| 3 | 0.912 ± 0.192 | 0.0355 | 0.00529 |
| 10 | 0.998 | 0.0355 | 0.00093 |
| 20 | 0.998 | 0.0355 | 0.00048 |
| 50 | 0.999 | 0.0355 | 0.00032 |
| off (all 20,000 steps) | 0.999 | 0.0709 | 0.00097 |

Because the best point is kept, more patience never lost (noisy is the same
number at every patience) and costs only time (noisy 0.06 → 0.31 s per run
at 3 → 20). Training to the end without watching doubled the noisy error.
Default patience is now 20 in `fit` and `zneuro train` (later 50: see
"Gradients").

Each ability at patience 20 (± is the sd over seeds; bold beats the
baseline by more than its spread):

| setting | spirals right | noisy error | smooth error |
| --- | ---: | ---: | ---: |
| baseline | 0.998 | 0.0355 ± 0.0037 | 0.00048 ± 0.00021 |
| leaky_relu | 0.999 | 0.0369 | 0.00070 |
| tanh | 0.531 | 0.0334 ± 0.0286 | **0.00026** |
| sigmoid | 0.528 | 0.0204 ± 0.0134 | **0.00031** |
| softplus | 0.914 | 0.0236 ± 0.0095 | **0.00026** |
| elu | 0.678 | 0.0379 | 0.00038 |
| weight decay 0.01 | 0.998 | 0.0358 | 0.00051 |
| weight decay 0.1 | 0.998 | 0.0391 | 0.00074 |
| weight decay 1 | 0.577 | **0.0246 ± 0.0020** | 0.01214 |
| dropout 0.1 | 0.999 | 0.0415 | 0.00297 |
| dropout 0.3 | 0.860 | 0.0395 | 0.01239 |
| momentum, lr 0.01 | 0.987 | 0.0344 | 0.00192 |
| momentum, lr 0.03 | 0.997 | 0.0361 | 0.00097 |
| step schedule ×0.5 / 4000 | 0.999 | 0.0355 | 0.00036 |
| cosine schedule | 0.999 | 0.0356 | **0.00019 ± 0.00004** |

What this says, per kind of problem:
- Sharp boundaries (spirals): ReLU or leaky ReLU. The smooth bends (tanh,
  sigmoid, ELU) failed at this rate, and softplus reached only 91%.
- A smooth target: smooth bends beat ReLU (tanh and softplus 0.00026 against
  0.00048), and the cosine schedule beat everything (0.00019, 2.5× below
  the baseline). Softplus at patience 50 reached 0.00013.
- Few noisy rows: strong weight decay (1) gave 31% less error with a small
  spread. Dropout did not help here and hurt the clean problems (smooth 6×
  worse at 0.1), so it stays off by default. Weight decay 1 ruins clean
  problems; 0.01-0.1 changed nothing measurable.
- Momentum never beat Adam.
- The schedules changed nothing on noisy, which stops at ~2,000 steps,
  before the rate falls.

Defaults stay ReLU, Adam, constant rate, no decay and no dropout. Patience
is now 20. The other abilities are options to pick per problem, by
measuring.

### Harder pictures (2026-11-24, owner: "a spiral with more arms. Or a maze, or like a galaxy")

`zig build shapes -Doptimize=ReleaseFast [-- FIRST_SETTING]`
(experiments/shapes.zig) (retired 2026-11-29; the source is at commit 2c44a36: `git show 2c44a36:experiments/shapes.zig`): 20,000 training points, 5,000 test points, at
most 30,000 steps of 64, 3 seeds. A maze also counts as redrawn when every
pixel centre is right.

| setting | spirals 8 arms | maze 8 / 16 / 32 cells: pixels right (redrawn) | galaxy 2 / 4 windings: error share |
| --- | ---: | --- | --- |
| relu 64,64 | 0.997 | 0.947 (0/3) / 0.631 / 0.515 | 0.063 / 0.575 |
| relu 128x3 + cosine | 0.999 | 0.999 (2/3) / 0.689 / 0.518 | 0.010 / 0.608 |
| relu 256x4 + cosine | 0.998 | 0.999 (2/3) / 0.690 / 0.516 | 0.019 / 0.422 |
| softplus 128x3 + cosine | 0.852 | 0.856 / 0.615 / 0.516 | 0.089 / 0.606 |
| **Fourier 6 + relu 128x3 + cosine** | 0.998 | 0.997 (1/3) / **0.994** / **0.900** | 0.019 / **0.064** |
| Fourier 8 + relu 256x4 + cosine | 0.998 | 0.997 (2/3) / 0.985 / 0.833 | 0.024 / 0.077 |

From two raw coordinates the network learns smooth shapes and stops at fine
detail: a 16-cell maze stays near a coin toss whatever the size of the
network. Fourier features (sin and cos of π·2^f·x, f = 0..5) change only the
inputs and take it to 99.4% of pixels, and the 4-winding galaxy from 0.42 to
0.064 of the variance. 4×4 mazes are redrawn exactly every time; nothing
larger was redrawn without a pixel wrong. Not in the library yet: a
`data` input transform and `zneuro train --fourier F` would make it general.

### Building a packing from its parts (2026-11-24, owner: "take one of the square packing formulas and see if it can build the same")

`zig build goebel -Doptimize=ReleaseFast [-- OUT.csv | formula OUT.csv]`
(experiments/goebel.zig). The Göbel strip: side k + 1/√2 holds k² + j
squares, j = ⌊(√2 − 1)(k − 2)⌋ + 1. Built from the formula for k = 2..31,
every packing passes `zpack score` (0 rejected), and the builder rebuilds
all 30 from perfect scores. The network scores candidate parts: upright
squares on any wall's lattice, and 45° squares at half steps on and beside
the diagonal (30,322 candidates from 22 training sizes, 6,615 of them in
the formula). The builder takes them best first and keeps what fits.

| setting, seed | training sizes won | unseen k: squares placed of the target |
| --- | ---: | --- |
| relu 128x3 + cosine, 0 | 2/22 | 4: 17/17 won; 9: 82/84; 14: 199/201; 19: 367/369; 24: 584/586; 29: 851/853; 31: 966/974 |
| relu 128x3 + cosine, 1-2 | 2/22 | 4: 16/17; 19: 347-355/369; 31: 927-939/974 |
| relu 256x4 + cosine, 0-2 | 1-2/22 | 4: won once; 31: 891-946/974 |
| softplus 128x3 + cosine, 0-2 | 1-4/22 | 31: 924-966/974 |

The network places 96-99.9% of the squares on sizes it never saw, but wins
a size outright almost never: k = 4 twice, which is unseen, and 1-4 of the
22 training sizes. Its misses are the formula's own decision, how many 45°
squares the strip takes and on which half step. One wrong early pick blocks
the rest, and a greedy builder cannot undo it. The won packings pass
`zpack score`. Next by the target-choice rules: the network as a guide
inside a search (beam or backtracking over its ranking) with the exact
overlap check as the verifier.

### What helps what: every problem against every option (2026-11-24, owner: "run all our items to see how optimizing helps different issues")

`zig-out/bin/gradients matrix` (experiments/matrix.zig; `zig build matrix` before 2026-11-29): 8
challenges (an easy and a hard picture of each kind, plus the noisy and
smooth regressions, now `challenges` kinds) against 21 single changes from
the baseline (ReLU 64,64, Adam, lr 0.003, batch 64, at most 30,000 steps,
patience 20), 3 seeds: 528 runs in 147 s. Scores: spirals share right,
maze pixel centres right (higher is better); galaxy, noisy, smooth error as
a share of the variance (lower). ++ / -- = beyond twice the combined spread.

| setting | spirals 3 | spirals 8 | maze 8 | maze 16 | galaxy 2 | galaxy 8 | noisy 3 | smooth 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.9993 | 0.9949 | 0.9250 | 0.6241 | 0.0231 | 0.6110 | 0.1630 | 0.0011 |
| tanh | 0.3591 -- | 0.1423 -- | 0.7163 -- | 0.5378 -- | 0.0383 -- | 0.6135 | 0.0801 ++ | 0.0005 ++ |
| leaky_relu | 0.9991 | 0.9959 | 0.9400 | 0.6370 | 0.0268 | 0.6084 | 0.1321 | 0.0015 |
| sigmoid | 0.8743 -- | 0.4447 -- | 0.6644 -- | 0.5350 -- | 0.1680 -- | 0.6157 | **0.0603 ++** | 0.0005 ++ |
| softplus | 0.9093 -- | 0.3929 -- | 0.6978 -- | 0.5595 -- | 0.1942 -- | 0.6103 | 0.0721 ++ | **0.0004 ++** |
| elu | 0.4597 -- | 0.1573 -- | 0.7232 -- | 0.5418 -- | 0.2427 -- | 0.6376 -- | 0.0776 ++ | 0.0009 |
| deeper 128x3 | 0.9993 | 0.9981 | 0.9781 ++ | 0.6648 ++ | 0.0126 ++ | 0.6061 | 0.1722 | 0.0013 |
| 256x4 | 0.9991 | 0.9983 | 0.9885 ++ | 0.7000 ++ | 0.0129 ++ | 0.6134 | 0.1455 | 0.0013 |
| lr 0.001 | 0.9993 | 0.9447 -- | 0.8973 -- | 0.5672 | 0.0186 | 0.6138 | 0.1348 | 0.0012 |
| lr 0.01 | 0.9987 | 0.8113 | 0.8028 -- | 0.5901 -- | 0.0333 -- | 0.6089 | 0.1283 | 0.0019 -- |
| momentum, lr 0.03 | 0.9983 | 0.9287 -- | 0.7855 -- | 0.5451 -- | 0.0505 -- | 0.6069 | 0.1352 | 0.0030 -- |
| cosine | 0.9995 | 0.9981 | 0.9366 | 0.6449 ++ | 0.0125 ++ | 0.6115 | 0.1539 | 0.0011 |
| step x0.5 / 5000 | 0.9995 | 0.9829 -- | 0.9158 | 0.6302 | 0.0150 | 0.5987 | 0.1630 | 0.0009 |
| weight decay 0.1 | 0.9963 | 0.7716 -- | 0.7878 -- | 0.5448 -- | 0.0583 -- | 0.6117 | 0.1321 | 0.0015 -- |
| weight decay 1 | 0.4771 -- | 0.1678 -- | 0.5652 -- | 0.5298 -- | 0.4141 -- | 0.6520 -- | 0.0933 | 0.0258 -- |
| dropout 0.1 | 0.9991 | 0.5957 -- | 0.9112 | 0.6263 | 0.0390 -- | 0.5979 | 0.1161 | 0.0101 -- |
| no early stopping | 0.9989 | 0.9849 | 0.9331 | 0.6547 ++ | 0.0150 ++ | 0.5266 ++ | 0.2933 -- | 0.0009 |
| patience 3 (old default) | 0.9977 | 0.9747 -- | 0.7393 -- | 0.5222 -- | 0.0941 | 0.6360 -- | 0.1630 | 0.0042 -- |
| fourier 3 | 0.9992 | 0.9985 | **1.0000 ++** | **0.9991 ++** | **0.0063 ++** | 0.1197 ++ | 0.6125 -- | 0.0007 ++ |
| fourier 6 | 0.9998 | 0.9985 | 1.0000 ++ | 0.9899 ++ | 0.0090 ++ | 0.1140 ++ | 1.1293 -- | 0.0012 |
| ensemble of 4 | 0.9992 | 0.9965 | 0.9619 ++ | 0.6455 ++ | 0.0159 ++ | 0.5624 | 0.0932 | 0.0007 |
| fourier 6 + 128x3 + cosine | 0.9994 | 0.9990 | 1.0000 ++ | 0.9976 ++ | 0.0074 ++ | **0.0644 ++** | 1.0116 -- | 0.0014 |

What helps, by kind of problem:

- **Fine detail from a few coordinates (mazes, galaxies):** Fourier features
  are the big lever (16×16 maze 62% → 99.9% of pixels with 3 bands; galaxy
  of 4 windings 0.61 → 0.06 with the mix). Then capacity (deeper or wider),
  an ensemble, the cosine schedule, and on the galaxy not stopping early.
  Every smooth bend (tanh, sigmoid, softplus, ELU) hurts: tanh and ELU fail
  the spirals outright (three arms 0.36 and 0.46 against chance 0.33).
- **Few noisy rows:** smooth bends are the big lever (sigmoid 0.163 → 0.060,
  2.7× lower), then an ensemble (0.093) and strong weight decay (0.093).
  Fourier features are a disaster (0.61 to 1.13, worse than predicting the
  mean): they let 300 noisy rows be fitted exactly. Not stopping early
  doubles the error.
- **A smooth clean formula with plenty of rows:** smooth bends (softplus
  0.0011 → 0.0004), then 3 Fourier bands and an ensemble.
- **Never helped here:** weight decay 0.1 and 1 (except noisy), dropout,
  momentum, lr 0.01, patience 3, the step schedule. Leaky ReLU equals ReLU.

So no option is good everywhere; the kind of data decides. Fourier and
smooth bends, the two biggest levers, each ruin the other kind of problem.
That is what `zneuro challenge` is for: try the option on the challenge
nearest your data first. Two of these lessons are now gate checks (sigmoid
beats ReLU on few noisy rows; Fourier over-learns them).

### Gradients: each tool swept over a range (2026-11-24, owner: "try gradients of the tools against the problems")

`zig build gradients -Doptimize=ReleaseFast [-- KNOB]`
(experiments/gradients.zig): 9 knobs, 49 values, the same 8 challenges and
baseline as the matrix (patience 20), 3 seeds: 1,176 runs in 192 s. Bold
is each problem's best value.

| knob | spirals 3 | spirals 8 | maze 8 | maze 16 | galaxy 2 | galaxy 8 | noisy 3 | smooth 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fourier bands, best | 6 | 4 | 1 | 3 | 3 | 4 | 0 | 3 |
| width (2 layers), best | 64 | 128 | 128 | 128 | 128 | 32 | 128 | 64 |
| depth (width 64), best | 2 | 4 | 4 | 4 | 4 | 6 | 1 | 2 |
| learning rate, best | 0.003 | 0.003 | 0.003 | 0.003 | 0.001 | 0.01 | 0.03 | 0.003 |
| weight decay, best | 0 | 0 | 0 | 0 | 0 | 0.01 | 3 | 0.03 |
| dropout, best | 0 | 0 | 0.05 | 0.05 | 0 | 0.1 | 0.2 | 0 |
| ensemble, best | 1 | 8 | 4 | 8 | 8 | 2 | 8 | 8 |
| patience, best | 50 | 50 | 50 | 50 | 50 | 50 | (all equal) | 50 |
| batch, best | 256 | 256 | 256 | 256 | 256 | 256 | 128 | 256 |

The curves (full tables in the run's output):

- **Fourier bands rise fast and peak at 3-4.** One band already redraws the
  8×8 maze; 16×16 goes 0.62, 0.76, 0.97, 0.999 at 0-3 bands, then falls
  (0.96 at 8). On the noisy rows every band is worse: 0.16, 0.34, 0.55,
  0.61, 0.86, 1.13 at 0, 1, 2, 3, 4, 6. Default to 3 on dense pictures,
  never on few noisy rows.
- **Depth beats width for fine detail.** Width alone leaves the 16×16 maze
  at 0.62 from 16 to 256; depth 4 lifts it to 0.75, and depth 6 takes the
  4-winding galaxy from 0.61 to 0.11 *without* Fourier. But depth 6 also
  dropped the maze to 0.52 (less stable). The noisy rows want depth 1
  (0.087).
- **Learning rate peaks at 0.003 on six of eight.** Noisy improves all the
  way to 0.03 (0.097): a coarse rate is a regulariser there.
- **Weight decay and dropout fall off steadily everywhere except noisy**,
  where they climb the other way: decay 3 reaches 0.059, the best noisy
  result of all, tied with sigmoid.
- **Ensembles help steadily with shrinking returns** (noisy 0.163, 0.104,
  0.093, 0.090 at 1, 2, 4, 8; smooth 0.0011 to 0.0006), at a linear cost.
- **Patience: more is better or equal on every problem** (galaxy 8: 0.61 at
  20, 0.54 at 50; smooth 0.0011, 0.0007), for 1.6× the time; with the best
  point kept it never loses. **The default is now 50.** The capability gate
  still passes, and the Fourier galaxy check went from 0.087 to 0.038.
- **Bigger batches helped nearly everywhere** (maze 8: 0.925 → 0.985 at
  256), but at a fixed number of steps a bigger batch is also more compute
  (4× at 256, 7.0 against 1.7 s per run). Not yet measured: batches at equal
  compute (steps × batch held constant).

One pattern runs through every knob: on the dense problems whatever adds
fitting power or training helps (Fourier, depth, ensemble, patience,
batch), and whatever restrains the fit hurts (decay, dropout, high rate,
depth 1). On the few noisy rows every one of those turns the other way.
The first question for any data is which side it is on: does a held-back
error rise while the training error falls?

### Layer shapes: walls stacked differently (2026-11-24, owner: "What about layer shapes")

`zig build gradients -Doptimize=ReleaseFast -- shape`: 8 profiles of dense
layers, 8 challenges, 3 seeds, 192 runs in 58 s.

| shape | spirals 8 | maze 8 | maze 16 | galaxy 2 | galaxy 8 | noisy 3 | smooth 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| even 64,64 (base) | 0.9949 | 0.9250 | 0.6241 | 0.0231 | 0.6110 | 0.1630 | 0.0011 |
| even 96,96,96 | 0.9967 | 0.9827 | 0.6630 | **0.0085** | 0.5098 | **0.1453** | 0.0016 |
| funnel 256,64,16 | 0.9296 | 0.9516 | 0.6113 | 0.0174 | 0.4983 | 0.1528 | 0.0018 |
| widening 16,64,256 | 0.9976 | 0.9873 | **0.7692** | 0.0110 | 0.4553 | 0.2262 | 0.0020 |
| diamond 32,128,32 | 0.9951 | 0.9781 | 0.6887 | 0.0129 | 0.4478 | 0.1627 | 0.0013 |
| hourglass 128,16,128 | 0.9915 | 0.7958 | 0.5534 | 0.0141 | 0.6103 | 0.1803 | 0.0016 |
| even 128x4 | **0.9983** | **0.9965** | 0.7224 | 0.0106 | **0.1124** | 0.2190 | 0.0017 |
| funnel 256,128,64,32 | 0.9811 | 0.9873 | 0.6700 | 0.0120 | 0.6044 | 0.2219 | **0.0011** |

Even, deep stacks win most; a narrow waist (hourglass) hurts; a funnel
gains nothing over an even stack.

### Blocks: conv layers ("3D layers") against walls (2026-11-24, owner: "Is it possible to build 3d layers instead of walls?")

A conv layer (`spec.Layer.conv`, `Spec.grid`) puts its units on the
input's h × w grid with channels per cell; each unit sees only the k × k
patch around its cell, and every cell uses the same weights. On the
reference (gradient-checked in f64, also under dropout) and the CPU
backend (matches the reference; bit-identical at 1, 3, 16 threads); on
the card since 2026-11-25 (see "Blocks on the card" below). Model file version 3 (now 4, with patch masks); `--blocks 16,16`,
`--block-k`, `--grid HxWxC`, `--layers none`; `Recipe.blocks`;
`Trained.regrid` plays a block network on another board size.

The test is the Game of Life (`challenges` kind `life`): one generation,
every cell a two-way choice, scored by cells right and by boards entirely
right. `zig build blocks -Doptimize=ReleaseFast` (experiments/blocks.zig) (retired 2026-11-29; the source is at commit 2c44a36: `git show 2c44a36:experiments/blocks.zig`),
at most 4000 steps of 64 boards, 1000 test boards, 3 seeds, 537 s:

| network | 8x8 knobs | 8x8 cells / boards | 16x16 cells / boards | 32x32 cells / boards |
| --- | ---: | ---: | ---: | ---: |
| walls 256,256 | 115,328 | 0.9994 / 0.961 | 0.7506 / 0.000 | 0.7162 / 0.000 |
| walls 1024,1024 | 1,247,360 | 0.9965 / 0.808 | 0.7312 / 0.000 | 0.7158 / 0.000 |
| one block of 16 | 194 | **1.0000 / 1.000** | 0.9958 / 0.684 | 0.9959 / 0.667 |
| blocks 16,16 | 2,514 | **1.0000 / 1.000** | **1.0000 / 1.000** | **1.0000 / 1.000** |

Training boards needed (8×8): one block learns the rule exactly from **30
boards**; walls 1024,1024 reach 0.77 of cells from 3000 boards and get
almost no board entirely right.

Transfer: one block of 16 trained on 8×8 boards, played with the same 194
weights on 16×16, 32×32 and 64×64: every cell and every board right, all
three seeds. Walls cannot be moved at all (their weights are tied to the
board), and trained directly on 16×16 they fall to 0.75 of cells (about
what "every cell dead" scores) with no board right.

Lessons:
- When the answer at each place depends on its neighbourhood by the same
  rule everywhere, blocks are the right shape: 1,900× fewer knobs, 100×
  fewer examples, and the rule moves to any board size. Walls must learn
  the rule again for every cell, and fail as soon as the board grows.
- Trained on small boards, then moved, beat training on big boards
  directly (one block: perfect from 8×8; 0.68 of boards trained on 16×16
  within the same steps). Small examples first is a cheap curriculum.
- Speed: conv patches are gathered and dotted 16 wide (1.75× on one input
  channel, more on wide layers); the 32×32 runs still took 2-6 minutes.
  Next: blocks on the card (done 2026-11-25: 32x32 Life in 3.4 s per run
  there), and a faster first CPU layer (open).

The gate gained a check: one block learns 8×8 Life exactly in 2000 steps,
and the same weights play 32×32 boards with every board right.

### Patch shapes on a flat board (2026-11-24, owner: "patch on flat first. Should be symmetrical or for the board of data")

A block's patch can be any shape: a mask over its k × k window
(`spec.Conv.mask`, named shapes in `spec.Patch`: square, plus, x, diamond,
star, and the lopsided above and upper_half; `--block-patch`,
`Recipe.block_patch` / `block_mask`; model file version 4). Masked weights
stay zero and get no gradient (gradient-checked; fast path equals plain).
The test is a family of grid rules on 10×10 boards (`challenges` kind
`rule`), each reading a different neighbourhood: the square (Life), the
plus, the diagonals, a reach-2 star, and "wind" (rule 110 from the three
cells above, lopsided).

`zig build patches -Doptimize=ReleaseFast && zig-out/bin/patches`
(experiments/patches.zig) (retired 2026-11-29; the source is at commit 2c44a36: `git show 2c44a36:experiments/patches.zig`): one block of 16 then a 1x1 output, at most
3000 steps of 64, 3 seeds, 255 runs in 176 s. Boards entirely right:

| shape (weights used) | square (Life) | plus | x | star, reach 2 | wind |
| --- | ---: | ---: | ---: | ---: | ---: |
| square 3x3 (194) | **1.000** | 1.000 | 1.000 | 0.000 | 1.000 |
| plus (130) | 0.000 | **1.000** | 0.000 | 0.000 | 0.000 |
| x (130) | 0.000 | 0.000 | **1.000** | 0.000 | 0.000 |
| above (114) | 0.000 | 0.000 | 0.000 | 0.000 | **1.000** |
| diamond, reach 2 (258) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| star, reach 2 (322) | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 |
| upper half, reach 2 (258) | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| square 5x5 (450) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| two plus blocks (1,426) | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |

(Bold: the shape that matches the rule.) It is all or nothing: a shape
that covers the rule's neighbourhood gets every board right; one that
misses a single needed cell gets none (0.67-0.77 of cells, about what
guessing scores). Two plus blocks reach the diagonals by stacking (a plus
of a plus is a diamond), so they learn Life and the X rule, but not the
star, whose corners lie past a diamond. Every covering shape learned from
30 training boards, the matched one and the big 5x5 square alike.

**Symmetric or fitted to the data: let the data choose.** Train a big
square block, read where its weight went (`conv.weightMap`), keep the
positions with at least 30% of the largest (`conv.maskFrom`), and train
that shape alone:

| rule | shape read off the trained 5x5 square | trained alone: boards right | weights (5x5 square: 450) |
| --- | --- | ---: | ---: |
| square (Life) | the 3x3 ring and the centre | 1.000 | 194 |
| plus | the plus | 1.000 | 130 |
| x | the diagonals and the centre | 1.000 | 130 |
| star, reach 2 | the star | 1.000 | 322 |
| wind | the three cells above only | 1.000 | **98** |

The data found each rule's neighbourhood exactly, and for wind it found
a better shape than mine: rule 110 does not use the cell itself, so the
read-off shape drops it (98 weights against 114 for "above"). A symmetric
shape is right only when the rule is symmetric; a lopsided rule wants a
lopsided patch; and a big square plus `weightMap` / `maskFrom` tells you
which. The gate gained this as a check (the plus rule gives back exactly
the plus).

### What the experiments left in the library (2026-11-24, owner: "these need to be tests on how the nn is made and tools available ... a learning point or usable on other similar items")

| Tool | Where | What it is for | Learned from |
| --- | --- | --- | --- |
| `recipe.train` (`Recipe`, `Trained`) | src/recipe.zig | The one training path as a call: encode, build, fit, keep what predicting needs; copies the rows | every experiment re-wrote it |
| `data.Encoding`, `--fourier F` | src/data.zig, model file v2 | Fine detail from few inputs; kept in the model so `predict` applies it | maze 69% → 99.4% of pixels |
| `challenges`, `zneuro challenge`, `challenges.runMany` | src/challenges.zig | Spirals, mazes, galaxy, noisy, smooth, Life, grid rules with exact scores; try a setting before using it on real data; `runMany` trains any set of them through the runner | the harder-pictures ladder |
| capability gate, `zig build capability` | src/capability.zig | Measured abilities and known limits as checks (7 then; 12 and ~35 s now, ReleaseFast; silent unless one fails) | L4 and the ladders |
| `assemble.greedy`, `assemble.repair` | src/assemble.zig | Build a whole from scored parts with the caller's exact fit check | the Göbel strip |
| `runner.run` (with `Recipe.runs`, `Trained.member`, fit `independent`) | src/runner.zig | Many settings x seeds on every CPU thread and the card, placed by trial, planned for the finish, balanced by stealing | the block sweeps (2026-11-25) |
| `Trainer.setEvalData` / `evalLoss` | src/trainer.zig, src/vk_trainer.zig | Score rows where the trainer runs (card: its own big batch; CPU: fixed pieces over the pool) | a card run spent most of its time scoring on one CPU thread |

The gate was mutation-checked: Fourier bands all at one frequency fail
it (the 16×16 maze drops). The same mutant showed that the galaxy does better with the low
frequency alone (0.044 against 0.087 of the variance): the galaxy needs
smooth angular features, the maze needs fine ones, so `--fourier` is a
per-problem setting, measured per problem.

The Göbel builders, on the same network scores (2 settings × 3 seeds, 8
unseen sizes each, so 48 tries):

| builder | unseen sizes built exactly | notes |
| --- | ---: | --- |
| greedy | 4 / 48 | k = 4 only |
| repair (one ban per round, least confident first) | **8 / 48** | k = 4, and k = 9 (84 squares, the formula's own packing) 3 times; big boxes gain 1-5 squares |
| beam by the network's likelihood, blocked parts free | 0 / 48 | fills with builds that took a wrong part early |
| same, blocked parts charged as soon as they are ruled out | 0 / 48 | about 100 of 974 squares: the likelihood is the wrong goal |

Lessons for any "build from parts" problem: (1) the objective must be the
one the caller needs (here the count), not the network's probability of
the set; (2) a wrong part costs what it blocks, and that cost has to be
counted when the part is taken; (3) on big boxes no single ban helps, so
the next step is bans of pairs, or a network that sees the parts already
placed (it now scores every part alone).

### Blocks on the card, block sizes, batch at equal compute (2026-11-25, owner: "test blocks on GPU first, a block size sweep, and batch gradient sweep")

**Blocks on the card.** Three kernels (shaders/nn_conv_forward.comp,
nn_conv_grad_w.comp, nn_conv_delta.comp) read each layer's geometry
(H, W, channels in and out, k, the 64-bit mask) from a small `convs`
buffer, indexed by a `layer` push constant (the push block is now exactly
the guaranteed 128 bytes). A conv weight is shared by every cell of every
row, so its gradient is one workgroup of 256 that strides over B·H·W terms
and adds them in a fixed tree: the same bits every run. Tests: the card's
gradient against the reference on three conv nets (square 3x3 and 1x1
into a wall; masked star and lopsided "above" with a softmax per cell; a
5x5 square with 17 channels), training with two networks with and
without dropout, and a masked block with nonzero weights outside its mask
(loaded with `restoreState`; training alone keeps them at zero, so a
forward kernel that ignored the mask passed every other test).
Mutation-checked: mask ignored in forward / in the gradient, a delta
mirrored the wrong way, a reduction that dropped half: each fails.

Speed, `zig build blockspeed -Doptimize=ReleaseFast && zig-out/bin/blockspeed`
(Life, one generation; ms per step, `placement.perStep`):

| board | blocks | k | batch | knobs | 1 thread | pool (15) | card | card vs pool | card vs 15 jobs at once |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8 | 16 | 3 | 64 | 194 | 0.758 | 0.244 | 0.086 | 2.82x | 0.99x |
| 16x16 | 16 | 3 | 64 | 194 | 2.962 | 1.331 | 0.273 | 4.88x | 1.27x |
| 32x32 | 16 | 3 | 64 | 194 | 12.209 | 4.934 | 0.950 | 5.19x | 1.45x |
| 32x32 | 16 | 3 | 8 | 194 | 1.504 | 1.498 | 0.744 | 2.01x | 0.23x |
| 32x32 | 16 | 3 | 256 | 194 | 47.948 | 8.030 | 1.659 | 4.84x | 3.34x |
| 16x16 | 16,16 | 3 | 64 | 2514 | 8.540 | 3.857 | 0.913 | 4.23x | 1.05x |
| 16x16 | 32,32,32 | 3 | 64 | 18882 | 42.163 | 17.522 | 8.378 | 2.09x | 0.58x |
| 16x16 | 2 | 3 | 64 | 26 | 1.462 | 0.656 | 0.247 | 2.65x | 0.68x |
| 16x16 | 16 | 5 | 64 | 450 | 4.082 | 1.790 | 0.310 | 5.77x | 1.54x |
| 64x64 | 16 | 3 | 64 | 194 | 48.402 | 20.037 | 5.096 | 3.93x | 1.09x |

The last column is measured: 15 single-thread jobs running at once (the
first version of this table divided one thread's time by 15 and said the
CPU jobs out-ran the card almost everywhere; that was wrong, see "What
fills the card" below: 15 jobs at once reach only ~0.57 of 15x one
thread). One job: the card is 2-5.8x faster than the whole CPU pool (the
pool splits a batch's rows, so small batches barely scale on it). Against
15 jobs at once, one network at batch 64 is about even (0.99-1.54x),
batch 8 loses (0.23x), batch 256 wins (3.3x), and many channels (32,32,32)
lose (0.58x). Through the CLI, `zneuro challenge life 16 --blocks 8,8 --layers
none --batch 16 --steps 2000`: card 2.89 s, CPU pool 4.59 s, both every
board right.

**Block sizes**, `zig-out/bin/blocksweep size` (experiments/blocksweep.zig):
3x3 patches, ReLU, batch 64, at most 4,000 steps, 3 seeds, 1,000 test
boards; Life on 16x16, rules on 10x10. Cells right / boards entirely right.

| blocks | channels | knobs (life) | life 16x16 | plus | wind | star r2 | s per run |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 26 | 0.7933 / 0.000 | 0.8929 / 0.350 | 0.9827 / 0.726 | 0.7137 / 0.000 | 5.1 |
| 1 | 4 | 50 | **1.0000 / 1.000** | **1.0000 / 1.000** | **1.0000 / 1.000** | 0.7242 / 0.000 | 7.4 |
| 1 | 8 | 98 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 0.7244 / 0.000 | 7.5 |
| 1 | 16 | 194 | 0.9958 / 0.684 | 1.0000 / 1.000 | 1.0000 / 1.000 | 0.7228 / 0.000 | 10.4 |
| 1 | 32 | 386 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 0.7236 / 0.000 | 16.7 |
| 2 | 2 | 64 | 0.9399 / 0.460 | 0.9527 / 0.667 | 0.9405 / 0.642 | 0.8735 / 0.012 | 8.7 |
| 2 | 4 | 198 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 0.9492 / 0.495 | 11.5 |
| 2 | 8 | 682 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | **1.0000 / 1.000** | 15.7 |
| 2 | 16 | 2514 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 19.4 |
| 2 | 32 | 9634 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 93.9 |
| 3 | 2 | 102 | 0.9318 / 0.015 | 0.9884 / 0.690 | 1.0000 / 1.000 | 0.8655 / 0.008 | 14.4 |
| 3 | 4 | 346 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 0.9987 / 0.883 | 19.0 |
| 3 | 8 | 1266 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 25.3 |
| 3 | 16 | 4834 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 36.9 |
| 3 | 32 | 18882 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 1.0000 / 1.000 | 163.5 |

180 runs, 367 s wall on 14 threads + the card (46 runs on the card).

- Reach decides depth: one 3x3 block cannot learn the reach-2 star at any
  width (0.72 of cells, no board, 2 to 32 channels alike); two 3x3 blocks
  (a 5x5 view) learn it exactly from 8 channels. Depth stands in for a
  bigger patch.
- Width needed is tiny: Life exactly with one block of 4 channels (50
  knobs). 2 channels is too few everywhere; past 8, width only costs time
  (2x32 is 6x slower than 2x8 for the same answer).
- One block of 16 lost Life on one seed of 3 (0.684 of boards mean), where
  4, 8 and 32 did not: single runs at this budget can stall, so compare
  seeds, not one run.

**Batch at equal compute**, `zig-out/bin/blocksweep batch`: blocks 16,16,
each run may see the same number of boards, checks after the same number
of boards. At the full 256,000 boards every batch solved every rule (a
ceiling), so the table is by smaller budgets (216 runs, 110 s):

| batch | 8k boards: life / star r2 (boards right) | 32k boards: life / star r2 | 128k boards: life / star r2 |
| ---: | ---: | ---: | ---: |
| 8 | **1.000 / 0.900** | **1.000 / 1.000** | 1.000 / 1.000 |
| 16 | 0.996 / 0.720 | 1.000 / 1.000 | 1.000 / 1.000 |
| 32 | 0.779 / 0.286 | 1.000 / 0.992 | 1.000 / 1.000 |
| 64 | 0.064 / 0.010 | 0.999 / 0.874 | 1.000 / 1.000 |
| 128 | 0.000 / 0.000 | 0.861 / 0.439 | 1.000 / 0.996 |
| 256 | 0.000 / 0.000 | 0.123 / 0.022 | 0.999 / 0.948 |

(plus and wind follow the same order, full tables in the tool's output.)
Per board seen, the smallest batch learns fastest, by far: batch 8 does
in 8k boards what batch 256 does not in 32k. A board is already
H·W examples of the same weights (256 cells on 16x16), so even batch 8
averages 2,048 cell gradients a step; more steps beat a smoother
gradient. On the CPU the time per board is about the same at every batch;
on the card small batches waste it (32x32: 0.54 ms for 8 boards against
1.68 ms for 256), so the card wants a population, or bigger boards, to
fill it at small batch.

**Walls, the same question**, `zig build gradients -Doptimize=ReleaseFast
-- equal` (new knob "batch at equal compute": steps = 30,000·64 / batch,
checks every 100·64 / batch steps), 144 runs, 21 s:

| batch | spirals 3 | spirals 8 | maze 8 | maze 16 | galaxy 2 | galaxy 8 | noisy 3 | smooth 20 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.9995 | 0.9909 | 0.8847 | 0.5911 | 0.0220 | **0.4541** | 0.2650 | 0.0013 |
| 16 | 0.9993 | 0.9719 | 0.9020 | 0.5969 | 0.0204 | 0.5326 | 0.2708 | 0.0013 |
| 32 | 0.9995 | 0.9933 | 0.9089 | 0.6287 | 0.0189 | 0.5566 | 0.1502 | **0.0010** |
| 64 (base) | 0.9993 | **0.9949** | 0.9250 | 0.6241 | 0.0231 | 0.6110 | 0.1630 | 0.0011 |
| 128 | **0.9995** | 0.9942 | **0.9273** | **0.6560** | **0.0180** | 0.6137 | **0.1288** | 0.0012 |
| 256 | 0.9991 | 0.9915 | 0.9100 | 0.6348 | 0.0235 | 0.6121 | 0.1344 | 0.0013 |

(spirals, maze: share right, higher is better; galaxy, noisy, smooth:
error share, lower is better.) Walls go the other way: batch 128 is best
on 5 of 8 problems, and small batches hurt noisy rows most (0.265 at 8
against 0.129 at 128): one row is one example, so a small batch is a
noisy gradient. Galaxy 8 is the exception (batch 8 best). Early stopping
ended most of these runs well before the cap (about 2 s per run), so
"equal compute" is the ceiling, not the time spent. The rule for both:
what matters is the examples per step, cells for blocks and rows for
walls. Blocks have hundreds per board, so small batches; walls want
about 128 rows.

### What fills the card (2026-11-25, owner: "So the GPU is faster at single purpose tasks, but has a hard time at different concurrent tasks? Lets sharpen it towards what its most efficient at")

The card is not bad at concurrency; it needs it. A training step is 8-12
dispatches with a barrier between each, and each dispatch runs one
invocation per unit x row x network. With one small network at a small
batch most of the card's 64 compute units sit idle while the fixed cost
per dispatch is paid anyway: 16x16 Life with blocks 8,8 never steps faster
than ~0.15 ms, whatever the work. Separate jobs do not help, since they
queue one after another. What helps is more work in the same dispatches: a
bigger batch, bigger boards, or a population of P networks (zneuro trains
a population in one set of dispatches; N3).

`zig build blockspeed -Doptimize=ReleaseFast && zig-out/bin/blockspeed fill`
times the card over population x batch and measures the CPU's real rival:
15 single-thread jobs running at once (P = 1 each), as the sweeps run them.
Cell: card ms per step / card throughput against those 15 jobs (network-rows
per second; > 1: the card wins). 91 s.

Blocks 8,8 (682 knobs), 16x16 Life:

| networks \ batch | 8 | 32 | 128 | 512 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.152 / 0.45x | 0.229 / 1.21x | 0.486 / 2.29x | 1.204 / 3.72x |
| 4 | 0.192 / 1.42x | 0.392 / 2.82x | 1.025 / 4.35x | 3.529 / 5.08x |
| 16 | 0.379 / 2.88x | 0.963 / 4.61x | 3.344 / **5.33x** | 13.672 / 5.24x |
| 64 | 0.937 / 4.66x | 3.327 / **5.33x** | 13.440 / 5.31x | - |
| 256 | 3.340 / 5.23x | 13.440 / 5.28x | - | - |

Blocks 8,8, 32x32 Life:

| networks \ batch | 8 | 32 | 128 | 512 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.572 / 0.48x | 0.851 / 1.30x | 1.673 / 2.66x | 5.047 / 3.55x |
| 4 | 0.723 / 1.53x | 1.354 / 3.28x | 3.953 / 4.51x | 14.783 / 4.85x |
| 16 | 1.291 / 3.42x | 3.708 / 4.78x | 13.910 / 5.13x | 61.764 / 4.64x |
| 64 | 3.640 / 4.85x | 13.479 / **5.26x** | 58.719 / 4.86x | - |
| 256 | 13.404 / **5.27x** | 57.822 / 4.91x | - | - |

Walls 64,64 (4,547 knobs), spirals (2 inputs, 3 outputs):

| networks \ batch | 8 | 32 | 128 | 512 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.027 / 0.04x | 0.039 / 0.10x | 0.149 / 0.10x | 0.355 / 0.17x |
| 4 | 0.026 / 0.16x | 0.040 / 0.38x | 0.162 / 0.36x | 0.398 / 0.59x |
| 16 | 0.029 / 0.58x | 0.092 / 0.66x | 0.272 / 0.87x | 0.507 / **1.86x** |
| 64 | 0.090 / 0.75x | 0.267 / 0.91x | 0.594 / 1.59x | - |
| 256 | 0.235 / 1.14x | 0.795 / 1.21x | - | - |

Walls 256,256 (263,168 knobs), 16x16 Life as 256 inputs, 512 outputs:

| networks \ batch | 8 | 32 | 128 | 512 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.314 / 0.11x | 0.351 / 0.33x | 0.565 / 0.95x | 1.652 / **1.48x** |
| 4 | 0.356 / 0.38x | 0.618 / 0.74x | 1.678 / 1.28x | 9.908 / 0.99x |
| 16 | 1.773 / 0.30x | 3.019 / 0.61x | 9.175 / 0.93x | 41.298 / 0.95x |
| 64 | 4.822 / 0.45x | 11.758 / 0.62x | 41.620 / 0.82x | - |
| 256 | 16.292 / 0.53x | 40.225 / 0.73x | - | - |

15 single-thread jobs at once against 1 thread x 15: 0.57-0.58 (blocks),
0.59-0.63 (small walls), 0.42-0.57 (big walls, lower as the batch grows).
The 9800X3D has 8 cores carrying 16 threads; past 8 jobs each extra thread
adds well under a core.

Findings, for every future build:

1. **The card is a throughput machine; feed it one big step.** Its time per
   step stays near flat until the step holds enough work, then grows in
   line with the work. Below that point you pay for an idle card.
2. **Blocks fill it at about 100k-130k cell-rows per step** (networks x
   batch x cells: 16x16 at P x B >= 512, 32x32 at >= 128). Past that the
   card holds a flat **~5.3x the whole CPU** (all 15 threads busy with
   separate jobs). One network at batch 8 uses under half of what the CPU
   gives (0.45x).
3. **Population is as good as batch.** 16 networks x 32 boards (4.61x) is
   close to 1 x 512 (3.72x), and better. So a small-batch rule (blocks
   learn most per board at batch 8, see above) and a busy card do not
   conflict: train the seeds or settings as one population at batch 8
   (64 x 8: 4.66x).
4. **Small walls are CPU work.** A 64,64 net is ~10 µs a step on one CPU
   thread; the card needs 16 x 512 network-rows to win at all (1.86x).
5. **Big walls barely fill it and fall off with population.** 256,256 peaks
   at 1.48x (one network, batch 512) and drops to ~1 or below as the
   population grows (P = 4 at batch 512 already 0.99x). Cause not measured.
   The dense kernels have no tiling (each invocation reads its whole weight
   row from memory); a cache limit fits P >= 16 (P x 263k knobs x 4 buffers
   = 67 MB, past a 64 MB cache) but not the P = 4 drop. Profile before
   fixing; a tiled dense kernel is the likely fix if big walls matter.
6. **Many channels are the conv kernels' weak spot** (32,32,32 at 0.58x
   against the CPU jobs, against 1.05-1.54x for 8-16 channels): each
   invocation loops over 9 x 32 inputs alone. Shared-memory tiles of the
   input patch are the fix if wide blocks matter.
7. **Measure parallel CPU throughput, never divide by thread count.** The
   first version of the block speed table did, and reversed the answer.

What this means for how zneuro runs work:
- One job: `placement.trial` (unchanged) measures the real job on both and
  picks; it already sees all of the above.
- A sweep: CPU jobs on every thread plus the card as one more worker
  (blocksweep) is right only for jobs that fill the card. For small-batch
  block runs the card should take several seeds or settings as one
  population. That needs per-network early stopping in `fit` (it stopped
  the whole population on its best member), so seeds in one population
  would not be independent runs. Done the same day, below.

### Moving faster: scoring where training runs, independent populations, the runner (2026-11-25, owner: "Lets keep on what we're doing now, refining CPU and GPU usage to maximize. I like auto adapting or concurrency so that items move faster")

Three changes, in the order the measurements asked for them.

**1. Score where the trainer runs** (`Trainer.setEvalData` / `evalLoss`).
Early stopping scored the held-back rows, and the end of `fit` scored the
training rows, with `eval.loss`: one CPU thread, one network at a time.
On the card that was most of the run. `zneuro challenge life 16 --blocks
8,8 --layers none --batch 8 --steps 2000` (seconds inside `fit`):

| | card, checks | card, no checks | CPU pool, checks | CPU pool, no checks |
| --- | ---: | ---: | ---: | ---: |
| scoring on one CPU thread | 2.64 | 1.09 | 3.22 | 1.94 |
| scoring where the trainer runs, card at the training batch | 1.46 | 0.94 | 1.52 | 1.65 |
| card scoring in its own big batch | **0.57** | **0.48** | 1.56 | 1.35 |

Same losses to the last digit printed. The card runs forward + loss
only, in chunks of `eval_batch` rows (as many as 64 MB of activations
hold; it has its own acts, deltas and loss buffers, swapped in while it
records), and only one loss per row comes back. Scoring at the training
batch (8) took 2,250 tiny chunks for the final training loss; scoring
needs no gradients, so its batch can be far bigger. The CPU cuts each
network's rows into 32 fixed pieces over the pool and adds them in piece
order (the same sum at 1, 3 or 16 threads). Tests: both match `eval.loss`
for walls and blocks, at 1, 3 and 16 threads and on the card with a last
chunk that wraps past the end; mutants (a wrapped chunk counted whole, a
dropped piece) fail them.

**2. Independent populations** (`fit` `independent`, `Recipe.runs`,
`Trained.member`). Each network of a population keeps its own best
point and patience; a stopped one learns at rate 0 (its parameters stay
exactly put) while the others go on, and with keep_best each ends at
its own best. Run p of `Recipe{ .runs = n, .seed = s }` is bit-identical
to a lone run with seed s + p and `shuffle_seed` s, on the CPU and on the
card (tests compare every parameter, with keep_best on and off: with it
on, the final restore hid a missing freeze, so the off case is the one
that catches it).

**3. The runner** (`zneuro.runner.run`, src/runner.zig). Tasks are
settings with N seeds. Before starting, a trial (~20 ms per backend after
warm-up, cached by network shape; later 5 ms, every CPU thread timed at
once, the card at 1 network and the whole population: see below) times
one step of each task on one CPU thread and, as a whole population, on
the card. `plan` takes tasks
longest first and gives each to the side that would finish it sooner:
the card training all its seeds as one population, or the seeds spread
over the earliest-free CPU threads at their shared speed (first a
`cpu_share` constant of 0.57; later measured directly, with every thread
timed at once). Each side works down its list; when one runs out,
it takes unstarted work from the far end of the other's (the card takes a
whole task's remaining seeds as a population; a CPU thread one seed, and
only while the card has another task waiting). A seed gives the same
result wherever it lands (beyond card rounding), so placement changes
speed only. Test: every seed of every task once, each bit-identical to
its lone run on the backend it ran on; mutants (each seed shuffled by its
own seed, members handed back in the wrong order) fail it.

The block sweeps through the runner (`zig-out/bin/blocksweep size|batch
[plain|cpu]`; `plain` = every run alone, the card as one more worker;
`cpu` = no card):

| sweep | before today | CPU only | plain | runner, by card advantage | **runner, planned by finish** |
| --- | ---: | ---: | ---: | ---: | ---: |
| batch, 216 runs | 110.2 s | 127.6 s | 83.2 s | 61.9 s | **63.9 s** (+2.7 s trials) |
| size, 180 runs | 367.1 s | - | - | 388.3 s | **225.8 s** (+6.9 s trials) |

("before today": the scheduler of the morning, scoring on one CPU thread.
The batch sweep's CPU-only and plain runs already score on the device.)

What went wrong on the way, and the rule it gives:
- **Sorting by the card's advantage is a throughput rule, not a finish
  rule.** It gave the card everything it was better at; the card finished
  its 52 populations at 126 s, the CPU threads ran out of work at 123 s,
  and one 3x32-channel run on a lone CPU thread decided the finish at
  388 s. The longest single run sets the finish: plan longest first, each
  to the side that finishes it sooner. Then the sides ran out of work
  within 3 s (batch) and 30 s (size) of each other.
- Single seeds of a heavy, wide-channel net (the card's weak spot per
  network-row, 0.58x) still belong on the card when they are the longest
  runs: 5x one thread there.

**Every experiment on the runner** (same day, ec24230). `challenges.runMany`
runs any (setting, challenge) x seeds through it. Old scheduler (every
thread, one run each, heaviest first; scoring already on the device) against
the runner, same machine:

| tool | old | runner |
| --- | ---: | ---: |
| patches, 255 runs + maps | 181.3 s | **82.2 s** (2.2x) |
| matrix, 528 runs | 144.6 s | 114.6 s (1.26x) |
| gradients, 1512 runs | 254.5 s | 236.5 s (1.08x: small walls are CPU work) |
| blocksweep batch, 216 runs | 110.2 s | 71.0 s (1.55x) |

- Trials first cost 43 s on gradients (one shape after another, the card
  re-warmed for 25 ms each). Now: each shape once, CPU trials on every
  thread at once (which measures a thread's shared speed directly; the
  0.57 constant is gone), card trials back to back, warmed once: 0.2-6.5 s.
- The card thread's host work is small: 1 s of setup and 5-8 s of scoring
  results per sweep, against 50-200 s of training. Not worth moving.
- Backups: the card, out of work, races the CPU run with the most time
  left (fit `cancel`; the first copy to finish wins). Tested directly
  (`backups` test; 4 mutants caught). On the batch sweep 5 started, 1 won.
- **Open then, resolved below** ("The tail, resolved"): the size sweep
  still ended with CPU threads alone for ~45 s after the card ran out
  (246 s; 226 s in an earlier run), and no backup fired there.

### Every challenge through the runner (2026-11-25, owner: "Now run all our NN challenges through the setup to see how it works")

`zig build allchallenges -Doptimize=ReleaseFast && zig-out/bin/allchallenges [cpu]`
(experiments/allchallenges.zig): every challenge at a few levels, each with
the setting the guide recommends for its kind of data, 3 seeds, through
`challenges.runMany`. Mean (worst seed):

| challenge | setting | score | worst seed | s per run | on the card |
| --- | --- | ---: | ---: | ---: | ---: |
| spirals 3 arms | defaults (ReLU 64,64) | 0.9992 | 0.9992 | 3.4 | 3/3 |
| spirals 8 arms | defaults | 0.9967 | 0.9960 | 3.6 | 1/3 |
| maze 8 | fourier 3, 128x3, cosine | 1.0000 | 1.0000 | 10.4 | 0/3 |
| maze 16 | fourier 3, 128x3, cosine | 0.9991 | 0.9972 | 11.2 | 0/3 |
| galaxy 2 (error share) | fourier 3, 128x3, cosine | 0.0008 | 0.0009 | 17.1 | 0/3 |
| galaxy 8 (error share) | fourier 3, 128x3, cosine | 0.0168 | 0.0178 | 16.6 | 0/3 |
| noisy 3, 300 rows (error share) | sigmoid, ensemble 4 | 0.0522 | 0.0599 | 6.8 | 0/3 |
| smooth 20 (error share) | softplus, fourier 3, ensemble 4 | 0.0001 | 0.0001 | 3.1 | 3/3 |
| life 8x8, 16x16, 32x32 | blocks 8,8, batch 16 | every board right | | 3.8 / 15.2 / 3.4 | 0 / 0 / 3 |
| rules: square, plus, x, star r2, wind | blocks 8,8, batch 16 | every board right | | 0.9-1.0 | 3/3 each |

48 runs in 39.0 s wall (+0.4 s trials); CPU only 52.7 s. Every challenge is
solved or at its measured best by the guide's setting, with one fix:

- **Sigmoid with weight decay 1 collapses** (noisy 3: 0.65 of the variance;
  sigmoid alone 0.064, with ensemble 4 0.056; ReLU 0.124, ReLU with decay 1
  0.100). Each was measured alone; the guide had combined them. Decay pulls
  the weights to zero, and a sigmoid net with tiny weights answers ~0.5
  everywhere. The README guide now says sigmoid *with ensemble*, or decay
  *with ReLU*, never both. Lesson: options measured one at a time must be
  measured together before a guide recommends them together.
- **The idle card must keep looking for runs to race.** The first runs
  took 23.9 s, then 55.2 s: in the slow one three 32x32 Life seeds landed on
  CPU threads (47 s each) and the card, out of work at 19 s, looked once
  for a run worth racing, found none yet (their estimates said nearly
  done), and stopped. It now looks again every 50 ms while CPU runs go on:
  39.0 s, the card took those seeds (3.4 s each). The size sweep: 246 s →
  235.5 s, 7 backups, 6 won. Its remaining ~40 s tail is the widest block
  nets, the card's weak spot per network-row: next, faster wide-channel
  conv kernels.
- Run to run, placement differs (trials are 5 ms; plans follow them), so
  wall times move by tens of percent; results do not (a seed's result is
  the same wherever it runs, beyond card rounding).

**The tail, resolved** (owner: "Resolve"). Measured first: the last 40 s of
the size sweep were 3 seeds of one wide task (2 blocks of 32 on a 10x10
rule) on CPU threads, estimated at 21.5 s each, really 58 s; the card's
time for them, 35.7 s, was for all 3 together, compared with one run's
(short) time left, so it never raced them, and would have raced them one
by one. Four fixes, each tested and mutation-checked:

1. **Time left from progress, not the estimate.** `fit` reports steps done
   (`progress`); a CPU run's time left is elapsed x steps left / steps
   done, so a wrong estimate stops mattering once the run is under way.
2. **Grouped backups.** The card races a task's in-flight seeds (seeds that
   follow one another) as one population, as fast as one; each seed's race
   is decided alone (a seed whose CPU copy finishes first is the CPU's; the
   card is canceled only when every one has).
3. **Trials under full load.** CPU threads that finish their trials keep
   timing (results unused) until every trial is done, so the last, widest
   shapes are timed on a loaded machine like the real run.
4. **The card's time for k networks** is measured at 1 and at the full
   population and interpolated. Using the full population's time for one
   seed made racing look 3x dearer on wide nets: one run idled the card
   beside a 113 s CPU tail (286 s).

Size sweep, three runs each:

| | wall |
| --- | --- |
| before (one-at-a-time backups, estimates) | 235.5, 236.6, 286.0 s |
| **after** | **236.2, 225.4, 216.4 s** (11 backups in the last, all won) |
| every challenge (allchallenges), after | 25.3, 24.4 s (was 23.9-55.2 s) |

The card now trains for ~208 s of a 216-236 s sweep: it is the bottleneck,
so what is left of the tail is the card's own speed on wide blocks (next:
faster wide-channel conv kernels), not scheduling.

**Why the session's logs showed errors** (owner asked): (1) `failed
command` on passing test runs: the Vulkan loader's notes (a duplicate AMD
layer, the Steam overlay) reach zstrata's debug callback, which prints them
unless `report.progress` is off, and zneuro cannot reach that switch
(zstrata keeps `report` private). Fixed with the owner's yes (crossing
repos): zstrata c83f827 defaults `report.progress` to off in any test
build; zneuro pins it. Unit tests now print nothing but the summary (0
loader lines, 72/72). Then (owner: "We don't need useless errors. Resolve
the error in code or set it to ignore if we cannot"): the capability gate
prints only when a check fails (what it measured against what it needed),
and gained a check for the sigmoid-with-decay trap (12/12); `zig build run`
finds the validation layer like the tests; zstrata f27b016 drops the
loader's notes unless `gpu.show_loader_notes` is set (they are Steam layer
files and a registry key this sandbox account may not read, and a
duplicate AMD layer from an older driver: nothing a program can change),
and its missing-layer hint names VK_ADD_LAYER_PATH on Windows instead of a
Linux script. Measured silent: tests, gate, Debug and release runs, on the
CPU and the card. (2) Mutation
checks: failures on purpose. (3) Real
failures from my code or tests: overdue runs never backed up (bug, fixed),
two timing-dependent assertions (replaced by deterministic unit tests),
one unit test set up wrong. (4) A shell `tail` over several files in a
background job. (5) The noisy guide entry (wrong advice, fixed).

The tables themselves did not change: every conclusion above holds
(seeds now share a task's shuffle, so single seeds move: one block of 16
on Life went from 0.684 to 0.926 of boards over 3 seeds).

### The card's conv kernels, tiled (2026-11-25, owner: "Speed work stopped at the card's weak spot ... the next step was shared-memory tiling in the conv kernels")

Measured first. `Trainer.profileStep` (vk backend) puts a GPU timestamp
around every dispatch and returns the time per kernel kind;
`zig-out/bin/blockspeed profile` prints it for six block nets. Before
(ms per step):

| board | blocks | batch | forward | delta | gradient | loss | total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16 | 8,8 | 16 | 0.015 | 0.011 | 0.060 | 0.228 | 0.315 |
| 32x32 | 8,8 | 16 | 0.024 | 0.016 | 0.218 | 0.911 | 1.170 |
| 16x16 | 32,32,32 | 64 | 0.584 | 0.273 | 8.704 | 0.205 | 9.771 |
| 16x16 | 64,64 | 64 | 5.415 | 0.443 | 19.603 | 0.168 | 25.636 |

Two causes, neither the one expected:

1. **The loss kernel was one invocation per row**, looping over every
   softmax group, and a board has one per cell (1,024 on 32x32): at batch
   16, 16 invocations on the whole card. It was most of a small block
   net's step. Now one wave per row, a fixed stride of groups each, a
   fixed tree for the row's loss (deltas do not depend on the order).
2. **The gradient was one workgroup per weight**, re-reading every delta
   K·K·CIN times from memory (85-90% of a wide net's step). Now a tiled
   product (nn_conv_grad_w): 32 channels x 32 columns (window position x
   input channel, plus the bias) per workgroup, 32 (row, cell) values at a
   time through shared memory, 2 x 2 sums per invocation. The sum over
   (row, cell) is cut into slices kept apart, then added in slice order by
   nn_conv_grad_sum (a 64-invocation workgroup per weight, fixed tree).
   The slice count depends on the layer and the batch only, never on the
   population, so a population's networks keep the bits of lone runs. It
   is computed the same way in GLSL and Zig (`gradTiling` /
   `GradTiling`; the push block has no room), and a test fails if they
   disagree.

Then forward and delta were the largest, and got the same tiling (forward:
(row, cell) x channel over the window's columns; delta: (row, cell) x
input channel over window position x out channel). Forward's old
neighbouring invocations read weights K·K·CIN floats apart (7 ms of an 8 ms
step at 64 channels). Narrow layers keep the old per-output forward and
delta kernels (`*_narrow`): a 32-wide tile on 8 or 2 channels is mostly
idle and measured slower (16x16 8,8: 0.13 → 0.17 ms with tiles everywhere).
The tiled gradient won on every layer measured except the tiniest
(16x16 8,8 by 0.013 ms), so it runs everywhere. Rule: tiles from 16
channels (`wide_channels`; delta also needs K·K·COUT ≥ 16 columns).
Tried and dropped: fewer, longer slices (256 workgroups, 16 steps each)
were slower everywhere; 512/4 against 1024/2 equal within noise on wide
nets, slightly slower on small ones (1024/2 kept). The first slice sum
(one invocation adding S slices in turn) waited on memory and cost as
much as the product on small layers (0.207 ms on 32x32 8,8; now 0.012).

After (`blockspeed profile`; timestamps serialise dispatches, so these
totals are higher than real steps; use them for shares):

| board | blocks | batch | forward | delta | gradient (tiles + slices) | loss | total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16 | 8,8 | 16 | 0.014 | 0.011 | 0.031 + 0.006 | 0.012 | 0.075 |
| 32x32 | 8,8 | 16 | 0.024 | 0.015 | 0.071 + 0.011 | 0.043 | 0.166 |
| 16x16 | 32,32,32 | 64 | 0.255 | 0.272 | 0.307 + 0.035 | 0.012 | 0.882 |
| 16x16 | 64,64 | 64 | 0.423 | 0.485 | 0.537 + 0.043 | 0.012 | 1.502 |

Real steps, `zig-out/bin/blockspeed` (`placement.perStep`, ms; the old
table is in "Blocks on the card" above):

| board | blocks | batch | card before | card after | card vs 15 jobs at once, before → after |
| --- | --- | ---: | ---: | ---: | ---: |
| 8x8 | 16 | 64 | 0.086 | 0.024 | 0.99x → 3.53x |
| 16x16 | 16 | 64 | 0.273 | 0.042 | 1.27x → 8.09x |
| 32x32 | 16 | 64 | 0.950 | 0.158 | 1.45x → 8.61x |
| 32x32 | 16 | 8 | 0.744 | 0.059 | 0.23x → 2.89x |
| 32x32 | 16 | 256 | 1.659 | 0.426 | 3.34x → 14.36x |
| 16x16 | 16,16 | 64 | 0.913 | 0.208 | 1.05x → 5.00x |
| 16x16 | 32,32,32 | 64 | 8.378 | 0.515 | **0.58x → 9.43x** |
| 16x16 | 2 | 64 | 0.247 | 0.031 | 0.68x → 5.45x |
| 16x16 | 16 (5x5) | 64 | 0.310 | 0.044 | 1.54x → 10.87x |
| 64x64 | 16 | 64 | 5.096 | 0.501 | 1.09x → 11.23x |

The card now beats the whole CPU running 15 jobs at once on every block
net measured, small batches included. End to end: the block size sweep
216-236 s → **72.5 s** (149 of 180 runs on the card); every challenge
(allchallenges) 22-25 s → 21.9 s, now set by the CPU's dense runs (galaxy,
17 s each); Life 32x32 on the card 4.7 → 1.9 s per run.

Tests: a wide spec (9x11x3 grid, 33 channels = two channel tiles, a reach-2
star mask with 18 channels = 451 columns, batch 37 = many slices, a narrow
1x1 output on wide input) against the reference's gradient and 3 steps of
training with dropout; the same spec as a population, bit-identical to
lone runs; the masked-weights test (nonzero weights outside the mask) now
on the wide spec too and on the gradient itself (Adam's first step keeps
only a gradient's sign); softmax groups that leave outputs out and more
groups than a wave. Mutants: mask ignored in tiled forward / delta, the
Zig slice count off from the GLSL one, the last slice dropped, the bias
column zeroed, a delta shift mirrored, the loss tree's result misread, the
forward bias dropped: each caught. Two survive by design: always choosing
the tiled delta (both correct; a speed choice), and not zeroing the deltas
of outputs outside every group (fresh buffers read zero on this driver;
Vulkan does not promise it, so the zeroing stays).

Open: the dense (wall) kernels are still untiled (big walls ≤ 1.5x);
the walls now set allchallenges' wall time.

### Every score higher-is-better (2026-11-25, owner: "resolve why some of the challenges report errors instead of scores")

galaxy, noisy and smooth reported the error as a share of the variance
(lower is better) beside shares right (higher is better), so a table read
as if three challenges were failing. `Score.value` is now higher-is-better
for every kind: for the regressions the share of the variance explained
(R² = 1 − error share; 1 perfect, 0 the mean, below 0 worse than the mean);
`Score.unexplained` keeps the error share, and the capability gate's
ratio checks ("sigmoid under 0.7x ReLU's error") read it, so their
thresholds did not move. `zneuro challenge` prints both. matrix, gradients
and allchallenges now pick "best" and "worst" one way for every problem;
the matrix's 1% floor for a regression stays 1% of its error. The tables
above dated up to 2026-11-25 keep their error shares: explained = 1 − the
number shown.

### Speed x accuracy: settings combined, with a history (2026-11-25, owner: "map whats best so we have findings on what is best for the combination of speed x accuracy ... it should save so we can see a history of improvements or losses")

`zig build gradients -Doptimize=ReleaseFast && zig-out/bin/gradients combo`
(experiments/combo.zig): per kind of data a grid of its strongest settings
combined (130 settings x problems, 3 seeds, 390 runs, ~3.7 min), score
against seconds per run, and each problem's Pareto front. Times compare
because each problem runs on one device: dense problems on CPU threads
(the runner, all busy at once), boards on the card (a setting's seeds as
one population). Every run appends to `docs/history/gradients-combo.tsv`
(date, commit, dirty) and prints what moved since the last run of each
setting (score beyond twice the seeds' spread; time by over 20%) and each
problem's trend. `combo dry` (1 seed, 1/20 of the steps, 15 s) checks the
grid and saves nothing. Repeatability, measured: two runs of the same
code gave identical scores for every setting and times within ~10%.

**It found a bug first.** The first run had every CPU ensemble of 4 doing
worse than one network (smooth: 0.46 against 0.9996), with identical
scores at patience 20 and 50. Cause: `@min(32, rows)` has type u6 and
`@min(64, n)` u7, so the CPU's held-back scoring computed 4 x 32 tasks in
u7, which wrapped to 0 in ReleaseFast: every held-back loss read 0, and
early stopping kept step 100 (since 609b7f5; fixed in 5946866, tests now
run 3, 4 and 8 networks). That run's history was discarded.

The fronts (5946866). For each problem: the fastest setting that is
close to the best, and the best:

| problem | fast and near-best | best | the README guide's setting before |
| --- | --- | --- | --- |
| spirals 8 | fourier 3, 64x2: 0.9995 in 3.7 s | fourier 3, 64x2, patience 50: 0.9997 in 5.1 s | defaults: 0.9961 |
| maze 16 | fourier 3, 64x2, cosine: 0.9994 in 2.4 s | 128x4, cosine, patience 50: 1.0000 in 13.6 s | fourier 3, 128x3, cosine: 0.9991 in ~11 s |
| galaxy 8 | fourier 3, 128x3, cosine: 0.9832 in 18 s | 128x4, cosine, patience 50: 0.9859 in 25.7 s | fourier 3, 128x3, cosine (on the front) |
| noisy 3 | softplus, one net, depth 1: 0.9525 in 1.1 s (ReLU + decay 1: 0.945 in 0.44 s) | sigmoid, ensemble 4, depth 1: 0.9548 in 3.6 s | sigmoid, ensemble 4 (the best, 3x the time) |
| smooth 20 | ReLU, one net: 0.9991 in 2.1 s | softplus, fourier 3, ensemble 4: 0.9999 in 27 s | the best, 13x the time for error 0.0009 → 0.0001 |
| life 16 | blocks 4,4, batch 16 or 8,8, batch 64: every cell in 0.58 s | (same) | blocks 8,8, batch 16 |
| rule star r2 | blocks 8,8, batch 64: 0.9964 in 0.37 s | blocks 8,8, batch 16: 1.0000 in 0.48 s | blocks 8,8, batch 16 (the best) |

What this changes:

- **Fourier 3 helps sharp classes too** (spirals 8: 0.9961 → 0.9995 at the
  same time); the guide had it for fine detail only.
- **The guide's picture setting was 5x slower than needed on the maze**:
  64x2 with Fourier 3 and cosine matches 128x3.
- **Ensembles are the slowest way to the last digits**: on smooth and
  noisy they top the front, but cost 3-13x for small gains; one softplus
  net is near-best on both.
- **Batch for blocks at equal compute**: 16-64 won here, where the block
  size sweep (8x8 Life, 3 seeds) had 8 best. Both stand as measured; the
  history will show which holds as problems grow.
- Unchanged: smooth bends never help pictures; Fourier never helps few
  noisy rows; sigmoid with weight decay 1 collapses (−0.02 explained).

### Do patch shapes help? Shape against sharing, learning, more neurons (2026-11-25, owner: "prove that shaped cells actually help and we shouldnt just have like different nuerons on different weights"; "shapes are just a more convoluted version of that option that manually forgets a portion of data")

`zig build shapeproof -Doptimize=ReleaseFast && zig-out/bin/shapeproof`
(experiments/shapeproof.zig, 4,080 runs, 174 s): 17 grid rules on 10x10
boards (the 5 named ones and 12 random neighbourhoods of 3-8 cells in a
5x5 window, `challenges.randomRule`), 2 to 50 training boards, 5 seeds,
4,000 steps of 8 boards with nothing held back, 500 test boards. New
control: **locally connected** blocks (`Conv.shared = false`), the same
5x5 window with every cell its own weights. History:
docs/history/shapeproof.tsv.

Boards entirely right, mean over rules and seeds:

| network | 2 | 3 | 5 | 10 | 20 | 50 boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| patch, the rule's shape (known) | 0.445 | 0.510 | 0.592 | 0.738 | 0.812 | 0.801 |
| patch read off a trained 5x5 | 0.002 | 0.011 | 0.142 | 0.366 | 0.635 | 0.793 |
| square 5x5 | 0.002 | 0.010 | 0.105 | 0.262 | 0.485 | 0.788 |
| square 5x5 + weight decay 0.1 | 0.004 | 0.025 | 0.174 | 0.356 | 0.533 | 0.783 |
| square 5x5, 64 channels (4x) | 0.003 | 0.011 | 0.058 | 0.168 | 0.348 | 0.618 |
| square 3x3 (misses reach-2 cells) | 0.158 | 0.223 | 0.238 | 0.241 | 0.243 | 0.243 |
| locally connected 5x5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.002 |
| wall (dense 256) | 0.000 | 0.000 | 0.001 | 0.005 | 0.006 | 0.006 |

Paired (same rule, boards, seed; wins/ties/losses for the first, over all
board counts; sign test): shared against locally connected **267/243/0**
(p 8e-81); the rule's shape against the 5x5 366/127/17 (p 2e-86), but at
50 boards 27/41/17 (p 0.17, no difference); read-off against the 5x5
121/361/28 (p 6e-15, from 5 boards up); weight decay against plain
137/339/34 (p 7e-16); **4x the neurons against the 5x5 24/332/154** (p
2e-24, worse); read-off against 4x neurons 170/313/27.

What it shows:

1. **Sharing is the lever, not the shape.** One set of weights for every
   cell turns each board into 100 examples of the same rule; with every
   cell its own weights each cell sees only as many examples as there are
   boards, and nothing is learned (0.002 at 50 boards). Different neurons
   on different weights fails completely here.
2. **The shape is a prior, as the owner said: it trades data for
   knowledge.** Knowing the rule's shape is worth a lot when boards are few
   (2 boards: 0.45 against 0.002) and nothing at 50 (0.80 against 0.79).
   It is manual forgetting; it pays exactly while data is scarce.
3. **Learning what to ignore gets part of it without knowing the shape.**
   Read-off (train the 5x5, keep what its weights use, retrain) and weight
   decay both beat the plain 5x5 from 5 boards up; read-off most (10
   boards 0.37 against 0.26, 20 boards 0.64 against 0.49). Below 5 boards
   there is nothing to read off.
4. **More neurons is the wrong fix**: 4x the channels did worse at every
   count past 3 boards (more knobs, same data).
5. A window too small to see the rule caps out (3x3: 0.24 at every count).

Limits: one block layer, fixed training (4,000 steps), 10x10 boards; even
the known shape tops out at 0.80 at 50 boards (the star and several
random rules with 6-8 cells are not learned by any network at this
training length); read-off threshold 0.3 untuned. Next questions the
history can track: longer training, two blocks, read-off by L1 instead of
the 0.3 cut.

### Shapes against dropout, one challenge from 1 to 200 boards (2026-11-25, owner: "complex training challenges that range from low data to lots of data but the same challenge and type of data. So we can directly and definitely compare shapes vs dropout")

`zig-out/bin/shapeproof dropout` (5,355 runs, 542 s): the same 17 grid
rules on 10x10 boards, 1 to 200 training boards, 5 seeds, 12,000 steps of
8 boards (3x the shapes mode, so the most data reaches the top: the plain
5x5 solves 74 of 85 runs at 200 boards). History:
docs/history/shapeproof-dropout.tsv. Boards entirely right, mean:

| network | 1 | 3 | 5 | 10 | 20 | 50 | 100 | 200 boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| square 5x5 | 0.003 | 0.011 | 0.124 | 0.307 | 0.519 | 0.891 | 0.972 | 0.956 |
| + dropout 0.1 | 0.003 | 0.053 | 0.228 | 0.423 | 0.533 | 0.782 | 0.827 | 0.822 |
| + dropout 0.3 | 0.004 | 0.019 | 0.264 | 0.409 | 0.478 | 0.596 | 0.656 | 0.641 |
| + dropout 0.5 | 0.002 | 0.013 | 0.159 | 0.373 | 0.456 | 0.525 | 0.526 | 0.533 |
| the rule's shape | 0.225 | 0.528 | 0.592 | 0.772 | 0.876 | 0.883 | 0.893 | 0.902 |
| the read-off shape | 0.003 | 0.016 | 0.157 | 0.406 | 0.683 | 0.848 | 0.877 | 0.840 |
| the rule's shape + dropout 0.3 | 0.283 | 0.429 | 0.484 | 0.537 | 0.532 | 0.540 | 0.530 | 0.544 |

Paired over all counts (wins/ties/losses for the first): the rule's shape
against dropout 0.3 **482/271/12** (p 1e-125, ahead at every count);
dropout against none 159/482/124 (0.1), 117/469/179 (0.3), 83/477/205
(0.5): ahead from 3 to 20 boards, behind from 50 up (0.3 at 100 boards:
0/37/48); the shape with dropout against the shape alone 50/369/346;
the read-off shape against dropout 0.3 206/476/83 (dropout ahead at 5
boards, read-off from 20 up).

1. **Shapes and dropout are different tools, and the shape wins at every
   data size.** A shape removes inputs that do not matter, the same ones
   always; dropout removes random hidden units each step and keeps them
   all for prediction. With 1 board the shape solves 14 of 85 runs,
   dropout none.
2. **Dropout helps only in the scarce middle (3-20 boards) and costs
   precision with plenty of data**: past 50 boards every dropout rate
   plateaus below no dropout (0.3: 0.64 against 0.96 at 200 boards).
   Exact whole boards need every cell right; the noise dropout trains
   with keeps it short of that at this training length.
3. **Together they are worse than the shape alone** (except at 1 board).
4. **Open: with lots of data the known shape loses on some rules.** At
   200 boards the plain 5x5 is ahead on random rules 0, 4 and 10 (0.998
   against 0.52, 0.79 against 0.53, 1.00 against 0.66) and behind on 3 and
   6. The masked network seems to get stuck where the full square's extra
   weights let training find a way; not tested yet (more seeds, more
   steps, a different start).

### The findings applied to every challenge (2026-11-25, owner: "Apply findings to the current challenges. Measure the speed x accuracy gradient and compare to previous")

`zig-out/bin/allchallenges` now runs three settings per challenge, each
as its own pass (history: docs/history/allchallenges.tsv): **before**
(the old guide), **fast** (the fastest setting whose error is near the
best's, where it runs) and **best** (the most accurate measured).

| | before | fast | best |
| --- | --- | --- | --- |
| wall time, all 48 runs | 23.0 s | **18.1 s** | 25.3 s |
| maze 16 | 0.9991 in 11.8 s | 0.9997 in 4.9 s | 1.0000 in 14.2 s |
| galaxy 8 | 0.9832 | 0.9832 (same setting) | 0.9859 in 24.1 s |
| noisy 3 | 0.9478 in 7.0 s | 0.9525 in 1.1 s | 0.9548 in 3.5 s |
| spirals 8 | 0.9961 | 0.9997 | 0.9997 |
| smooth 20, boards | 0.9999 / every board | same | same |

Fast is at least as accurate as before on every challenge (spirals 3:
-0.0001) in 21% less wall time; best is at least as accurate as before on
every challenge for 10% more.

The first fast picks (77683b0) were partly wrong, and the table showed
it: galaxy 8 with 64x2 lost to 0.923 (4.6x the error); 4,4 blocks lost
the x and star rules (0.99 and 0.94, worst seed 0.85; the combo map had
tested them only on Life and the star at small data); smooth with one
ReLU net was not faster, because the card trains the ensemble as one
population (the combo map timed it on CPU threads). Lessons: a fast pick
needs an accuracy tolerance, and times from the CPU-only map do not carry
over to runs placed on the card. Per-run times of identical settings
still move with placement (life 16x16: 0.8 s on the card, 15.5 s on a CPU
thread), so per-row "x faster" for small runs is placement, not setting;
the pass's wall time is the measure.

`gradients combo` rerun on 77683b0 against 5946866: **130 settings, no
score moved**, 1 faster and 1 slower (noise): today's library changes
(tiled kernels, the ensemble fix, locally connected blocks, the placement
key) changed no accuracy.

### Challenges with exact answers, checked on every input (2026-11-25, owner: "various challenges that can be doublechecked to prove correctness. Stuff thats not just a shape or math"; chose all four kinds)

src/checkable.zig, five new challenge kinds. Each has an exact oracle,
tested against a second oracle written a different way, and where the
space allows the test rows are every possible input, so a full score is a
proof on that domain:

| kind | question | test rows | oracle, and its check |
| --- | --- | --- | --- |
| tictactoe 0 / 1 | who wins with perfect play / a best move (any optimal one) | all 5,478 / 4,520 positions | memoised minimax; plain search on every position, and the known counts (958 finished: 626 X, 316 O, 16 drawn) |
| brackets L | is a string of L brackets balanced | all 2^L strings | depth counter; a stack, and the Catalan numbers up to length 16 |
| connect N / 100+N | are two marked cells joined / how many open regions | 5,000 drawn boards | breadth-first search, flood fill; union-find |
| parity N | is the number of ones odd | all 2^N | popcount; folding by xor |
| sorting K | each of K numbers' rank | every one of the K! orderings | counting smaller values; a sort |

Scores are balanced over the true classes (always answering "unbalanced"
scores 0.5 on brackets, not 0.98); tic-tac-toe moves count any optimal
move; sorting counts items and whole lists. Mutants (7: a wrong win line,
a bracket counter that allows negative depth, parity on the wrong bit,
ranks counting ties, a diagonal step in the search, plain instead of
balanced scoring, every move optimal) all caught.

First measurements (`zneuro challenge`, CPU, one seed):

| challenge | plain 64,64 | the earlier findings applied | |
| --- | ---: | ---: | --- |
| brackets 12 (3,000 drawn) | **1.0000 of every string** | | proven for length 12; a gate check |
| tictactoe 0 (3,000 drawn) | 0.923 of positions | 0.930 (128x3, patience 50) | |
| tictactoe 1 | 0.952 | 0.960 (128x3) | |
| sorting 6 | 0.908 of lists | 0.958 (128x3) | |
| parity 12 (3,000 drawn) | 0.898 | 0.848 (128x3: worse) | the classic hard one |
| connect 8 | 0.698 | **0.932** (blocks 16x4, then 64) | global: needs stacked shared blocks |
| connect 108 (regions) | 0.326 balanced | **0.917** (blocks 16x4, then 64) | |

Next: put them through `gradients combo`-style sweeps and the
allchallenges passes, and find what solves parity, tic-tac-toe and
connect exactly.

### Speed x accuracy on the checkable challenges (2026-11-25, owner: "Lets do the speed x accuracy and settings to see it we can get more findings")

`gradients combo` with five new families (bd26a00; 690 runs, the card's
populations on their own thread beside the CPU pass: 160 s of card, 417
s of CPU). Fronts, the fast end and the best (3 seeds, mean (worst)):

| problem | fast | best | what decides it |
| --- | --- | --- | --- |
| tictactoe winner (3,000 of 5,478) | 64x2: 0.918 in 0.5 s | 256x3, ensemble 4: 0.942 (0.942) in 34 s | size and an ensemble, slowly |
| tictactoe move | 64x2: 0.966 in 0.4 s | 64x2, ensemble 4: **0.982** in 2.1 s | an ensemble (4 votes on a move) |
| brackets 16 (3,000 of 65,536) | 64x2 ReLU: 0.9915 in 0.4 s | 128x3 **tanh**: 0.9969 in 2.8 s | tanh |
| parity 12 (3,000 of 4,096) | 64x2 ReLU: 0.912 | 64x2 **tanh, lr 0.01: 0.9997** (0.9995) in 5.5 s | **tanh: ReLU stays at 0.91-0.94** |
| parity 16 (3,000 of 65,536) | ReLU: 0.50 (chance, every size) | 256x2 tanh: 0.914 (worst 0.840) | tanh, width; still open |
| sorting 6 | 64x2: 0.9854 in 5.6 s | 256x3, patience 50, batch 256: 0.9974 in 134 s | batch 256 (64x2: 0.9854 → 0.9926 at 4x the time) |
| connect 8 | blocks 16x2: 0.862 in 1.6 s | blocks 16x6 + dense 64, batch 16: 0.941 in 3.9 s | depth of blocks, a dense head, batch 16 |
| regions 8 | blocks 16x2: 0.592 | blocks **32x4 + dense 64**, batch 16: 0.942 in 5.1 s | the dense head (16x2: 0.59 → 0.80 with it), width |

New findings:

1. **Counting logic wants tanh, not ReLU.** Parity and brackets are
   counts (odd or even; never below zero, zero at the end); with ReLU,
   parity 16 never leaves chance at any size here, and parity 12 stops at
   0.94; tanh solves parity 12 (0.9997) and lifts parity 16 to 0.91. The
   guide's "ReLU for sharp classes" holds for pictures, not for counting.
2. **Games gain most from an ensemble**: 4 networks voting on a move
   0.966 → 0.982 for 4x the time; bigger single networks gain less.
3. **Global grid questions need depth and a dense head on the blocks**:
   blocks answer locally, so the question "how many regions" needs
   something that sees the whole board (no head: 0.59; head: 0.80; wider
   blocks with a head: 0.94). Batch 16 beats 64 at equal compute again.
4. **Sorting rewards big batches** (smoother gradients for a 36-way
   output), at 4x the time.
5. Nothing reached every input right except brackets 12 (earlier) and
   parity 12 nearly (0.9995 worst seed): tic-tac-toe, parity 16 and the
   graph questions remain open for exact solutions.

History check: the 130 earlier settings kept every score; 17 card-trained
board settings got 30-60% slower because the card now runs beside the
CPU pass (its host work competes), a change of method, not of the code.

### Self-play rounds on tic-tac-toe (2026-11-25/26, owner: "self play or self recursive replays, like 10 rounds (or however many get it to a ceiling)"; then "Not just one stat but 2. Optimal x Win rate")

`zig-out/bin/selfplay` (experiments/selfplay.zig): a value network (128x3)
trained only on game results, 500 self-play games a round (20% random
moves), labels = the final result (lambda 1), a replay window of rounds,
training from the current weights. After each round the oracle grades
every position and a perfect player plays it. Histories:
docs/history/selfplay.tsv (one stat), selfplay-two.tsv (two).

One stat (stop when the share of optimal moves stops rising):

| window | rounds | optimal | winner named | losses to perfect, as O (of 200) |
| --- | ---: | ---: | ---: | --- |
| 1 round | 24 | 0.898 | 0.69 | 120-185 |
| **10 rounds** | 33 | **0.979** | **0.86** | 3-23 at the end |
| 40 (all) | 40 | 0.969 | 0.84 | 70-120 |

Self-play reached the supervised result (0.982 from 3,000 oracle-labelled
positions) from game results alone; 10 rounds of replay beat 1 (forgets)
and all (old bad games), as zweave found.

Two stats (owner's idea): **optimal** (the oracle) x **win rate** against
a random player (win 1, draw 1/2, 200 games each side), the product
deciding the stop and, optionally, a ratchet that undoes a round whose
product falls:

| run | rounds | optimal | win rate | product | losses as O |
| --- | ---: | ---: | ---: | ---: | --- |
| two stats | 42 | **0.984** | **0.978** | **0.960** | 28 |
| two stats + ratchet | 19 | 0.952 | 0.951 | 0.885 | 118+ |

1. **The second number kept training going where the first had
   plateaued** (42 rounds against 33; optimal 0.979 → 0.984), because win
   rate kept rising while optimal stalled.
2. **The win rate passed a perfect player's** (0.978 against 0.937 for one
   that picks any optimal move): an optimal move is not the move most
   likely to beat a weak player, and the network learned the difference.
   The two numbers measure different things; the front over rounds shows
   the trade (round 36: optimal 0.984, win 0.976; round 40: 0.978, 0.978).
3. **The ratchet hurt** (one seed; see finding 5). Each number is measured on a few hundred games
   (about +-0.02), so a round that is really better can measure worse and
   be undone; progress needs to pass through those dips. A ratchet needs a
   margin past the measuring noise, or many more grading games.
4. Still not solved: no round got through 200 games as O without a loss.

**Three seeds (2026-11-29).** The runs above were one seed (games from
7, weights from 1); `selfplay` now runs `seeds` of them (default 3; seed
0 reproduces the rows above exactly). Best product per seed:

| run | seed 0 | seed 1 | seed 2 | mean | median |
| --- | ---: | ---: | ---: | ---: | ---: |
| two stats | 0.960 (42 rounds) | 0.915 (23) | 0.941 (29) | 0.939 | 0.941 |
| two stats + ratchet | 0.885 (19) | **0.952** (54) | 0.937 (27) | 0.925 | 0.937 |

5. **Finding 3 was one seed.** Over three, the ranges overlap (0.915-0.960
   against 0.885-0.952); the ratchet is not shown to hurt, nor to help.
   The seed moves the best product by up to 0.07, more than the ratchet
   did. And the one run that stopped losing to a perfect player (round 48,
   200 games each side) was a ratchet run (seed 1), so finding 4 holds for
   five of the six runs.

### Seeing it, and 3D volumes (2026-11-30, owner: "Do we have a visual page to show what its doing? ... experimenting on patches and 3d shapes?"; accepted the phases, V1 first)

| # | What | Done when | Status |
| --- | --- | --- | --- |
| V1 | Patch page: `zig build patchview && zig-out/bin/patchview` writes docs/view/patches.json; docs/view/patches.html shows it (published as an artifact with the json beside it) | the read-off shapes on the page match the "Patch shapes on a flat board" table | done 2026-11-30 |
| D1 | 3D blocks: grids with depth, masks past 64 bits, named 3D shapes (cube, 3D plus, corners, star, ball, slab, column); reference + CPU | finite differences pass; CPU equals reference; 8x8x8 speed measured | done 2026-11-30 |
| D2a | 3D rules as a challenge (kind `volume`): 3D Life B5/S45 over the 26 cube neighbours, and rules over faces (6), edges (12), corners (8); any d x h x w stack | oracle tests (a lone cell dies, exact birth counts, dead past every face); a 3x3x3 block learns 3D Life | done 2026-11-30 |
| D2b | (done 2026-11-30, findings below) Does the shape of the stack matter? (owner 2026-11-30: "Im curious if stacking boards in different 3d shapes (start with cubes) makes any difference"; chose "both, data first") 3D Life, the same window (3x3x3 cube), stacks: cubes 4, 6, 8, then 512-cell boxes 8x8x8, 4x8x16, 16x8x4, 2x16x16; the same training cells for every stack; seeds; then cubes trained small, played big | scores and times per stack with spread; a stated answer: does shape matter, and why | done 2026-11-30 |
| D2c | (done 2026-11-30, findings below) Which window learns which rule (the planned D2): cube, faces, edges, corners, ball, slab, column against the 4 rules; read the shape off a trained 5x5x5 | every rule learned by a covering shape; read-off shapes match the rules | done 2026-11-30 |
| D2d | Left out when D2 was split into a/b/c (found 2026-11-30; owner: "finish the d2"): the last 3 boards of a flat game stacked as depth, rules that depend on the past (challenge kind `history`: plain Life on the current board, Life with memory, Life over space and time); time as depth (cube, current board only, current board + the cell's own past) against the same boards as 3 channels of one flat board | windows that see the past learn the rules that need it, the others do not; time as depth compared with time as channels in score and in time | done 2026-11-30 (findings below) |
| V2 | 3D on the page: rotatable volumes, the learned patch slice by slice | a trained cube's read-off shape is the rule's | done 2026-11-30: docs/view/volumes.html, a rotatable 5x5x5 (connections per pattern, the learned 5x5x5 per rule) and the slices |
| H1 | A hub (owner 2026-11-30: "one cell in the middle connected to every other cell, then all the other cells in small cubes"; "Lets do the hub"): each block also reads the average of every cell of the layer below (per channel), broadcast to every cell; reference + CPU | finite differences pass; CPU equals reference; a hub alone gives every cell the grid's average | done 2026-11-30 (findings below) |
| H2 | Rules that need the whole volume (3D Life with births only under 20% alive; survivors die over 30% alive; flip when the total is odd) against local cube, cube + hub, two blocks + hubs, a wall | the hub learns what the cube cannot; on purely local 3D Life the hub costs nothing | done 2026-11-30 (findings below) |
| D3 | 3D blocks on the card (owner 2026-11-30: "Lets move on to D3. We can experiment on hubs and shapes later") | card equals CPU; speed measured | done 2026-11-30 (findings below) |
| D3a | Volumes, solid windows and masks past 64 bits on the card: conv geometry 8 -> 16 values per layer (D, KD, mask words 2-3, hub fields); every conv shader walks (kz, ky, kx) windows over (z, y, x) cells | the card's gradient and training equal the reference's on volume specs; flat card specs unchanged and their speed too | done; flat speed 1-6% behind on most rows, 8% on deep stacks (below) |
| D3b | Hubs on the card: a kernel for the per-row average (kept for the backward pass) and one for the hub's gradient; the hub as extra columns of each weight row in the existing kernels | the card equals the reference on hub specs | done |
| D3c | Speed: blockspeed volume gains a card column; volwindow / volhub through the runner with the card | card vs CPU measured on 8x8x8 and 16x16x16 | done |

V1 findings (one seed, 50 training boards, 4,000 steps, 500 test boards,
the 5 named rules and shapeproof's first 12 random ones):

- The read-off shape had every needed cell for all 17 rules. 14 were exact
  (wind's counted as exact: it drops the cell itself, which rule 110 never
  reads); star +1 cell, random 8 +3, random 11 +1. The named rules match
  the earlier table exactly (194 / 130 / 130 / 98 weights used).
- Retrained on an exactly right shape, 4 random rules scored lower than the
  plain 5x5 they were read from (random 0: 0.30 against 0.93; random 4,
  6, 9 too). The shape is not the problem; training on it got stuck. This
  is the open item "why the known shape gets stuck on some rules" (one
  seed here; shapeproof's 5 seeds showed the same ceiling).

D2a/D2b (2026-11-30): challenge kind `volume` (src/volumes.zig): 3D Life
B5/S45 over 26 neighbours, and B2/S12 faces, B3/S23 edges, B3/S23 corners;
any d x h x w stack (`Challenge.vol`, CLI `zneuro challenge volume L
--grid DxHxWx1`). One 3x3x3 block of 16 learns 3D Life on 8x8x8 exactly
(every cell of 5,000 test volumes) from 180 volumes in 5.8 s.

`zig build volshape && zig-out/bin/volshape [focus | transfer]`
(experiments/volshape.zig, history docs/history/volshape.tsv): 3D Life,
one 3x3x3 block, 3,000 steps, ~4,096 cells per step, the same training
cells for every stack, each run its own data and start. Share of test
cells right (all dead scores 0.85-0.87 on volumes, 0.91 on one board):

| stack | 2,048 cells (20 runs, 95% interval) | 3,072 cells | 4,096 (5 runs) | 16,384 |
| --- | ---: | ---: | ---: | ---: |
| cube 4x4x4 | 0.952 [0.939, 0.964] | 0.990 [0.985, 0.994] | 0.9995 | 1.0000 |
| cube 8x8x8 | 0.949 [0.926, 0.971] | 0.990 [0.984, 0.996] | 0.9993 | 1.0000 |
| box 4x8x16 | 0.950 [0.926, 0.974] | 0.986 [0.976, 0.995] | 0.9995 | 1.0000 |
| sheet 2x16x16 | 0.913 [0.869, 0.958] | 0.978 [0.963, 0.992] | 0.9992 | 1.0000 |
| one board 1x16x32 | 0.973 [0.963, 0.984] | 0.983 [0.975, 0.992] | 0.9944 | 1.0000 |

Below 2,048 cells every stack scores under "all dead" (it has not learned
the rule). The same box on its side (16x8x4, 16x16x2) matched its
upright twin in the full sweep.

Trained on one stack (4,096 cells), played unchanged on others: cells
right / volumes entirely right, 3 runs:

| trained on | 4x4x4 | 8x8x8 | 16x16x16 | 4x8x16 |
| --- | ---: | ---: | ---: | ---: |
| 4x4x4 | 0.9996 / 0.974 | 0.9995 / 0.833 | 0.9994 / 0.458 | 0.9994 / 0.797 |
| 8x8x8 | 0.9998 / 0.986 | 0.9998 / 0.938 | 0.9998 / 0.750 | 0.9998 / 0.896 |
| 2x16x16 | 0.9970 / 0.857 | 0.9951 / 0.531 | 0.9940 / 0.333 | 0.9965 / 0.594 |
| 1x16x32 | 0.824 / 0.143 | 0.829 / 0.031 | 0.792 / 0.000 | 0.827 / 0.031 |

Answer to the owner's question:
- The outer shape does not matter. Cubes of 4 and 8, a 4x8x16 box, the
  same box turned on its side: equal within the intervals at every budget.
  What counts is the training cells, not how they are boxed.
- What does matter is whether training shows cells with neighbours on
  every side. A 2-deep sheet has none (every cell touches the top or the
  bottom): it learns a little slower (0.913 against ~0.95 at 2,048 cells,
  intervals just overlapping) and carries over worse (8x8x8 volumes
  entirely right 0.53 against 0.94). A single board never shows a layer
  above or below at all: it scores well on boards (a different, easier
  problem: 8 neighbours) and plays real volumes below "all dead"; its
  weights for the other layers never moved from their start.
- Small cubes carry the rule to big ones: trained on 4x4x4 (only 8 of 64
  cells have every neighbour), played on 16x16x16: 0.9994 of cells right.
  8x8x8 training (216 of 512 such cells) carries over better (whole
  16x16x16 volumes 0.75 against 0.46).

D2d (2026-11-30): challenge kind `history` (src/timestack.zig): the next
board from the last three; `Challenge.channels` hands them over as a
volume 3 deep (the answer read on the middle layer, the other layers'
outputs outside every loss group) or as 3 channels of one flat board.
`zig build timestack && zig-out/bin/timestack` (history
docs/history/timestack.tsv, page data docs/view/timestack.json): 10x10
boards, 5 runs on the same boards; share of the next board's cells right
(boards entirely right), * = the reading holds the rule's cells:

| rule (dead everywhere) | depth, cube | depth, now only | depth, now + own past | channels, flat 3x3 |
| --- | ---: | ---: | ---: | ---: |
| 200 histories: plain Life (0.747) | 1.0000* | 1.0000* | 1.0000* | 1.0000* |
| Life with memory (0.807) | 1.0000* | 0.941 (0.04) | 1.0000* | 1.0000* |
| Life over space and time (0.844) | 1.0000* | 0.847 (0) | 0.846 (0) | 1.0000* |
| 20 histories: plain Life | 0.9999* | 0.9994* | 1.0000* | 0.9989* |
| Life with memory | 0.9997* | 0.942 | 0.9999* | 0.9975* |
| Life over space and time | 0.9959* | 0.836 | 0.823 | 0.9938* |

- The past is learned only by a reading that holds it: all or nothing
  again ("now only" gets the Life part of the memory rule, 0.94, and
  almost no board entirely right).
- Time as depth and time as channels reach the same accuracy (1.0000 with
  200 histories; with 20 depth is ahead by less than the spread, sd
  0.004-0.009).
- Channels are cheaper: 0.96 against 3.13 ms a step on one CPU thread
  (3.2x), 0.039 against 0.064 ms on the card (1.6x), the same 482 weights.
  As depth the network computes all three layers to use one. For a fixed,
  short history channels are the better reading; depth is for answers on
  every layer or volumes deeper than the window.

D3 (2026-11-30): the card trains every block but locally connected ones
(`vk_trainer.Trainer.supports`). shaders/nn_common.glsl: ConvInfo of 16
values (H, W, CIN, COUT, K, mask words 0-1, masked, D, KD, mask words 2-3,
HUB, HUB_OFF), helpers convIn / convOut (3D cells and windows, with a flat
fast path), convInput (window columns, then the hub's), convRow,
convColumnOn. New kernels nn_conv_hub_mean (per row and channel, before a
hub layer's forward) and nn_conv_hub_grad (before its deltas); the hub's
average and gradient sit in extra slots at the end of every acts / deltas
row (`cardWidth`), so scoring (evalLoss) needed nothing new. Checks: the
card's gradient and training equal the reference's on a narrow volume
(cube, then faces + hub), a wide one (reach-2 ball, mask bits past 64,
then a 1x1 of 17 with a hub: the tiled kernels) and a flat hub; masked
weights stay zero with nonzero values loaded. Three deliberate shader
breaks (depth offset in convOut, the hub's share in each delta kernel)
were each caught. End to end: `zneuro challenge volume 4 --block-hub`,
CPU 0.9918 / card 0.9917 of cells right, 3.83 s against 0.42 s.

Speed, `blockspeed volume` (batch 64, one block of 16, 3 runs, spread
1-2%; ms per step):

| grid, window | 1 thread | pool (15) | card | card vs pool |
| --- | ---: | ---: | ---: | ---: |
| flat 16x32, 3x3 | 6.4 | 1.6-2.0 | 0.123 | 13-16x |
| 8x8x8, 3x3x3 cube | 9.3 | 2.43 | 0.139 | 17.5x |
| 8x8x8, ball reach 2 | 22.3 | 6.5-7.3 | 0.357 | 18-20x |
| 8x8x8, cube, blocks 16,16 | 38.8 | 12.6-14.3 | 1.40 | 9-10x |
| 16x16x16, cube | 77.4 | 20.0-23.5 | 0.93 | 22-25x |
| 8x8x8, cube + hub | 9.7 | 2.55 | 0.189 | 13.5x |
| 8x8x8, cube + hub, 16,16 | 40.4 | 12.8-14.3 | 1.95 | 6.5-7.3x |

- volhub through the runner with the card: 114 s -> 66 s, the same
  results to the 4th decimal.
- The hub costs 35-40% on the card (0.139 -> 0.189 ms): its two kernels
  give each (row, channel) one invocation that walks every cell; a
  parallel sum would cut that. Open.
- Flat card speed (blockspeed, 4cb7f21 against D3, 2 runs each): the
  general 3D index arithmetic first cost 12-25%; a flat fast path in
  convIn / convOut (uniform per layer, no divergence) brought most rows
  within 1-6% (32x32: 0.229 against 0.226 ms; 64x64: 0.82 against 0.81).
  Left: 16x16 blocks 32,32,32 0.947 against 0.879 ms (+8%); `blockspeed
  profile` puts it in the delta kernel (+8%), forward +2.5%, gradient +4%
  (whole step +4%). Not chased further (stop rule); a guess, not
  measured: the larger ConvInfo raising register pressure in the tiled
  kernels.

H1/H2 (2026-11-30): `spec.Conv.hub`: each block's row of weights per
output channel is the window's then the hub's, W[c_out][window, then
hub][c_in] (`Conv.row`); the hub's input is the average of every cell of
the grid below, its gradient spread evenly back. Hub off: layout and
speed unchanged (blockspeed rows within 1-2% of D1). Model file version 7,
`Recipe.block_hub`, `--block-hub`; the card refuses hubs. Checks: finite
differences (flat, volume, stacked, dropout, softmax per cell, unshared),
CPU equals reference, fast equals plain, a hub-only 1x1 gives every cell
the grid's average and spreads its gradient evenly; a deliberate break
(average over one cell too few) was caught by that test and the
gradient check.

`zig build volhub && zig-out/bin/volhub` (history docs/history/volhub.tsv,
page data docs/view/hub.json): 8x8x8, 5 runs, the same data for every
network; share of test cells right (whole volumes right):

| rule (dead everywhere) | cube | cube + hub | two blocks + hubs | wall (dense 256) |
| --- | ---: | ---: | ---: | ---: |
| 32 volumes: 3D Life (0.871) | 1.0000 (1.00) | 1.0000 (1.00) | 0.9993 (0.74) | 0.868 (0) |
| births only under 20% alive (0.923) | 0.9774 (0.08) | 0.9949 (0.78) | 0.9858 (0.10) | 0.924 (0.01) |
| survivors die over 30% alive (0.901) | 0.9733 (0.07) | 0.9954 (0.79) | 0.9868 (0.22) | 0.900 (0.01) |
| flip when the total is odd (0.513) | 0.488 | 0.485 | 0.494 | 0.502 |
| 128 volumes: births under 20% | 0.9810 (0.50) | 0.9944 (0.89) | 0.9946 (0.51) | 0.924 |
| survivors die over 30% | 0.9749 (0.09) | 0.9965 (0.83) | 0.9961 (0.64) | 0.901 |

(sd over runs 0.002-0.004 on the crowding rules.)

- The hub does what the owner expected: on rules with a whole-volume term
  it cuts wrong cells about 5x (22.6 -> 5.1 and 26.7 -> 4.6 per 1,000 at
  32 volumes) and most volumes become entirely right; on plain 3D Life it
  costs nothing. The cube alone does better than "all dead" because its
  27 cells give a rough guess of how full the volume is.
- A hub carries an average: how full, not which cells or whether the
  count is odd. On the odd-total rule every network, the wall included,
  stays at chance.
- A second hubbed block did not beat one hub (it trains slower).
- The wall learns none of these rules (no sharing, 400k weights).
- Open: the remaining hub errors sit near the 20% / 30% thresholds (a
  sharp step on the average); not investigated.

D2c (2026-11-30; owner: "Its not how we stack the data, its how the cells
connect to read it right? So stacking them just allows us to undertand a
3d reading shape"): `zig build volwindow && zig-out/bin/volwindow`
(experiments/volwindow.zig; history docs/history/volwindow.tsv; page data
docs/view/volumes.json for docs/view/volumes.html). Four rules on 8x8x8
against seven windows, 5 runs, every window of a run on the same data;
share of test cells right (* covers the rule):

| rule (all dead) | cube 3x3x3 | faces | edges | corners | slab | column | cube 5x5x5 | read-off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 volumes: 3D Life (0.871) | 1.0000* | 0.872 | 0.870 | 0.872 | 0.872 | 0.872 | 0.998* | 0.999 |
| faces (0.680) | 1.0000* | 1.0000* | 0.718 | 0.719 | 0.770 | 0.736 | 1.0000* | 1.0000 |
| edges (0.780) | 1.0000* | 0.783 | 1.0000* | 0.782 | 0.785 | 0.783 | 1.0000* | 1.0000 |
| corners (0.827) | 1.0000* | 0.825 | 0.822 | 0.998* | 0.824 | 0.825 | 0.998* | 1.0000 |
| 4 volumes: 3D Life (0.872) | 0.923* | 0.858 | 0.835 | 0.851 | 0.851 | 0.871 | 0.767* | 0.766 |
| faces (0.685) | 0.988* | 0.9995* | 0.671 | 0.693 | 0.754 | 0.724 | 0.680* | 0.680 |
| edges (0.783) | 0.940* | 0.754 | 0.9935* | 0.745 | 0.752 | 0.772 | 0.683* | 0.684 |
| corners (0.831) | 0.876* | 0.817 | 0.793 | 0.987* | 0.806 | 0.825 | 0.804* | 0.805 |

- All or nothing, as on flat boards: with 32 volumes every covering
  window learns its rule (>= 0.998); every window missing one kind of
  neighbour stays at "all dead" (slab, which sees the face neighbours
  in its own layer, closes 28% of the gap on the faces rule, no more).
- Little data rewards the exact shape: with 4 volumes faces 0.9995 against
  the cube's 0.988, edges 0.9935 against 0.940, corners 0.987 against
  0.876; the 5x5x5 (16 x 125 weights) learns nothing.
- The 5x5x5 reads the shape itself, given data: kept cells (>= 0.3 of the
  largest) were exactly the rule's for faces 5 of 5 runs, corners 4 of 5,
  edges 2 of 5 (the rest 4 cells extra on average); never a missed cell.
  3D Life kept its 27 and about 49 more (outer cells stay above the cut
  when all 26 neighbours count). With 4 volumes it keeps the whole window:
  nothing to read yet. Retrained on the kept shape: 0.999-1.000.
- The owner's reading is right: stacking only decides which cells are
  neighbours; the window has to match the neighbourhood the rule reads,
  and training has to show cells whose neighbours exist on every side.

D1 (2026-11-30): `spec.Grid.d` (depth, default 1), `spec.Conv.kd` (window
depth, default 1), window position p = (kz·k + ky)·k + kx, masks are
`spec.Mask` (u128: up to 11x11 flat or 5x5x5 solid), named 3D shapes in
`spec.Solid` (cube, faces, edges, corners, star, ball, slab, column; the
cell itself always in). With d = kd = 1 the layout is the old one byte for
byte: patchview's scores, weights and read-off shapes came out identical.
Model file version 6 (5 and older still load, flat). `Recipe.block_solid`,
`zneuro train --grid DxHxWxC --block-solid NAME`. The card refuses
volumes and solid windows (`vk_trainer.Trainer.supports`; placement then
counts the card as unable). Checks: finite differences on volumes (cube,
ball past mask bit 64, flat window on a volume, softmax per cell, dropout,
locally connected corners); the CPU equals the reference on two volume
stacks; fast path equals plain loops on volumes; counting tests in 3D
(a 3x3x3 of ones, a column, a reach-2 ball counting 33 at the centre and
11 at a corner). Two deliberate breaks (window off-centre in depth only;
mask bits past 64 ignored) were each caught by a counting test and by
nothing else: gradient and backend checks test consistency, not meaning.

Speed, `blockspeed volume` (CPU, batch 64, one block of 16 then a 1x1
answer per cell, 3 runs, spread under 3% except where noted):

| grid, window | window (seen) | 1 thread ms | pool ms |
| --- | ---: | ---: | ---: |
| flat 16x32, 3x3 (512 cells) | 9 | 6.41-6.48 | 1.62-1.92 |
| 8x8x8, flat 3x3 on each layer | 9 | 6.49-6.57 | 1.65-1.82 |
| 8x8x8, faces | 27 (7) | 9.82-9.95 | 2.58-2.70 |
| 8x8x8, 3x3x3 cube | 27 | 9.24-9.39 | 2.44-2.46 |
| 8x8x8, ball reach 2 | 125 (33) | 22.4-22.6 | 6.4-7.6 |
| 8x8x8, cube, blocks 16,16 | 27 | 34.1-39.2 | 13.6-14.5 |
| 16x16x16, 3x3x3 cube | 27 | 77.0-77.7 | 20.7-21.2 |

- A volume costs what a flat board of the same cells costs (flat 3x3 on
  8x8x8 = 16x32 flat); depth itself is free.
- A 3x3x3 cube is only 1.45x a flat 3x3 for 3x the window: with one input
  channel the per-cell work (gather, softmax) dominates, not the dots.
- A masked window costs its whole window (faces as much as the cube,
  slightly more: the mask is checked per position). Gathering only seen
  positions would make faces and the ball cheaper; not done (one input
  channel: small gain until channels grow).
- Time grows with cells: 16x16x16 is 8.3x 8x8x8 for 8x the cells.

Flat speed after the change (blockspeed, old c45bf8f against new, runs
interleaved, 2-7 runs each): first rewrite 5-11% slower on one thread
(coordinates per window position); hoisting the depth and row sums cut
that to 2-5%; compiling the fast paths separately for flat layers (a
comptime switch, one source) brought every row to parity except 8x8 on
one thread, 0.82-0.84 ms against 0.78-0.79 (4-6%; the pool column, which
training uses, is at parity). Left as is. A third build at 4639146 (same
conv code as c45bf8f) matched c45bf8f within 1%, so the gap was real, not
code layout. The rows 16x16 blocks 16,16 and 32,32,32 swing 35-46 ms
between runs of one binary: too noisy to judge.

## What users taught it

zneuro and the projects that use it improve each other: whatever a user
needs or trips over becomes a general fix here, never a fix for that user
alone. Each row names the finding, where it came from, and the general
change.

| Date | Finding | From | General change |
| --- | --- | --- | --- |
| 2026-11-24 | Adam is nearly blind to a gradient's scale: a kernel that forgot to divide by the batch passed every parameter test | zneuro N2 mutation check | Both backends test gradients directly (`readGrad`, `lastGrad`) |
| 2026-11-24 | Every `train` call on the card paid ~1.15 ms extra (a fresh staging buffer and a submit of its own to read the losses); short calls drowned in it | `zneuro place` trials (N4) | Losses come back in the last submit through a kept staging buffer: 500 one-step calls 812.8 → 267.8 ms, per-call cost ~0.06 ms |
| 2026-11-24 | A recognition network needs its loss on data it did not train on, the best of a population by that loss, and outputs as probabilities | zweave M3 | `eval.loss`, `eval.best`, `eval.softmaxGroups` (any backend's parameters) |
| 2026-11-24 | The best of a population's learning rates sat on the grid's edge in every round, so the optimum could lie outside it | zweave M3 | `sweep.run`: when the best rate is on an edge, the grid moves past it and trains again |
| 2026-11-24 | Population members each start from their own seed, so at small rates a sweep compares starting points, not rates (it picked 1e-5 over 1e-4 on an easy problem) | `sweep` test | `Options.same_start`: every member starts from the same parameters; the sweep turns it on |
| 2026-11-24 | Batches are taken in storage order: spiral points stored arm by arm stalled most runs near 60% | zweave Part 1 | `data.shuffle`; `fit` shuffles by default |
| 2026-11-24 | Three times the training per round over-learned (77% → 65% of moves right on a solved game); the same budget with early stopping reached 82-84% and ran fastest | zweave Parts 4 and 6 | `fit`: held-back part, checks, patience, best point kept |
| 2026-11-24 | A ratchet (keep a new network only if not worse) and early stopping both need to put the trainer back exactly | zweave Part 4 | `Trainer.snapshot`, `save`, `restore`: parameters, Adam moments and step, on both backends |
| 2026-11-24 | Showing every example in its symmetric forms beat the baseline loop; a memory of 10 rounds beat 5 and beat all | zweave Parts 4 and 5 | `data.augment` (index maps), `data.Replay` (window of rounds) |
| 2026-11-24 | Final result vs one-step TD vs a blend is one number, measured per problem (final result won in 9-move games) | zweave Part 4 | `targets.lambdaReturn` |
| 2026-11-24 | Early stopping after 3 checks without a new best stopped clean problems on plateaus (spirals 91% vs 99.8%, smooth regression 11× the error); with the best point kept, waiting longer never lost | L4 experiment | Default patience 3 → 20 (`fit`, `zneuro train`) |
| 2026-11-24 | New activations passed on the CPU and failed only on the card: the shaders were stale, because the build did not know they include nn_common.glsl | L4 | `build.zig` adds the include as a file input of every shader compile |
| 2026-11-24 | An ensemble's answer is its members' average; a trained model must outlive the run that trained it | zweave Part 5; `zneuro train` | `eval.predictMean`; `model.encode`/`decode`; `zneuro train`, `zneuro predict` |

Not planned: ROCm/HIP. The driver ships the HIP runtime but not the SDK
(compiler, headers, rocBLAS); the SDK is a system-wide install, and Vulkan
reaches the same hardware, matrix units included.

Licence: LGPL-3.0-or-later (`COPYING.LESSER`, with `COPYING` for the GPL it
builds on). zstrata's Vulkan layer and pool were relicensed to LGPL for this
(zstrata e48b187).
