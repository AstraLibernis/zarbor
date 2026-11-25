# zneuro plan

Neural networks in Zig that scale from one CPU core to the whole GPU. One API,
two backends (CPU and Vulkan compute), and the backend chosen by measurement,
not by habit. Rebooted on 2026-11-24 after the first zneuro was deleted; the
measured lessons it left behind are the starting point (below).

First user: zweave M3, a small network that turns a task's examples into
search weights.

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

## Design

- **Spec**: a stack of dense layers (width, activation), a loss (mean squared
  error, or softmax over groups of outputs with soft targets).
- **Population**: P networks of the same spec trained side by side on the same
  data, each with its own seed and learning rate. P = 1 is an ordinary network.
- **Trainer**: upload data once; `train(steps)` runs that many Adam steps
  without returning to the host; read parameters or predictions back on demand.
- **Backends**: `reference` (plain scalar loops: the oracle), `cpu` (16-wide,
  zstrata pool), `vulkan` (compute shaders, whole training runs in one submit).
- **Placement**: `zneuro bench` measures both backends over a grid of sizes;
  `Backend.auto` picks from those measurements.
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
| N4 | Placement by measurement | `auto` picks the measured winner on the grid | done 2026-11-24: trials of the real job, cached; right on every clear case |
| Z | zweave M3 uses zneuro | network arm beats the M2 grammar on held-out | |

After v0, toward the whole GPU (each step only when a project needs it, and
each judged by measurement against the step before):

| # | What | Why |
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
| 2026-11-24 | New activations passed on the CPU and failed only on the card: the shaders were stale, because the build did not know they include nn_common.glsl | L4 | `build.zig` adds the include as a file input of every shader compile |
| 2026-11-24 | An ensemble's answer is its members' average; a trained model must outlive the run that trained it | zweave Part 5; `zneuro train` | `eval.predictMean`; `model.encode`/`decode`; `zneuro train`, `zneuro predict` |

Not planned: ROCm/HIP. The driver ships the HIP runtime but not the SDK
(compiler, headers, rocBLAS); the SDK is a system-wide install, and Vulkan
reaches the same hardware, matrix units included.

Licence: LGPL-3.0-or-later (`COPYING.LESSER`, with `COPYING` for the GPL it
builds on). zstrata's Vulkan layer and pool were relicensed to LGPL for this
(zstrata e48b187).
