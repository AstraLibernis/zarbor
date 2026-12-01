# Measurements

All timings: hyperfine, `-N --warmup 1 --runs 5`, ReleaseFast, Ryzen 7 9800X3D,
Windows 11, sandbox at below-normal priority. Each run includes process start
and creating 4,096 rows of synthetic data.

This file holds the N1-N4 backend timings (dense networks, 2026-11-24). Later
measurements live in docs/PLAN.md with the work they decided: blocks on the
card and what fills it, scoring on the device, the runner and every challenge
through it (all 2026-11-25). The N2 kernels described below are the dense
ones; conv layers have their own (src/vk_trainer.zig).

## N1: fast CPU backend vs reference (2026-11-24)

`zneuro bench` trains an MLP (ReLU hidden layers, squared error) on synthetic
data.

| Network | Reference | CPU, 1 thread | CPU, 14 threads |
| --- | --- | --- | --- |
| zweave-sized: 96 → 128 → 128 → 64 (37,184 params), batch 64, 1,000 steps | 1.489 s ± 0.008 | 0.229 s ± 0.014 (6.5x) | 0.111 s ± 0.001 (13.4x) |
| 512 → 512 → 512 → 512 → 512 (1.05 M params), batch 256, 20 steps | 6.765 s ± 0.112 | 0.507 s ± 0.003 (13.3x) | 0.086 s ± 0.001 (78x) |

- The zweave-sized network trains 1,000 steps in about 0.1 s, so about
  0.1 ms a step on 14 threads, with process start included.
- Explicit vectors give 6.5-13x on one thread (zstrata-bench saw 6-12x on the
  same kinds of loops); threads add another 2x at the small size (64 rows =
  4 chunks of 16, so at most 4 tasks per step) and 6x at the large one.
- The CPU backend matches the reference within 1e-3 relative after 3 steps
  (test), and gives the same bits at 1, 3 and 16 threads (test).

## N2: Vulkan backend vs fast CPU (2026-11-24)

RX 9070 XT, Vulkan compute, first-version kernels (one invocation per output
value; no tiling, shared memory or matrix units yet). Each step is 3L + 2
dispatches with barriers, all steps of a submit in one command buffer. "0
steps" is the fixed cost: opening the device, building pipelines, uploading
data.

| Network | CPU, 14 threads | GPU | GPU, 0 steps |
| --- | --- | --- | --- |
| zweave-sized (37,184 params), batch 64, 1,000 steps | 108.3 ms ± 4.4 | 329.1 ms ± 4.1 | 117.1 ms ± 1.6 |
| 512-wide, 3 hidden (1.05 M params), batch 256, 200 steps | 711.8 ms ± 3.8 | 495.4 ms ± 1.8 | 128.1 ms ± 2.8 |

- Per step (GPU minus its fixed cost): zweave-sized 0.21 ms on the card
  against about 0.1 ms on the CPU, so the CPU wins about 2x before counting the
  117 ms to open the device. 512-wide: 1.84 ms on the card against 3.5 ms on
  the CPU, so the card wins 1.9x.
- The crossover sits between these two sizes, as zstrata-bench predicted
  (small jobs CPU, big jobs card with the data resident). N4 measures it.
- The card matches the reference within 1e-3 after 3 steps and its gradient
  equals the reference's batch-mean gradient (tests); split into submits of
  any size it gives the same bits; the validation layer (with synchronisation
  checks) reports nothing.

## N3: populations (2026-11-24)

P networks of one spec trained side by side on the same data, each with its
own seed and learning rate. Tests: on every backend, network p of a
population ends bit-identical to the same network trained alone.

Hyperfine, 3 runs, 300 steps, batch 64. Per network-step = (time minus the
card's 0-step time) / (P x 300); the CPU column includes its (small) start-up.

| Population | CPU, 14 threads | GPU | GPU, 0 steps | Per network-step: CPU / GPU |
| --- | --- | --- | --- | --- |
| 16 x (16 → 32 → 32 → 4) | 22.7 ms ± 0.3 | 186.5 ms ± 4.4 | 114.9 ms ± 0.1 | 4.7 µs / 14.9 µs |
| 256 x (16 → 32 → 32 → 4) | 251.3 ms ± 0.2 | 276.8 ms ± 3.7 | 115.0 ms ± 1.1 | 3.3 µs / 2.1 µs |
| 1024 x (16 → 32 → 32 → 4) | 975.1 ms ± 1.5 | 666.7 ms ± 2.4 | 120.6 ms ± 3.2 | 3.2 µs / 1.8 µs |
| 16 x zweave-sized (37,184 params) | 169.7 ms ± 1.3 | 720.9 ms ± 1.5 | 118.3 ms ± 1.5 | 35 µs / 125 µs |

- The card overtakes the CPU between 16 and 256 small networks, and leads by
  1.8x at 1024. Its lead stays small because the first-version kernels give
  each output value its own invocation and read weights straight from memory:
  small networks leave most of the card idle. Packing several small networks
  per subgroup with weights in registers gained 2-7x in zvklab M10 (N5).
- zweave's case (16 networks of 37 k parameters, batch 64) stays on the CPU:
  3.6x faster.

## N4: placement by measurement (2026-11-24)

`zneuro place`: for 10 shapes on both sides of the crossover, a short trial
(5 ms timed per backend, after warm-up) against a long measurement (60 ms per
backend), both per step with the device already open.

**A fitted cost model failed first.** One line per backend in work
(networks x rows x parameters, plus dispatches on the card), fitted on 7
shapes, picked the faster backend on only 3 of 7 unseen shapes: the card's
time depends on kernel shape (loops over the batch or the inputs inside each
invocation), not on work alone. Dropped for trials of the actual job.

**Short trials needed two fixes**, each found by comparing against the long
measurement:
1. Per-call cost. Every `train` call on the card ends with a separate submit
   that reads the losses back; short trials made few steps per call and paid
   it each time. Per-step time is now the slope between runs of k and 2k
   steps, which cancels any per-call cost. 7-8/10 agreed before, 9/10 after.
2. Clock ramp. The card idles during the CPU half of a trial and drops its
   clocks; a few milliseconds of warm-up read it up to 1.7x slow (8/10 on a
   repeat). The card now warms up for at least 25 ms.

After both, three runs in a row:

| Run | Agree | Disagree, backends within 15% | Disagree, clear winner | Trials took |
| --- | --- | --- | --- | --- |
| 1 | 8/10 | 2 | 0 | 0.95 s |
| 2 | 8/10 | 2 | 0 | 0.96 s |
| 3 | 9/10 | 1 | 0 | 0.95 s |

Every disagreement was a near-tie (the two backends 3-5% apart); every shape
with a clear winner was picked right in all three runs. A trial costs about
0.1 s per shape and is cached by shape (`placement.Cache`).

Long-measurement winners (per step, device open): the CPU wins up to 16
zweave-sized networks and up to 384-wide single networks at batch 512; the
card wins 128+ small networks (1.7x at 128 x 24-48-48-48-6), a 1024-wide
network (1.5x) and the 512-wide, 3-layer one (2.8x).

## Per-call cost on the card (2026-11-24)

`bench --backend vk` on the zweave-sized network (37,184 params, batch 64),
500 steps, hyperfine 5 runs. Before: every `train` call allocated a staging
buffer and read the losses back in a submit of its own. After: the losses
are copied in the call's last submit into a kept staging buffer.

| Run | Time |
| --- | --- |
| Before, 500 calls of 1 step | 812.8 ms ± 6.7 |
| After, 500 calls of 1 step | 267.8 ms ± 2.9 |
| After, 1 call of 500 steps | 237.5 ms ± 1.2 |

Per-call cost: (812.8 − 237.5) / 500 ≈ 1.15 ms before, (267.8 − 237.5) / 500
≈ 0.06 ms after.

## Conv kernels on the card, tiled (2026-11-25)

`zig-out/bin/blockspeed` (ReleaseFast, `placement.perStep`, Life one
generation, ms per step on the RX 9070 XT; 15 jobs = 15 single-thread CPU
jobs running at once). Before: one invocation per output (forward, delta),
one workgroup per weight (gradient), one invocation per row (loss).

| board | blocks | batch | card before | card after | vs 15 jobs before | after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8x8 | 16 | 64 | 0.086 | 0.024 | 0.99x | 3.53x |
| 16x16 | 16 | 64 | 0.273 | 0.042 | 1.27x | 8.09x |
| 32x32 | 16 | 64 | 0.950 | 0.158 | 1.45x | 8.61x |
| 32x32 | 16 | 8 | 0.744 | 0.059 | 0.23x | 2.89x |
| 32x32 | 16 | 256 | 1.659 | 0.426 | 3.34x | 14.36x |
| 16x16 | 16,16 | 64 | 0.913 | 0.208 | 1.05x | 5.00x |
| 16x16 | 32,32,32 | 64 | 8.378 | 0.515 | 0.58x | 9.43x |
| 16x16 | 2 | 64 | 0.247 | 0.031 | 0.68x | 5.45x |
| 16x16 | 16 (5x5) | 64 | 0.310 | 0.044 | 1.54x | 10.87x |
| 64x64 | 16 | 64 | 5.096 | 0.501 | 1.09x | 11.23x |

Wall time: `blocksweep size` 216-236 s → 72.5 s; `allchallenges`
22.8-25 s → 21.9 s. Per-kernel shares: `blockspeed profile` (docs/PLAN.md).

## Every challenge, three settings (2026-11-25)

`zig-out/bin/allchallenges` (ReleaseFast, 48 runs per pass: 16 challenges
x 3 seeds, the runner on every CPU thread and the card, trials included),
033eb13:

| Pass | Wall |
| --- | --- |
| before (the old guide) | 23.0 s |
| fast (near-best error, timed where it runs) | 18.1 s |
| best (most accurate measured) | 25.3 s |

Scores per challenge: docs/PLAN.md "The findings applied to every
challenge"; history: docs/history/allchallenges.tsv.
