# Measurements

All timings: hyperfine, `-N --warmup 1 --runs 5`, ReleaseFast, Ryzen 7 9800X3D,
Windows 11, sandbox at below-normal priority. Each run includes process start
and creating 4,096 rows of synthetic data.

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
