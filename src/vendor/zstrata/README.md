# The zstrata library

The pieces the z-projects share, each in the form that measured fastest on the jobs that use
it. This folder is their single home: a project takes it in as a folded copy and never keeps
its own version under another name. This README travels with every copy.

## What each piece promises

Module `zstrata` (`lib.zig`, needs nothing but std):

| Name | Promise |
| --- | --- |
| `Pool` | A persistent thread pool. `parallelFor(total, ctx, task, min_chunk)` runs `task` over pieces of `0..total` on every worker and the caller, and returns when all are done. One submitter at a time, no nesting (a safe build panics on either). The pieces are `chunkFor(total, min_chunk)` long and start at its multiples, so a task can index per-piece results and reduce them in piece order: the same split for the same pool size, every run. |
| `sort` | `radix`: stable LSD radix sort of unsigned integers by a chosen bit field, the rest of each item carried as payload; a digit every item shares costs no pass. `f32Key`: an f32 as a u32 that sorts as `<` does, -0 and +0 tied (for AUC-style jobs). `floats`: f32 or f64 in place, ascending, -0 before +0. `floatIndex`: row indices ordered by a float column, ties in arrival order. All stable; working memory from the caller or an allocator, nothing kept. |
| `simd` | `width(T)`: how many `T` to process at a time on the CPU being built for. `mulAdd`: fused where the CPU has the instruction, a separate multiply and add where it has not (the library routine is 20x to 35x slower). |
| `mem` | `allocBig`/`freeBig`: page-aligned buffers straight from the OS; on Linux from 2 MiB up on a 2 MiB boundary and on 2 MiB pages unless asked not to. |
| `host` | The host OS behind one interface: monotonic clock, thread CPU time, pinning, short sleep, core topology, throttling, page faults. Linux and Windows halves in `linux/` and `windows/`; anything not Windows takes the Linux half. |
| `cpuid` | CPUID and the cache list it gives (Intel and AMD), x86 only. |
| `log` | The library's notes (a failed pin, a missing validation layer). They go to stderr unless the program sets `zstrata.log.sink` once at start: to its own function, or to null to drop them. |

Module `gpu` (`gpu.zig`, links libc): the Vulkan compute layer: an instance and one compute
device, buffers, images, compute pipelines, command buffers, barriers, timestamps (with a
calibration to CPU time). Validation is on in Debug builds; its messages are printed and
counted in `validation_messages`. Built on the pinned, read bindings in `vulkan/` (see its
README); nothing is downloaded.

Building the library: `zig build test-cpu` (no GPU needed), `zig build test` (all; the GPU
tests need a Vulkan device and, for validation, `VK_ADD_LAYER_PATH`).

## Taking it in

From zstrata's `lib/`, with everything there committed:

```sh
zig build fold -- ../../myproject/src/vendor/zstrata
```

This copies the files git tracks here and writes `STAMP`: the version, the zstrata commit, where
zstrata's `lib/` was, and a sha256 per file. Then, in the project:

```zig
// build.zig.zon
.dependencies = .{ .zstrata = .{ .path = "src/vendor/zstrata" } },

// build.zig
const zstrata = b.dependency("zstrata", .{ .target = target, .optimize = optimize });
mod.addImport("zstrata", zstrata.module("zstrata"));   // and/or zstrata.module("gpu")
b.getInstallStep().dependOn(@import("zstrata").addStampCheck(b, zstrata));
```

A project that makes its modules from the copy's files itself (zarbor does, to build them with
ThreadSanitizer too) calls `addStampCheckDir(b, b.path("src/vendor/zstrata"))` instead.

Every build then says one of:

- `same as 0.3.0 (zstrata COMMIT)`;
- `edited here`, with each file changed, missing or added: the build fails. Make the change in
  zstrata and fold again;
- `behind`: zstrata's `lib/` beside the project has changed since the fold. A notice; the build
  goes on. Fold again to update.

Without a zstrata beside the project it says `same` and that newer was not checked, so a
project builds alone and offline.

**To update a copy:** run the same fold command again. It refuses when the copy was edited
(the edits would be lost) or when zstrata's `lib/` has uncommitted changes. Then run the
project's own checks.

## Licence

LGPL-3.0-or-later (`COPYING.LESSER`, which builds on the GPL in `COPYING`; both travel with
every copy). The Vulkan bindings in `vulkan/` are under their own licences, listed there.
