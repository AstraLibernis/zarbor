# zneuro

Neural networks in Zig that scale from one CPU core to the whole GPU. One
network spec and one parameter layout; several backends (a plain reference,
a fast CPU one, Vulkan compute on the GPU), chosen by measurement.

Status and milestones: `docs/PLAN.md`. Numbers: `docs/measurements.md`.

```
zig build test                 # reference, gradient checks, GPU smoke test
zig build run -- info          # which GPU it would use
```

As a library:

```zig
const zneuro = b.dependency("zneuro", .{ .target = target, .optimize = optimize }).module("zneuro");
```

Shaders are compiled with glslc from the per-user shaderc (`%USERPROFILE%\.local\shaderc`
on Windows; set `VKPREFIX` to point elsewhere).

LGPL-3.0-or-later (`COPYING.LESSER`, with the GPL in `COPYING`).
