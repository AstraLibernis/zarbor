// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zstrata as a library: the pieces other projects build on, each one the form that measured
//! fastest in zstrata-bench (retired 2026-12-15; findings: provenance, studies/zstrata-bench). The Vulkan layer is the separate `gpu` module (gpu.zig), so a
//! project that needs no GPU needs no Vulkan.
//!
//! What differs by OS lives in linux/ and windows/; every file here is the same on all machines.

/// The thread pool: `parallelFor` over a range, helpers that sleep when idle.
pub const Pool = @import("pool.zig").Pool;
/// Vector width for the build's CPU and a multiply-add that is only fused where that is fast.
pub const simd = @import("simd.zig");
/// Radix sorts for integers, floats, and row indices by a float column.
pub const sort = @import("sort.zig");
/// Big buffers: page-aligned and, on Linux, on 2 MiB pages.
pub const mem = @import("mem.zig");
/// The OS behind one interface: clock, thread CPU time, pinning, sleep, topology, page faults.
pub const host = @import("host.zig");
/// CPUID and its cache list (one decoder).
pub const cpuid = @import("cpuid.zig");
/// The library's notes: silent unless the program sets `log.sink`.
pub const log = @import("log.zig");

test {
    _ = @import("pool.zig");
    _ = simd;
    _ = sort;
    _ = mem;
    _ = host;
    _ = cpuid;
    _ = log;
}
