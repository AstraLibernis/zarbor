// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The host OS behind one interface: a monotonic clock, the calling thread's CPU time, pinning
//! to one CPU, a short sleep, the core topology, throttling and page faults. What differs by OS
//! lives in `linux/host.zig` and `windows/host.zig`; this file is the same on every machine.
//! Anything that is not Windows takes the Linux half, as it always has.

const std = @import("std");
const builtin = @import("builtin");
const simd = @import("simd.zig");

const os = if (builtin.os.tag == .windows) @import("windows/host.zig") else @import("linux/host.zig");

/// See simd.zig: whether the build's CPU has a fused multiply-add instruction.
pub const fused_is_an_instruction = simd.fused_is_an_instruction;
/// See simd.zig: a multiply-add, fused only where that is an instruction.
pub const mulAdd = simd.mulAdd;

/// Monotonic nanoseconds. Linux: CLOCK_MONOTONIC. Windows: QueryPerformanceCounter.
pub fn nowNs() u64 {
    return os.nowNs();
}

/// A raw reading of the clock `nowNs` uses (QPC ticks on Windows, ns on Linux), in the same ns
/// `nowNs` returns. GPU calibration hands back raw readings of this clock.
pub fn cpuDomainNs(raw: u64) u64 {
    return os.cpuDomainNs(raw);
}

/// CPU time the calling thread has used, in ns. Linux: CLOCK_THREAD_CPUTIME_ID. Windows:
/// QueryThreadCycleTime at a rate calibrated once against QPC.
pub fn threadCpuNs() u64 {
    return os.threadCpuNs();
}

/// Pin the calling thread to `cpu`. A failure is a note (`log.zig`), not fatal: the thread then
/// runs unpinned.
pub fn pin(cpu: u32) void {
    os.pin(cpu);
}

/// Pin the calling thread to `cpu` and return what to hand `unpin` afterwards, quietly (for
/// library code running inside someone else's program, such as fit.dll: their thread must get
/// its affinity back). Windows only for now; elsewhere it returns 0 and does nothing.
pub fn pinQuiet(cpu: u32) usize {
    return os.pinQuiet(cpu);
}

/// Undo `pinQuiet` (its return value; 0 means it did not pin).
pub fn unpin(old: usize) void {
    os.unpin(old);
}

/// Sleep about `ms` milliseconds. Windows rounds up to its timer tick (often 15.6 ms), which only
/// lengthens the idle gap it is used for.
pub fn sleepMs(ms: u32) void {
    os.sleepMs(ms);
}

/// The CPUs, grouped by core: `firsts` gets one CPU per core, `seconds` every other thread of
/// each core (the SMT partners). Returns false when the topology cannot be read.
pub fn topology(io: std.Io, firsts: *[64]u32, nf: *u32, seconds: *[64]u32, ns: *u32) bool {
    nf.* = 0;
    ns.* = 0;
    return os.topology(io, firsts, nf, seconds, ns);
}

/// Ask Windows not to throttle this process (EcoQoS off, timer requests honoured). Needs no
/// privilege. Returns false off Windows or when the call fails.
pub fn noThrottling() bool {
    return os.noThrottling();
}

/// Page faults this process has taken so far (soft and hard): on Windows PageFaultCount, on
/// Linux minflt + majflt. A fault on a page Windows trimmed from the working set costs
/// microseconds, so a latency marker that faults is measuring the memory manager, not the
/// memory path. Null when it cannot be read.
pub fn pageFaults() ?u64 {
    return os.pageFaults();
}

/// The most one big buffer may take: 1 GiB, or an eighth of the machine's RAM rounded down to a
/// power of two where that is less (16 GB and up: 1 GiB; an 8 GB laptop: 512 MiB). Several such
/// buffers held at once past the RAM make Windows trim the idle ones, and every later read of
/// them faults (a RAM latency marker went from 270 ns to 30 us on an 8 GB Surface).
pub fn bigAllocBytes() u64 {
    const cap: u64 = 1 << 30;
    const ram = std.process.totalSystemMemory() catch return cap;
    if (ram / 8 < (64 << 20)) return 64 << 20;
    return @min(cap, std.math.floorPowerOfTwo(u64, ram / 8));
}

test {
    _ = os;
}
