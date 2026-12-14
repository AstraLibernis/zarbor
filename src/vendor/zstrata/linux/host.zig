// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The Linux half of `host.zig` (also used on other non-Windows systems, as before): the
//! calls Linux has always used. Called only through `host.zig`, which documents each function.

const std = @import("std");
const log = @import("../log.zig");
const linux = std.os.linux;

pub fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// `nowNs` already reads in ns.
pub fn cpuDomainNs(raw: u64) u64 {
    return raw;
}

pub fn threadCpuNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.THREAD_CPUTIME_ID, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn pin(cpu: u32) void {
    var set: linux.cpu_set_t = @splat(0);
    set[cpu / @bitSizeOf(usize)] |= @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
    linux.sched_setaffinity(0, &set) catch |e| log.note("could not pin to cpu {d}: {t}\n", .{ cpu, e });
}

/// Not done on Linux yet: 0 means "did not pin".
pub fn pinQuiet(cpu: u32) usize {
    _ = cpu;
    return 0;
}

pub fn unpin(old: usize) void {
    _ = old;
}

pub fn sleepMs(ms: u32) void {
    const req: linux.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast(@as(u64, ms % 1000) * 1_000_000) };
    _ = linux.nanosleep(&req, null);
}

/// From sysfs: each CPU's `thread_siblings_list`.
pub fn topology(io: std.Io, firsts: *[64]u32, nf: *u32, seconds: *[64]u32, ns: *u32) bool {
    var seen: [64]bool = @splat(false);
    var cpu: u32 = 0;
    while (cpu < 64) : (cpu += 1) {
        var path_buf: [96]u8 = undefined;
        const path = std.mem.print(&path_buf, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu}) catch break;
        var buf: [32]u8 = undefined;
        // An offline CPU has no topology folder; the ones after it still count.
        const text = std.Io.Dir.cwd().readFile(io, path, &buf) catch continue;
        if (seen[cpu]) continue;
        addSiblings(text, &seen, firsts, nf, seconds, ns);
    }
    return nf.* != 0;
}

/// One core from its `thread_siblings_list` ("0,8", "0-1" or "0-3,8-11"): the first CPU goes to
/// `firsts`, the others to `seconds`. CPUs numbered 64 and up, or already seen, are left out.
fn addSiblings(text: []const u8, seen: *[64]bool, firsts: *[64]u32, nf: *u32, seconds: *[64]u32, ns: *u32) void {
    var it = std.mem.tokenizeAny(u8, text, ", \n");
    var first = true;
    while (it.next()) |tok| {
        const dash = std.mem.indexOfScalar(u8, tok, '-');
        const lo = std.fmt.parseInt(u32, tok[0 .. dash orelse tok.len], 10) catch continue;
        const hi = if (dash) |d| std.fmt.parseInt(u32, tok[d + 1 ..], 10) catch continue else lo;
        var c = lo;
        while (c <= hi and c < 64) : (c += 1) {
            if (seen[c]) continue;
            seen[c] = true;
            if (first) {
                firsts[nf.*] = c;
                nf.* += 1;
            } else {
                seconds[ns.*] = c;
                ns.* += 1;
            }
            first = false;
        }
    }
}

test "cpu host: a core's sibling list may be a list, a range, or both" {
    var seen: [64]bool = @splat(false);
    var firsts: [64]u32 = undefined;
    var seconds: [64]u32 = undefined;
    var nf: u32 = 0;
    var ns: u32 = 0;
    addSiblings("0,8\n", &seen, &firsts, &nf, &seconds, &ns);
    addSiblings("1-2\n", &seen, &firsts, &nf, &seconds, &ns);
    addSiblings("4-7,12-13\n", &seen, &firsts, &nf, &seconds, &ns);
    addSiblings("62-65\n", &seen, &firsts, &nf, &seconds, &ns);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 4, 62 }, firsts[0..nf]);
    try std.testing.expectEqualSlices(u32, &.{ 8, 2, 5, 6, 7, 12, 13, 63 }, seconds[0..ns]);
}

/// No Windows-style throttling to opt out of.
pub fn noThrottling() bool {
    return false;
}

/// minflt + majflt from getrusage.
pub fn pageFaults() ?u64 {
    const u = std.posix.getrusage(linux.rusage.SELF);
    return @as(u64, @bitCast(@as(i64, u.minflt))) + @as(u64, @bitCast(@as(i64, u.majflt)));
}
