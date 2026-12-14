// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The CPUID instruction and the one decoder of its cache list (Intel leaf 4, AMD 0x8000001D,
//! same layout). Every part of the suite that needs cache sizes reads them here: the survey's
//! printout, map's placement band, fit's edges (through `chase.caches`).
const std = @import("std");
const builtin = @import("builtin");

/// Whether the target has the CPUID instruction; elsewhere every query returns zeros.
pub const is_x86 = builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .x86;

/// The four registers one CPUID query returns.
pub const Leaf = struct { a: u32, b: u32, c: u32, d: u32 };

/// One CPUID query; all zero when not x86.
pub fn cpuid(leaf: u32, sub: u32) Leaf {
    if (!is_x86) return .{ .a = 0, .b = 0, .c = 0, .d = 0 };
    var a: u32 = undefined;
    var b: u32 = undefined;
    var c: u32 = undefined;
    var d: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (a),
          [_] "={ebx}" (b),
          [_] "={ecx}" (c),
          [_] "={edx}" (d),
        : [_] "{eax}" (leaf),
          [_] "{ecx}" (sub),
    );
    return .{ .a = a, .b = b, .c = c, .d = d };
}

/// What a cache holds, as CPUID numbers it.
pub const Kind = enum(u8) { data = 1, instruction = 2, unified = 3 };

/// One cache as CPUID describes it; `bytes` = ways x partitions x line x sets.
pub const Cache = struct {
    level: u8,
    kind: Kind,
    ways: u32,
    line: u32,
    sets: u32,
    /// The most logical CPUs that may share it (CPUID's figure, not how many do).
    shared: u32,
    bytes: u64,
};

/// The caches CPUID lists, in its order (fills `buf`, returns the filled part); empty when not
/// x86 or the CPU does not report them.
pub fn caches(buf: []Cache) []Cache {
    if (!is_x86) return buf[0..0];
    const amd = cpuid(0, 0).b == 0x6874_7541; // "Auth"
    if (amd and cpuid(0x8000_0000, 0).a < 0x8000_001D) return buf[0..0];
    const leaf: u32 = if (amd) 0x8000_001D else 4;
    var n: usize = 0;
    var sub: u32 = 0;
    while (sub < 16 and n < buf.len) : (sub += 1) {
        const c = cpuid(leaf, sub);
        const kind = c.a & 0x1f;
        if (kind == 0 or kind > 3) break;
        const ways = ((c.b >> 22) & 0x3ff) + 1;
        const parts = ((c.b >> 12) & 0x3ff) + 1;
        const line = (c.b & 0xfff) + 1;
        const sets = c.c +% 1;
        buf[n] = .{
            .level = @truncate((c.a >> 5) & 0x7),
            .kind = @fromBackingInt(@as(u8, @truncate(kind))), // zsnag:ok kind is 1..3, checked above
            .ways = ways,
            .line = line,
            .sets = sets,
            .shared = ((c.a >> 14) & 0xfff) + 1,
            .bytes = @as(u64, ways) * parts * line * sets,
        };
        n += 1;
    }
    return buf[0..n];
}

/// Bytes of the data (or unified) cache at `level`; null when not listed.
pub fn cacheBytes(level: u8) ?u64 {
    var buf: [16]Cache = undefined;
    for (caches(&buf)) |c| if (c.level == level and c.kind != .instruction) return c.bytes;
    return null;
}

test "cpuid lists a data cache at every level it lists" {
    var buf: [16]Cache = undefined;
    for (caches(&buf)) |c| {
        try std.testing.expect(c.bytes > 0 and c.line >= 32);
        try std.testing.expect(cacheBytes(c.level) != null);
    }
}
