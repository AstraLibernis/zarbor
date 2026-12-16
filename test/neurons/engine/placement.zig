// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/placement.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Backend = @import("zneuro").trainer.Backend;
const Trial = @import("zneuro").placement.Trial;
const trial = @import("zneuro").placement.trial;
const key = @import("zneuro").placement.key;
const Cache = @import("zneuro").placement.Cache;
const Shape = @import("zneuro").placement.Shape;

test "a trial chooses by total time, counting what the card costs to open" {
    const t: Trial = .{ .cpu_ns = 3.5e6, .gpu_ns = 1.8e6 };
    try std.testing.expectEqual(Backend.vk, t.choose(1000, 0));
    try std.testing.expectEqual(Backend.vk, t.choose(1000, 100e6));
    // A short job does not pay for opening the card.
    try std.testing.expectEqual(Backend.cpu, t.choose(10, 100e6));
    const small: Trial = .{ .cpu_ns = 100e3, .gpu_ns = 210e3 };
    try std.testing.expectEqual(Backend.cpu, small.choose(1_000_000, 0));
}

test "keys tell shapes apart and the cache survives a round trip" {
    const a = std.testing.allocator;
    var layers: [8]spec_mod.Layer = undefined;
    const s1 = (Shape{ .inputs = 96, .hidden = 128, .depth = 2, .outputs = 64, .pop = 1, .batch = 64 }).spec(&layers);
    const k1 = try key(a, s1, 1, 64);
    defer a.free(k1);
    const k2 = try key(a, s1, 16, 64);
    defer a.free(k2);
    try std.testing.expectEqualStrings("96-128r-128r-64i|mse|P1|B64", k1);
    try std.testing.expect(!std.mem.eql(u8, k1, k2));

    var c: Cache = .init(a);
    defer c.deinit();
    try c.put(k1, .{ .cpu_ns = 100e3, .gpu_ns = 210e3 });
    try c.put(k2, .{ .cpu_ns = 1.5e6, .gpu_ns = 2.5e6 });
    try c.put(k1, .{ .cpu_ns = 101e3, .gpu_ns = 209e3 });
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();
    try c.write(&buf.writer);
    var back: Cache = .init(a);
    defer back.deinit();
    try back.parse(buf.written());
    try std.testing.expectEqual(@as(usize, 2), back.map.count());
    try std.testing.expectEqual(Trial{ .cpu_ns = 101e3, .gpu_ns = 209e3 }, back.get(k1).?);
    try std.testing.expectError(error.BadCache, back.parse("k 1\n"));
}
