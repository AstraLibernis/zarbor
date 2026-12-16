// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/table/model.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("zneuro").spec;
const Spec = @import("zneuro").spec.Spec;
const Encoding = @import("zneuro").data.Encoding;
const Table = @import("zneuro").table.Table;
const version = @import("zneuro").model.version;
const encode = @import("zneuro").model.encode;
const encodeTable = @import("zneuro").model.encodeTable;
const encodeFull = @import("zneuro").model.encodeFull;
const decode = @import("zneuro").model.decode;

/// The bytes in an older version's format (tests prove old files load).
/// Versions below 3 cannot hold a grid or conv layers.
fn encodeAs(gpa: Allocator, ver: u32, enc: Encoding, s: Spec, params: []const f32) Allocator.Error![]u8 {
    return encodeFull(gpa, ver, enc, s, params, null);
}

test "a crafted file with huge layers is refused, not overflowed" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 1234, .act = .relu }, .{ .width = 4321, .act = .identity } }, .loss = .mse };
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    @memset(params, 0);
    const bytes = try encode(a, .identity(3), s, params);
    defer a.free(bytes);
    // Both widths to 0xFFFFFFFF: their product overflowed weightOffset.
    var patched: usize = 0;
    var i: usize = 0;
    while (i + 4 <= bytes.len) : (i += 4) {
        const w = std.mem.readInt(u32, bytes[i..][0..4], .little);
        if (w == 1234 or w == 4321) {
            std.mem.writeInt(u32, bytes[i..][0..4], 0xFFFF_FFFF, .little);
            patched += 1;
        }
    }
    try std.testing.expectEqual(2, patched);
    try std.testing.expectError(error.BadSpec, decode(a, bytes));
}

test "a model survives encode and decode exactly, softmax groups and all" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 5, .act = .identity } }, .loss = .{ .softmax_groups = &.{ .{ .start = 0, .len = 3 }, .{ .start = 3, .len = 2 } } } };
    const pc = s.paramCount();
    const params = try a.alloc(f32, 2 * pc);
    defer a.free(params);
    spec_mod.initParams(s, 1, params[0..pc]);
    spec_mod.initParams(s, 2, params[pc..]);
    const bytes = try encode(a, .identity(3), s, params);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqual(0, m.encoding.fourier);
    try std.testing.expectEqual(3, m.encoding.raw);
    try std.testing.expectEqual(2, m.networks);
    try std.testing.expectEqual(s.inputs, m.spec.inputs);
    try std.testing.expectEqual(s.layers[0].act, m.spec.layers[0].act);
    try std.testing.expectEqual(2, m.spec.loss.softmax_groups.len);
    try std.testing.expectEqualSlices(f32, params, m.params);
    // A cut-short file is refused, not misread.
    try std.testing.expectError(error.Truncated, decode(a, bytes[0 .. bytes.len - 4]));
    try std.testing.expectError(error.NotAModel, decode(a, "nope"));

    // Version 1 (no encoding part) and 2 (no grid, no conv) files still load.
    for ([_]u32{ 1, 2 }) |ver| {
        const old_bytes = try encodeAs(a, ver, .identity(3), s, params);
        defer a.free(old_bytes);
        try std.testing.expect(old_bytes.len < bytes.len);
        var old = try decode(a, old_bytes);
        defer old.deinit(a);
        try std.testing.expectEqual(3, old.encoding.raw);
        try std.testing.expectEqual(null, old.spec.layers[0].conv);
        try std.testing.expectEqualSlices(f32, params, old.params);
    }
}

test "a model keeps its grid and conv layers" {
    const a = std.testing.allocator;
    const g: spec_mod.Grid = .{ .h = 4, .w = 3, .c = 2 };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{ .convWith(g, spec_mod.Patch.star.conv(5, 2), .relu), .convOn(g, 2, 1, .identity) }, .loss = .mse };
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    spec_mod.initParams(s, 9, params);
    const bytes = try encode(a, .identity(g.size()), s, params);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqual(g, m.spec.grid.?);
    try std.testing.expectEqual(spec_mod.Patch.star.conv(5, 2), m.spec.layers[0].conv.?);
    try std.testing.expectEqual(spec_mod.Conv{ .channels = 2, .k = 1 }, m.spec.layers[1].conv.?);
    try std.testing.expectEqualSlices(f32, params, m.params);
}

test "a model keeps a locally connected (unshared) block" {
    const a = std.testing.allocator;
    const g: spec_mod.Grid = .{ .h = 3, .w = 4, .c = 1 };
    const local: spec_mod.Conv = .{ .channels = 2, .k = 3, .mask = spec_mod.Patch.plus.mask(1), .shared = false };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{ .convWith(g, local, .relu), .convOn(g, 2, 1, .identity) }, .loss = .mse };
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    spec_mod.initParams(s, 4, params);
    const bytes = try encode(a, .identity(g.size()), s, params);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqual(local, m.spec.layers[0].conv.?);
    try std.testing.expect(m.spec.layers[1].conv.?.shared);
    try std.testing.expectEqualSlices(f32, params, m.params);
}

test "a model keeps its Fourier encoding" {
    const a = std.testing.allocator;
    const data = @import("zneuro").data;
    const x = [_]f32{ -2, 0, 4, 1, 1, 3 };
    var enc = try data.Encoding.fit(a, 2, 3, &x, 3);
    defer enc.deinit(a);
    const s: Spec = .{ .inputs = enc.width(), .layers = &.{.{ .width = 1, .act = .identity }}, .loss = .mse };
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    spec_mod.initParams(s, 4, params);
    const bytes = try encode(a, enc, s, params);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqual(3, m.encoding.fourier);
    try std.testing.expectEqualSlices(f32, enc.lo, m.encoding.lo);
    try std.testing.expectEqualSlices(f32, enc.hi, m.encoding.hi);
    var e1: [14]f32 = undefined;
    var e2: [14]f32 = undefined;
    enc.apply(&.{ 1, 2 }, &e1);
    m.encoding.apply(&.{ 1, 2 }, &e2);
    try std.testing.expectEqualSlices(f32, &e1, &e2);
    try std.testing.expectError(error.Truncated, decode(a, bytes[0 .. bytes.len - 4]));
}

test "a model keeps a volume grid and a solid block (mask bits past 64); version 5 files load flat" {
    const a = std.testing.allocator;
    const g: spec_mod.Grid = .{ .d = 5, .h = 4, .w = 3, .c = 2 };
    const ball = spec_mod.Solid.ball.conv(3, 2);
    try std.testing.expect(ball.mask.? >> 64 != 0);
    // The second block reads a hub (version 7).
    const hubbed: spec_mod.Conv = .{ .channels = 2, .k = 1, .hub = true };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{ .convWith(g, ball, .relu), .convWith(g, hubbed, .identity) }, .loss = .mse };
    try s.validate();
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    spec_mod.initParams(s, 6, params);
    const bytes = try encode(a, .identity(g.size()), s, params);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqual(g, m.spec.grid.?);
    try std.testing.expectEqual(ball, m.spec.layers[0].conv.?);
    try std.testing.expectEqual(hubbed, m.spec.layers[1].conv.?);
    try std.testing.expectEqualSlices(f32, params, m.params);

    // A flat model written as version 5 reads back the same, depths 1.
    const fg: spec_mod.Grid = .{ .h = 4, .w = 3, .c = 1 };
    const fs: Spec = .{ .inputs = fg.size(), .grid = fg, .layers = &.{ .convWith(fg, spec_mod.Patch.x.conv(2, 1), .relu), .convOn(fg, 2, 1, .identity) }, .loss = .mse };
    const fp = try a.alloc(f32, fs.paramCount());
    defer a.free(fp);
    spec_mod.initParams(fs, 2, fp);
    const v5 = try encodeAs(a, 5, .identity(fg.size()), fs, fp);
    defer a.free(v5);
    var old = try decode(a, v5);
    defer old.deinit(a);
    try std.testing.expectEqual(fg, old.spec.grid.?);
    try std.testing.expectEqual(spec_mod.Patch.x.conv(2, 1), old.spec.layers[0].conv.?);
    try std.testing.expectEqualSlices(f32, fp, old.params);
}

test "a model keeps its table encoding; version 7 files load without one" {
    const a = std.testing.allocator;
    // One text column with two values (three inputs with "other"), two classes.
    const table_bytes = [_]u8{ 1, 0, 0, 0 } ++ [_]u8{ 4, 0, 0, 0 } ++ "port".* ++ [_]u8{ 1, 0, 0, 0 } ++
        [_]u8{ 2, 0, 0, 0 } ++ [_]u8{ 1, 0, 0, 0 } ++ "S".* ++ [_]u8{ 1, 0, 0, 0 } ++ "C".* ++
        [_]u8{ 2, 0, 0, 0 } ++ "ok".* ++ [_]u8{ 1, 0, 0, 0 } ++
        [_]u8{ 2, 0, 0, 0 } ++ [_]u8{ 2, 0, 0, 0 } ++ "no".* ++ [_]u8{ 3, 0, 0, 0 } ++ "yes".*;
    var at: usize = 0;
    var t = try Table.read(a, &table_bytes, &at);
    defer t.deinit(a);
    try std.testing.expectEqual(table_bytes.len, at);
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 2, .act = .identity } }, .loss = .{ .softmax_groups = &.{.{ .start = 0, .len = 2 }} } };
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    spec_mod.initParams(s, 1, params);

    const bytes = try encodeTable(a, .identity(3), s, params, &t);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqualSlices(f32, params, m.params);
    try std.testing.expectEqualStrings("port", m.table.?.columns[0].name);
    try std.testing.expectEqualStrings("C", m.table.?.columns[0].what.text[1]);
    try std.testing.expectEqualStrings("yes", m.table.?.classes[1]);
    // Cut anywhere, or with bytes after the end, it is refused.
    try std.testing.expectError(error.Truncated, decode(a, bytes[0 .. bytes.len - 1]));
    const longer = try std.mem.concat(a, u8, &.{ bytes, &.{ 0, 0, 0, 0 } });
    defer a.free(longer);
    try std.testing.expectError(error.BadSpec, decode(a, longer));

    // A model without a table says so, and a version 7 file has no table part at all.
    const plain = try encode(a, .identity(3), s, params);
    defer a.free(plain);
    var p = try decode(a, plain);
    defer p.deinit(a);
    try std.testing.expectEqual(null, p.table);
    const v7 = try encodeAs(a, 7, .identity(3), s, params);
    defer a.free(v7);
    try std.testing.expectEqual(plain.len - 4, v7.len);
    var old = try decode(a, v7);
    defer old.deinit(a);
    try std.testing.expectEqual(null, old.table);
    try std.testing.expectEqualSlices(f32, params, old.params);
}
