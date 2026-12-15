// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A trained model on disk: the input encoding, the spec (layers,
//! activations, loss) and every network's parameters (an ensemble keeps all
//! of them). Little-endian:
//!
//!   "ZNRO", version u32 = 8, raw inputs u32, fourier bands u32, and when
//!   the bands are not 0, the raw columns' lo and hi as f32 (raw each);
//!   then inputs u32, the input grid's h, w, c, d u32 (all 0: no grid),
//!   layers u32, then per layer width u32, activation u32, conv channels
//!   u32 (0: a dense layer), conv patch side u32, patch depth u32, the
//!   patch mask as four u32, low word first (all 0: the whole window), and
//!   whether the block is shared u32 (1; 0: locally connected), whether it
//!   reads a hub u32 (0 or 1); loss u32 (0 mse, 1 softmax groups), groups
//!   u32, then per group start u32 and len u32; networks u32, parameters
//!   per network u32; then the parameters as f32; then u32 1 and a table
//!   encoding (table.zig `Table.write`: how a table with text and empty
//!   fields became the raw inputs), or u32 0 for none. That is version 8.
//!
//! Older files still load: version 7 has no table part, 6 has no hub word (no hubs), 5 no depths (flat: d = kd = 1) and
//! a mask of two u32, 4 also no shared word (every block shared), 3 no
//! masks, 2 no grid and no conv fields, 1 also no encoding part (the
//! identity).

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("../engine/spec.zig");
const Spec = spec_mod.Spec;
const Encoding = @import("../engine/data.zig").Encoding;

const magic = "ZNRO";
const Table = @import("table.zig").Table;
const version: u32 = 8;

pub const Model = struct {
    /// Raw columns → the spec's inputs (owned).
    encoding: Encoding,
    spec: Spec,
    /// `networks` blocks of `spec.paramCount()`.
    params: []f32,
    networks: usize,
    /// Owned copies the spec points into.
    layers: []spec_mod.Layer,
    groups: []spec_mod.Group,
    /// How a table became the encoding's raw columns (owned); null when the
    /// model was trained on plain numbers.
    table: ?Table = null,

    pub fn deinit(m: *Model, gpa: Allocator) void {
        if (m.table) |*t| t.deinit(gpa);
        m.encoding.deinit(gpa);
        gpa.free(m.params);
        gpa.free(m.layers);
        gpa.free(m.groups);
        m.* = undefined;
    }
};

/// The bytes of a model file. `enc.width()` must equal `s.inputs`. Caller
/// frees.
pub fn encode(gpa: Allocator, enc: Encoding, s: Spec, params: []const f32) Allocator.Error![]u8 {
    return encodeFull(gpa, version, enc, s, params, null);
}

/// The same with the table encoding the raw columns came through:
/// `table.width()` must equal `enc.raw`.
pub fn encodeTable(gpa: Allocator, enc: Encoding, s: Spec, params: []const f32, table: *const Table) Allocator.Error![]u8 {
    std.debug.assert(table.width() == enc.raw and table.outputs() == s.outputs());
    return encodeFull(gpa, version, enc, s, params, table);
}

/// The bytes in an older version's format (tests prove old files load).
/// Versions below 3 cannot hold a grid or conv layers.
fn encodeAs(gpa: Allocator, ver: u32, enc: Encoding, s: Spec, params: []const f32) Allocator.Error![]u8 {
    return encodeFull(gpa, ver, enc, s, params, null);
}

fn encodeFull(gpa: Allocator, ver: u32, enc: Encoding, s: Spec, params: []const f32, table: ?*const Table) Allocator.Error![]u8 {
    std.debug.assert(enc.width() == s.inputs);
    std.debug.assert(ver >= 8 or table == null);
    std.debug.assert(ver >= 3 or (s.grid == null and !s.hasConv()));
    if (ver < 4) for (s.layers) |l| if (l.conv) |cv| std.debug.assert(cv.mask == null);
    if (ver < 5) for (s.layers) |l| if (l.conv) |cv| std.debug.assert(cv.shared);
    if (ver < 7) for (s.layers) |l| if (l.conv) |cv| std.debug.assert(!cv.hub);
    if (ver < 6) {
        if (s.grid) |g| std.debug.assert(g.d == 1);
        for (s.layers) |l| if (l.conv) |cv| std.debug.assert(cv.kd == 1 and (cv.mask orelse 0) >> 64 == 0);
    }
    std.debug.assert(ver >= 2 or enc.fourier == 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, magic);
    const put = struct {
        fn u(o: *std.ArrayList(u8), a: Allocator, v: u32) Allocator.Error!void {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            try o.appendSlice(a, &b);
        }
    }.u;
    try put(&out, gpa, ver);
    if (ver >= 2) {
        try put(&out, gpa, enc.raw);
        try put(&out, gpa, enc.fourier);
        if (enc.fourier > 0) {
            for (enc.lo) |v| try put(&out, gpa, @bitCast(v));
            for (enc.hi) |v| try put(&out, gpa, @bitCast(v));
        }
    }
    try put(&out, gpa, s.inputs);
    if (ver >= 3) {
        const g: spec_mod.Grid = s.grid orelse .{ .h = 0, .w = 0, .c = 0, .d = 0 };
        for ([_]u32{ g.h, g.w, g.c }) |v| try put(&out, gpa, v);
        if (ver >= 6) try put(&out, gpa, g.d);
    }
    try put(&out, gpa, @intCast(s.layers.len));
    for (s.layers) |l| {
        try put(&out, gpa, l.width);
        try put(&out, gpa, @backingInt(l.act));
        if (ver >= 3) {
            const cv: spec_mod.Conv = l.conv orelse .{ .channels = 0, .k = 0 };
            try put(&out, gpa, cv.channels);
            try put(&out, gpa, cv.k);
            if (ver >= 6) try put(&out, gpa, cv.kd);
            if (ver >= 4) {
                const m = cv.mask orelse 0;
                const words: u32 = if (ver >= 6) 4 else 2;
                for (0..words) |i| try put(&out, gpa, @truncate(m >> @intCast(32 * i)));
            }
            if (ver >= 5) try put(&out, gpa, @intFromBool(cv.shared));
            if (ver >= 7) try put(&out, gpa, @intFromBool(cv.hub));
        }
    }
    switch (s.loss) {
        .mse => {
            try put(&out, gpa, 0);
            try put(&out, gpa, 0);
        },
        .softmax_groups => |gs| {
            try put(&out, gpa, 1);
            try put(&out, gpa, @intCast(gs.len));
            for (gs) |g| {
                try put(&out, gpa, g.start);
                try put(&out, gpa, g.len);
            }
        },
    }
    const pc = s.paramCount();
    try put(&out, gpa, @intCast(params.len / pc));
    try put(&out, gpa, @intCast(pc));
    for (params) |p| try put(&out, gpa, @bitCast(p));
    if (ver >= 8) {
        try put(&out, gpa, @intFromBool(table != null));
        if (table) |t| try t.write(gpa, &out);
    }
    return out.toOwnedSlice(gpa);
}

pub const DecodeError = error{ NotAModel, BadVersion, Truncated, BadSpec } || Allocator.Error;

/// A model from file bytes. Caller deinits.
pub fn decode(gpa: Allocator, bytes: []const u8) DecodeError!Model {
    if (bytes.len < 8 or !std.mem.eql(u8, bytes[0..4], magic)) return error.NotAModel;
    var at: usize = 4;
    const get = struct {
        fn u(b: []const u8, i: *usize) DecodeError!u32 {
            if (i.* + 4 > b.len) return error.Truncated;
            const v = std.mem.readInt(u32, b[i.*..][0..4], .little);
            i.* += 4;
            return v;
        }
    }.u;
    const ver = try get(bytes, &at);
    if (ver < 1 or ver > version) return error.BadVersion;
    var enc: Encoding = .identity(0);
    var enc_owned = false;
    errdefer if (enc_owned) enc.deinit(gpa);
    if (ver >= 2) {
        enc.raw = try get(bytes, &at);
        enc.fourier = try get(bytes, &at);
        if (enc.fourier > Encoding.max_fourier or enc.raw > 1 << 20) return error.BadSpec;
        if (enc.fourier > 0) {
            enc.lo = try gpa.alloc(f32, enc.raw);
            enc.hi = gpa.alloc(f32, enc.raw) catch |e| {
                gpa.free(enc.lo);
                return e;
            };
            enc_owned = true;
            for (enc.lo) |*v| v.* = @bitCast(try get(bytes, &at));
            for (enc.hi) |*v| v.* = @bitCast(try get(bytes, &at));
        }
    }
    const inputs = try get(bytes, &at);
    if (ver == 1) enc.raw = inputs;
    if (enc.width() != inputs) return error.BadSpec;
    var grid: ?spec_mod.Grid = null;
    if (ver >= 3) {
        var g: spec_mod.Grid = .{ .h = try get(bytes, &at), .w = try get(bytes, &at), .c = try get(bytes, &at) };
        if (ver >= 6) g.d = try get(bytes, &at);
        if (g.h != 0 or g.w != 0 or g.c != 0) grid = g;
    }
    const nl = try get(bytes, &at);
    if (nl == 0 or nl > 64) return error.BadSpec;
    const layers = try gpa.alloc(spec_mod.Layer, nl);
    errdefer gpa.free(layers);
    for (layers) |*l| {
        const width = try get(bytes, &at);
        const act = try get(bytes, &at);
        if (act >= @typeInfo(spec_mod.Activation).@"enum".field_names.len) return error.BadSpec;
        l.* = .{ .width = width, .act = @fromBackingInt(act) };
        if (ver >= 3) {
            const ch = try get(bytes, &at);
            const k = try get(bytes, &at);
            const kd = if (ver >= 6) try get(bytes, &at) else 1;
            var mask: spec_mod.Mask = 0;
            if (ver >= 4) {
                const words: u32 = if (ver >= 6) 4 else 2;
                for (0..words) |i| mask |= @as(spec_mod.Mask, try get(bytes, &at)) << @intCast(32 * i);
            }
            var shared = true;
            if (ver >= 5) {
                const sh = try get(bytes, &at);
                if (sh > 1) return error.BadSpec;
                shared = sh == 1;
            }
            var hub = false;
            if (ver >= 7) {
                const hb = try get(bytes, &at);
                if (hb > 1) return error.BadSpec;
                hub = hb == 1;
            }
            if (ch != 0) l.conv = .{ .channels = ch, .k = k, .kd = kd, .mask = if (mask == 0) null else mask, .shared = shared, .hub = hub };
        }
    }
    const kind = try get(bytes, &at);
    const ng = try get(bytes, &at);
    if (ng > 1024) return error.BadSpec;
    const groups = try gpa.alloc(spec_mod.Group, ng);
    errdefer gpa.free(groups);
    for (groups) |*g| {
        g.start = try get(bytes, &at);
        g.len = try get(bytes, &at);
    }
    const s: Spec = .{ .inputs = inputs, .grid = grid, .layers = layers, .loss = switch (kind) {
        0 => .mse,
        1 => .{ .softmax_groups = groups },
        else => return error.BadSpec,
    } };
    s.validate() catch return error.BadSpec;
    const networks = try get(bytes, &at);
    const pc = try get(bytes, &at);
    if (networks == 0 or pc != s.paramCount()) return error.BadSpec;
    const n = @as(usize, networks) * pc;
    // Compared by division: n * 4 can overflow for a crafted header.
    if (ver < 8 and ((bytes.len - at) % 4 != 0 or (bytes.len - at) / 4 != n)) return error.Truncated;
    if ((bytes.len - at) / 4 < n) return error.Truncated;
    const params = try gpa.alloc(f32, n);
    errdefer gpa.free(params);
    for (params) |*p| p.* = @bitCast(try get(bytes, &at));
    var table: ?Table = null;
    errdefer if (table) |*t| t.deinit(gpa);
    if (ver >= 8) {
        switch (try get(bytes, &at)) {
            0 => {},
            1 => {
                table = try Table.read(gpa, bytes, &at);
                if (table.?.width() != enc.raw or table.?.outputs() != s.outputs()) return error.BadSpec;
            },
            else => return error.BadSpec,
        }
        if (at != bytes.len) return error.BadSpec;
    }
    return .{ .encoding = enc, .spec = s, .params = params, .networks = networks, .layers = layers, .groups = groups, .table = table };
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
    const data = @import("../engine/data.zig");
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
