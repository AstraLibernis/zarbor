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
pub const version: u32 = 8;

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

pub fn encodeFull(gpa: Allocator, ver: u32, enc: Encoding, s: Spec, params: []const f32, table: ?*const Table) Allocator.Error![]u8 {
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
