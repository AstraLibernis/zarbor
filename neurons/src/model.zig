// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A trained model on disk: the input encoding, the spec (layers,
//! activations, loss) and every network's parameters (an ensemble keeps all
//! of them). Little-endian:
//!
//!   "ZNRO", version u32 = 2, raw inputs u32, fourier bands u32, and when
//!   the bands are not 0, the raw columns' lo and hi as f32 (raw each);
//!   then inputs u32, layers u32, then per layer width u32 and activation
//!   u32; loss u32 (0 mse, 1 softmax groups), groups u32, then per group
//!   start u32 and len u32; networks u32, parameters per network u32; then
//!   the parameters as f32.
//!
//! Version 1 files (no encoding part) still load, with the identity
//! encoding.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const Encoding = @import("data.zig").Encoding;

const magic = "ZNRO";
const version: u32 = 2;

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

    pub fn deinit(m: *Model, gpa: Allocator) void {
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
    std.debug.assert(enc.width() == s.inputs);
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
    try put(&out, gpa, version);
    try put(&out, gpa, enc.raw);
    try put(&out, gpa, enc.fourier);
    if (enc.fourier > 0) {
        for (enc.lo) |v| try put(&out, gpa, @bitCast(v));
        for (enc.hi) |v| try put(&out, gpa, @bitCast(v));
    }
    try put(&out, gpa, s.inputs);
    try put(&out, gpa, @intCast(s.layers.len));
    for (s.layers) |l| {
        try put(&out, gpa, l.width);
        try put(&out, gpa, @backingInt(l.act));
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
    if (ver != 1 and ver != 2) return error.BadVersion;
    var enc: Encoding = .identity(0);
    var enc_owned = false;
    errdefer if (enc_owned) enc.deinit(gpa);
    if (ver == 2) {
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
    const nl = try get(bytes, &at);
    if (nl == 0 or nl > 64) return error.BadSpec;
    const layers = try gpa.alloc(spec_mod.Layer, nl);
    errdefer gpa.free(layers);
    for (layers) |*l| {
        l.width = try get(bytes, &at);
        const act = try get(bytes, &at);
        if (act >= @typeInfo(spec_mod.Activation).@"enum".field_names.len) return error.BadSpec;
        l.act = @fromBackingInt(act);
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
    const s: Spec = .{ .inputs = inputs, .layers = layers, .loss = switch (kind) {
        0 => .mse,
        1 => .{ .softmax_groups = groups },
        else => return error.BadSpec,
    } };
    s.validate() catch return error.BadSpec;
    const networks = try get(bytes, &at);
    const pc = try get(bytes, &at);
    if (networks == 0 or pc != s.paramCount()) return error.BadSpec;
    const n = @as(usize, networks) * pc;
    if (at + n * 4 != bytes.len) return error.Truncated;
    const params = try gpa.alloc(f32, n);
    for (params) |*p| p.* = @bitCast(try get(bytes, &at));
    return .{ .encoding = enc, .spec = s, .params = params, .networks = networks, .layers = layers, .groups = groups };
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

    // A version 1 file (no encoding part) loads with the identity encoding.
    var v1: std.ArrayList(u8) = .empty;
    defer v1.deinit(a);
    try v1.appendSlice(a, "ZNRO");
    var one: [4]u8 = undefined;
    std.mem.writeInt(u32, &one, 1, .little);
    try v1.appendSlice(a, &one);
    try v1.appendSlice(a, bytes[16..]);
    var old = try decode(a, v1.items);
    defer old.deinit(a);
    try std.testing.expectEqual(3, old.encoding.raw);
    try std.testing.expectEqualSlices(f32, params, old.params);
}

test "a model keeps its Fourier encoding" {
    const a = std.testing.allocator;
    const data = @import("data.zig");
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
