// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! A trained model on disk: the spec (layers, activations, loss) and every
//! network's parameters (an ensemble keeps all of them). Little-endian:
//!
//!   "ZNRO", version u32 = 1, inputs u32, layers u32, then per layer width
//!   u32 and activation u32; loss u32 (0 mse, 1 softmax groups), groups u32,
//!   then per group start u32 and len u32; networks u32, parameters per
//!   network u32; then the parameters as f32.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;

const magic = "ZNRO";
const version: u32 = 1;

pub const Model = struct {
    spec: Spec,
    /// `networks` blocks of `spec.paramCount()`.
    params: []f32,
    networks: usize,
    /// Owned copies the spec points into.
    layers: []spec_mod.Layer,
    groups: []spec_mod.Group,

    pub fn deinit(m: *Model, gpa: Allocator) void {
        gpa.free(m.params);
        gpa.free(m.layers);
        gpa.free(m.groups);
        m.* = undefined;
    }
};

/// The bytes of a model file. Caller frees.
pub fn encode(gpa: Allocator, s: Spec, params: []const f32) Allocator.Error![]u8 {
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
    if (try get(bytes, &at) != version) return error.BadVersion;
    const inputs = try get(bytes, &at);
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
    return .{ .spec = s, .params = params, .networks = networks, .layers = layers, .groups = groups };
}

test "a model survives encode and decode exactly, softmax groups and all" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 3, .layers = &.{ .{ .width = 4, .act = .relu }, .{ .width = 5, .act = .identity } }, .loss = .{ .softmax_groups = &.{ .{ .start = 0, .len = 3 }, .{ .start = 3, .len = 2 } } } };
    const pc = s.paramCount();
    const params = try a.alloc(f32, 2 * pc);
    defer a.free(params);
    spec_mod.initParams(s, 1, params[0..pc]);
    spec_mod.initParams(s, 2, params[pc..]);
    const bytes = try encode(a, s, params);
    defer a.free(bytes);
    var m = try decode(a, bytes);
    defer m.deinit(a);
    try std.testing.expectEqual(2, m.networks);
    try std.testing.expectEqual(s.inputs, m.spec.inputs);
    try std.testing.expectEqual(s.layers[0].act, m.spec.layers[0].act);
    try std.testing.expectEqual(2, m.spec.loss.softmax_groups.len);
    try std.testing.expectEqualSlices(f32, params, m.params);
    // A cut-short file is refused, not misread.
    try std.testing.expectError(error.Truncated, decode(a, bytes[0 .. bytes.len - 4]));
    try std.testing.expectError(error.NotAModel, decode(a, "nope"));
}
