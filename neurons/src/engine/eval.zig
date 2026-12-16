// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Using a trained network: its loss on data it did not train on, the best
//! network of a population by that loss, and outputs as probabilities.
//! Works on any backend's parameters (read them back with
//! `Trainer.readParams`), on the CPU.
//!
//! Added because zweave's recognition network needed all three; nothing here
//! is specific to zweave (plans/zarbor/archive/neurons-PLAN-2026-11-30.md, "What users taught it").

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const cpu = @import("cpu.zig");
const rowmath = @import("rowmath.zig");

/// Mean loss of one network over `rows` rows, the same loss training
/// minimises. Caller frees nothing; `gpa` is used for scratch.
pub fn loss(gpa: Allocator, s: Spec, params: []const f32, x: []const f32, y: []const f32, rows: usize) Allocator.Error!f32 {
    const n_out = s.outputs();
    const acts = try gpa.alloc(f32, s.totalWidth());
    defer gpa.free(acts);
    const out = try gpa.alloc(f32, n_out);
    defer gpa.free(out);
    var total: f64 = 0;
    for (0..rows) |r| {
        cpu.forward(s, params, x[r * s.inputs ..][0..s.inputs], 1, out, acts);
        // Each row's loss in f32 (as training computes it), summed in f64.
        total += rowmath.Ops(f32).rowLoss(s, out, y[r * n_out ..][0..n_out]);
    }
    return @floatCast(total / @as(f64, @floatFromInt(@max(rows, 1))));
}

/// The network of a population (P blocks of parameters) with the lowest
/// loss on the given rows, and that loss.
pub fn best(gpa: Allocator, s: Spec, params_all: []const f32, x: []const f32, y: []const f32, rows: usize) Allocator.Error!struct { index: usize, loss: f32 } {
    const pc = s.paramCount();
    std.debug.assert(params_all.len % pc == 0 and params_all.len > 0);
    var bi: usize = 0;
    var bl: f32 = std.math.inf(f32);
    for (0..params_all.len / pc) |p| {
        const l = try loss(gpa, s, params_all[p * pc ..][0..pc], x, y, rows);
        // NaN never wins.
        if (l < bl) {
            bi = p;
            bl = l;
        }
    }
    return .{ .index = bi, .loss = bl };
}

/// Turns one row of raw outputs into probabilities, group by group (outputs
/// outside every group are left as they are). For a `softmax_groups` spec.
pub fn softmaxGroups(s: Spec, out: []f32) void {
    for (s.loss.softmax_groups) |g| {
        const z = out[g.start..][0..g.len];
        const lse = logSumExp(z);
        for (z) |*v| v.* = @exp(v.* - lse);
    }
}

/// An ensemble's answer for `rows` rows: the average over the population's
/// networks (P blocks of parameters). For a softmax spec the members'
/// probabilities are averaged, so `out` holds probabilities; otherwise the
/// raw outputs are. `out` is rows × outputs.
pub fn predictMean(gpa: Allocator, s: Spec, params_all: []const f32, x: []const f32, rows: usize, out: []f32) Allocator.Error!void {
    const pc = s.paramCount();
    std.debug.assert(params_all.len % pc == 0 and params_all.len > 0);
    const pop = params_all.len / pc;
    const n_out = s.outputs();
    std.debug.assert(out.len == rows * n_out);
    const acts = try gpa.alloc(f32, s.totalWidth());
    defer gpa.free(acts);
    const one = try gpa.alloc(f32, n_out);
    defer gpa.free(one);
    @memset(out, 0);
    const inv = 1 / @as(f32, @floatFromInt(pop));
    for (0..rows) |r| {
        const o = out[r * n_out ..][0..n_out];
        for (0..pop) |p| {
            cpu.forward(s, params_all[p * pc ..][0..pc], x[r * s.inputs ..][0..s.inputs], 1, one, acts);
            if (s.loss == .softmax_groups) softmaxGroups(s, one);
            for (o, one) |*a, b| a.* += b * inv;
        }
    }
}

const logSumExp = rowmath.Ops(f32).logSumExp;
