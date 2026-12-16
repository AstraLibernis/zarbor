// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! One trainer type over the backends, so a caller writes one code path and
//! lets a measurement (`placement.Trial.choose`, or `zneuro.runner` for many
//! runs) or a flag pick where it runs. `setEvalData` / `evalLoss` score rows
//! where the trainer runs.

const std = @import("std");
const Allocator = std.mem.Allocator;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const cpu = @import("cpu.zig");
const vk_trainer = @import("vk_trainer.zig");
const vulkan = @import("vulkan.zig");
const eval = @import("eval.zig");

pub const Backend = enum { cpu, vk };

pub const Options = struct {
    backend: Backend,
    /// CPU backend: the pool to run on (borrowed); null = calling thread only.
    pool: ?*cpu.Pool = null,
    /// Vulkan backend: the device (borrowed).
    device: ?*vulkan.Device = null,
    adam: spec_mod.Adam = .{},
    /// All networks start from the same parameters (network 0's), so they
    /// differ only in their learning rates. Off: each starts from its own
    /// seed. A learning-rate sweep needs it on, or it compares starting
    /// points instead of rates (zneuro.sweep found this).
    same_start: bool = false,
};

pub const Trainer = union(Backend) {
    cpu: cpu.Trainer,
    vk: vk_trainer.Trainer,

    /// Network p starts from `spec.initParams(seed + p)` and learns at `lr[p]`.
    pub fn init(gpa: Allocator, io: std.Io, s: Spec, lr: []const f32, seed: u64, opts: Options) !Trainer {
        var t: Trainer = switch (opts.backend) {
            .cpu => .{ .cpu = try .init(gpa, s, lr, seed, opts.adam, opts.pool) },
            .vk => .{ .vk = try .init(gpa, io, opts.device orelse return error.NoDevice, s, lr, seed, opts.adam) },
        };
        if (opts.same_start) {
            errdefer t.deinit();
            switch (t) {
                .cpu => |*b| b.sameStart(),
                .vk => |*b| try b.sameStart(),
            }
        }
        return t;
    }

    pub fn deinit(t: *Trainer) void {
        switch (t.*) {
            inline else => |*b| b.deinit(),
        }
    }

    pub fn spec(t: *const Trainer) Spec {
        return switch (t.*) {
            inline else => |b| b.spec,
        };
    }

    pub fn population(t: *const Trainer) usize {
        return switch (t.*) {
            inline else => |b| b.pop,
        };
    }

    /// New learning rates, one per network, from the next step on (for
    /// schedules). The trainer keeps no record of the old ones.
    pub fn setLr(t: *Trainer, lr: []const f32) !void {
        switch (t.*) {
            .cpu => |*b| {
                std.debug.assert(lr.len == b.pop);
                @memcpy(b.lr, lr);
            },
            .vk => |*b| try b.setLr(lr),
        }
    }

    /// The CPU backend borrows the data; the card copies it.
    pub fn setData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        switch (t.*) {
            .cpu => |*b| b.setData(x, y, rows),
            .vk => |*b| try b.setData(x, y, rows),
        }
    }

    /// `steps` steps of `batch` rows; `last_loss` gets each network's loss
    /// on the last one (NaN when `steps` is 0: there was no step).
    pub fn train(t: *Trainer, steps: usize, batch: usize, last_loss: []f32) !void {
        if (steps == 0) {
            @memset(last_loss, std.math.nan(f32));
            return;
        }
        switch (t.*) {
            inline else => |*b| try b.train(steps, batch, last_loss),
        }
    }

    /// The rows `evalLoss` scores (held-back rows, say). The CPU backend
    /// borrows them (keep them alive); the card copies them.
    pub fn setEvalData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        std.debug.assert(rows > 0);
        switch (t.*) {
            .cpu => |*b| {
                b.eval_x = x;
                b.eval_y = y;
                b.eval_rows = rows;
            },
            .vk => |*b| try b.setEvalData(x, y, rows),
        }
    }

    /// Every network's mean loss over the `setEvalData` rows (the loss
    /// training minimises, no dropout) into `out` (length P), where the
    /// trainer runs: on the card nothing comes back but one loss per row;
    /// on the CPU the rows are split over the pool. Measured 2026-11-25:
    /// scoring held-back rows on one CPU thread took over half of a card
    /// run's time.
    pub fn evalLoss(t: *Trainer, out: []f32) !void {
        switch (t.*) {
            .cpu => |*b| try cpuEvalLoss(b, out),
            .vk => |*b| try b.evalLoss(out),
        }
    }

    /// Every network's parameters, P blocks of `spec().paramCount()`.
    pub fn readParams(t: *Trainer, out: []f32) !void {
        switch (t.*) {
            .cpu => |*b| @memcpy(out, b.params),
            .vk => |*b| try b.readParams(out),
        }
    }

    /// The trainer's whole learning state: every network's parameters, the
    /// optimiser's two running averages, and its step count. Taking one and
    /// restoring it later puts the trainer back exactly (same next steps),
    /// on either backend. Used for keeping the best point of a run (early
    /// stopping) and for refusing a worse network (a ratchet). Caller owns
    /// the state: `deinit` it.
    pub fn snapshot(t: *Trainer, gpa: Allocator) !State {
        const n = t.population() * t.spec().paramCount();
        var st: State = .{ .params = try gpa.alloc(f32, n), .m = &.{}, .v = &.{}, .step = 0 };
        errdefer gpa.free(st.params);
        st.m = try gpa.alloc(f32, n);
        errdefer gpa.free(st.m);
        st.v = try gpa.alloc(f32, n);
        errdefer gpa.free(st.v);
        try t.save(&st);
        return st;
    }

    /// Overwrites an existing state (same trainer shape) without allocating.
    pub fn save(t: *Trainer, st: *State) !void {
        switch (t.*) {
            .cpu => |*b| {
                @memcpy(st.params, b.params);
                @memcpy(st.m, b.m);
                @memcpy(st.v, b.v);
                st.step = b.t;
            },
            .vk => |*b| try b.saveState(st.params, st.m, st.v, &st.step),
        }
    }

    /// Puts a saved state back.
    pub fn restore(t: *Trainer, st: *const State) !void {
        switch (t.*) {
            .cpu => |*b| {
                @memcpy(b.params, st.params);
                @memcpy(b.m, st.m);
                @memcpy(b.v, st.v);
                b.t = st.step;
            },
            .vk => |*b| try b.restoreState(st.params, st.m, st.v, st.step),
        }
    }
};

/// Pieces each network's scoring rows are cut into, whatever the thread
/// count, so the sum is added in the same order every run.
const eval_pieces = 32;

fn cpuEvalLoss(b: *cpu.Trainer, out: []f32) !void {
    std.debug.assert(out.len == b.pop and b.eval_rows > 0);
    // usize, not the narrow type @min gives with a constant (u6 here):
    // np * pieces in u7 wrapped to 0 tasks at 4 networks in ReleaseFast,
    // so every held-back loss read 0.
    const pieces: usize = @min(eval_pieces, b.eval_rows);
    var sums: [eval_pieces * 64]f64 = undefined;
    // Populations past 64 networks score in groups of 64.
    var p0: usize = 0;
    while (p0 < b.pop) : (p0 += 64) {
        const np: usize = @min(64, b.pop - p0);
        const Ctx = struct {
            b: *cpu.Trainer,
            p0: usize,
            pieces: usize,
            sums: []f64,
            failed: std.atomic.Value(bool) = .init(false),

            fn task(ctx_ptr: *anyopaque, _: usize, start: usize, end: usize) void {
                const c: *@This() = @ptrCast(@alignCast(ctx_ptr));
                for (start..end) |i| c.one(i) catch {
                    c.failed.store(true, .monotonic);
                };
            }
            fn one(c: *@This(), i: usize) !void {
                const tr = c.b;
                const s = tr.spec;
                const p = c.p0 + i / c.pieces;
                const piece = i % c.pieces;
                const r0 = tr.eval_rows * piece / c.pieces;
                const r1 = tr.eval_rows * (piece + 1) / c.pieces;
                const n = r1 - r0;
                // Thread-safe scratch: tasks run on pool workers.
                const mean = try eval.loss(std.heap.smp_allocator, s, tr.params[p * tr.pc ..][0..tr.pc], tr.eval_x[r0 * s.inputs ..][0 .. n * s.inputs], tr.eval_y[r0 * s.outputs() ..][0 .. n * s.outputs()], n);
                c.sums[i] = @as(f64, mean) * @as(f64, @floatFromInt(n));
            }
        };
        var ctx: Ctx = .{ .b = b, .p0 = p0, .pieces = pieces, .sums = sums[0 .. np * pieces] };
        if (b.pool) |pl| pl.parallelFor(np * pieces, &ctx, Ctx.task, 1) else Ctx.task(&ctx, 0, 0, np * pieces);
        if (ctx.failed.load(.monotonic)) return error.OutOfMemory;
        for (0..np) |k| {
            var sum: f64 = 0;
            for (ctx.sums[k * pieces ..][0..pieces]) |v| sum += v;
            out[p0 + k] = @floatCast(sum / @as(f64, @floatFromInt(b.eval_rows)));
        }
    }
}

pub const State = struct {
    params: []f32,
    m: []f32,
    v: []f32,
    step: u32,

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.params);
        gpa.free(st.m);
        gpa.free(st.v);
        st.* = undefined;
    }
};
