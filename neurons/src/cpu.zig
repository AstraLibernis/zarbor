// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The fast CPU backend. Same semantics as `reference.zig` (same rows per
//! step, batch-mean gradient, same Adam formula); faster because
//! - inner loops are explicit vectors (Zig leaves float loops scalar, and
//!   explicit 16-wide code was 6-12x faster in zstrata-bench M4-M6), with
//!   four running sums in dot products;
//! - a step is split into tasks, one per (network, chunk of rows), on
//!   zstrata's pool. Each task writes its own partial gradient; a second pass
//!   adds the partials in chunk order and applies Adam. The chunking does not
//!   depend on the thread count, so results are bit-identical at any thread
//!   count. They differ from the reference only in the order of additions.

const std = @import("std");
const Allocator = std.mem.Allocator;
pub const Pool = @import("pool").Pool;
const simd = @import("simd.zig");
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const conv = @import("conv.zig");

const n = simd.width(f32);
const V = @Vector(n, f32);

/// Rows per task. Fixed, so the reduction order never depends on threads.
pub const chunk_rows = 16;
/// Parameters per Adam task.
const adam_piece = 4096;

inline fn load(s: []const f32, i: usize) V {
    return s[i..][0..n].*;
}

/// sum a[i] * b[i]
fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc: [4]V = @splat(@as(V, @splat(0)));
    var i: usize = 0;
    while (i + 4 * n <= a.len) : (i += 4 * n) {
        inline for (0..4) |q| acc[q] = simd.mulAdd(V, load(a, i + q * n), load(b, i + q * n), acc[q]);
    }
    while (i + n <= a.len) : (i += n) acc[0] = simd.mulAdd(V, load(a, i), load(b, i), acc[0]);
    var s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// y += s * x
fn axpy(y: []f32, s: f32, x: []const f32) void {
    std.debug.assert(x.len == y.len);
    const sv: V = @splat(s);
    var i: usize = 0;
    while (i + n <= x.len) : (i += n) y[i..][0..n].* = simd.mulAdd(V, sv, load(x, i), load(y, i));
    while (i < x.len) : (i += 1) y[i] += s * x[i];
}

fn act(a: spec_mod.Activation, z: f32) f32 {
    return switch (a) {
        .identity => z,
        .relu => @max(z, 0),
        .tanh => std.math.tanh(z),
        .leaky_relu => if (z > 0) z else spec_mod.leaky_slope * z,
        .sigmoid => 1 / (1 + @exp(-z)),
        .softplus => @max(z, 0) + @log(1 + @exp(-@abs(z))),
        .elu => if (z > 0) z else @exp(z) - 1,
    };
}

/// Derivative of the activation, in terms of its output (as the reference).
fn actGrad(a: spec_mod.Activation, out: f32) f32 {
    return switch (a) {
        .identity => 1,
        .relu => if (out > 0) 1 else 0,
        .tanh => 1 - out * out,
        .leaky_relu => if (out > 0) 1 else spec_mod.leaky_slope,
        .sigmoid => out * (1 - out),
        .softplus => 1 - @exp(-out),
        .elu => if (out > 0) 1 else out + 1,
    };
}

fn logSumExp(z: []const f32) f32 {
    var m = z[0];
    for (z) |v| m = @max(m, v);
    var s: f32 = 0;
    for (z) |v| s += @exp(v - m);
    return m + @log(s);
}

pub const Trainer = struct {
    gpa: Allocator,
    spec: Spec,
    pop: usize,
    pc: usize,
    params: []f32,
    m: []f32,
    v: []f32,
    lr: []f32,
    adam_cfg: spec_mod.Adam,
    seed: u64,
    t: u32 = 0,
    /// Borrowed; null runs everything on the calling thread.
    pool: ?*Pool,
    x: []const f32 = &.{},
    y: []const f32 = &.{},
    rows: usize = 0,
    /// The rows `Trainer.evalLoss` (trainer.zig) scores; borrowed.
    eval_x: []const f32 = &.{},
    eval_y: []const f32 = &.{},
    eval_rows: usize = 0,
    /// Sized for the last batch size used.
    batch: usize = 0,
    n_chunks: usize = 0,
    partial: []f32 = &.{},
    partial_loss: []f32 = &.{},
    /// Per worker: activations and deltas for one chunk of rows.
    scratch: []f32 = &.{},
    scratch_per_worker: usize = 0,

    pub fn init(gpa: Allocator, s: Spec, lr: []const f32, seed: u64, cfg: spec_mod.Adam, pool: ?*Pool) !Trainer {
        try s.validate();
        try cfg.check();
        const pc = s.paramCount();
        const pop = lr.len;
        const params = try gpa.alloc(f32, pop * pc);
        errdefer gpa.free(params);
        const m = try gpa.alloc(f32, pop * pc);
        errdefer gpa.free(m);
        const v = try gpa.alloc(f32, pop * pc);
        errdefer gpa.free(v);
        const lrs = try gpa.dupe(f32, lr);
        errdefer gpa.free(lrs);
        @memset(m, 0);
        @memset(v, 0);
        for (0..pop) |p| spec_mod.initParams(s, seed + p, params[p * pc ..][0..pc]);
        const workers = if (pool) |pl| pl.workerCount() else 1;
        const per_worker = 2 * chunk_rows * s.totalWidth();
        const scratch = try gpa.alloc(f32, workers * per_worker);
        return .{ .gpa = gpa, .spec = s, .pop = pop, .pc = pc, .params = params, .m = m, .v = v, .lr = lrs, .adam_cfg = cfg, .seed = seed, .pool = pool, .scratch = scratch, .scratch_per_worker = per_worker };
    }

    pub fn deinit(t: *Trainer) void {
        for ([_][]f32{ t.params, t.m, t.v, t.lr, t.partial, t.partial_loss, t.scratch }) |b| t.gpa.free(b);
        t.* = undefined;
    }

    /// Every network starts from network 0's parameters (before training),
    /// so the members of a population differ only in their learning rates.
    pub fn sameStart(t: *Trainer) void {
        std.debug.assert(t.t == 0);
        for (1..t.pop) |p| @memcpy(t.params[p * t.pc ..][0..t.pc], t.params[0..t.pc]);
    }

    /// Borrowed: the data must outlive the training calls.
    pub fn setData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) void {
        std.debug.assert(x.len == rows * t.spec.inputs and y.len == rows * t.spec.outputs());
        t.x = x;
        t.y = y;
        t.rows = rows;
    }

    fn sizeFor(t: *Trainer, batch: usize) Allocator.Error!void {
        if (batch == t.batch) return;
        const chunks = (batch + chunk_rows - 1) / chunk_rows;
        const partial = try t.gpa.alloc(f32, t.pop * chunks * t.pc);
        errdefer t.gpa.free(partial);
        const pl = try t.gpa.alloc(f32, t.pop * chunks);
        t.gpa.free(t.partial);
        t.gpa.free(t.partial_loss);
        t.partial = partial;
        t.partial_loss = pl;
        t.batch = batch;
        t.n_chunks = chunks;
    }

    /// Runs `steps` Adam steps on batches of `batch` rows; the last step's
    /// mean batch loss per network goes to `last_loss` (length P).
    pub fn train(t: *Trainer, steps: usize, batch: usize, last_loss: []f32) Allocator.Error!void {
        std.debug.assert(t.rows > 0 and batch > 0 and last_loss.len == t.pop);
        try t.sizeFor(batch);
        for (0..steps) |_| {
            t.run(t.pop * t.n_chunks, gradTask, 1);
            t.t += 1;
            t.run(t.pop * ((t.pc + adam_piece - 1) / adam_piece), adamTask, 1);
        }
        const inv = 1 / @as(f32, @floatFromInt(batch));
        for (last_loss, 0..) |*l, p| {
            var s: f32 = 0;
            for (t.partial_loss[p * t.n_chunks ..][0..t.n_chunks]) |x| s += x;
            l.* = s * inv;
        }
    }

    fn run(t: *Trainer, total: usize, comptime task: fn (*Trainer, usize, usize) void, min_chunk: usize) void {
        const Wrap = struct {
            fn call(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
                const self: *Trainer = @ptrCast(@alignCast(ctx));
                for (begin..end) |i| task(self, worker, i);
            }
        };
        if (t.pool) |pl| {
            pl.parallelFor(total, t, Wrap.call, min_chunk);
        } else {
            Wrap.call(t, 0, 0, total);
        }
    }

    /// Forward and backward for network p, rows of chunk c of this step.
    fn gradTask(t: *Trainer, worker: usize, item: usize) void {
        const s = t.spec;
        const p = item / t.n_chunks;
        const c = item % t.n_chunks;
        const params = t.params[p * t.pc ..][0..t.pc];
        const g = t.partial[(p * t.n_chunks + c) * t.pc ..][0..t.pc];
        @memset(g, 0);
        const first = c * chunk_rows;
        const count: usize = @min(chunk_rows, t.batch - first); // usize: @min with a constant narrows to u5
        const tw = s.totalWidth();
        const scratch = t.scratch[worker * t.scratch_per_worker ..][0..t.scratch_per_worker];
        // Layer l of row j lives at acts[j * tw + start(l)].
        const acts = scratch[0 .. chunk_rows * tw];
        const deltas = scratch[chunk_rows * tw ..][0 .. chunk_rows * tw];
        const n_out = s.outputs();
        var loss: f32 = 0;
        // gradTask runs before t.t counts this step: t.t is its batch number.
        const drop: spec_mod.Drop = .of(t.adam_cfg, t.seed, p, t.t);
        const scale = drop.scale;

        var row_index: [chunk_rows]usize = undefined;
        for (0..count) |j| row_index[j] = @intCast((@as(u64, t.t) * t.batch + first + j) % t.rows);

        for (0..count) |j| {
            const xr = t.x[row_index[j] * s.inputs ..][0..s.inputs];
            var in: []const f32 = xr;
            var at: usize = 0;
            for (s.layers, 0..) |layer, l| {
                const n_in = s.fanIn(l);
                const w = params[s.weightOffset(l)..];
                const b = params[s.biasOffset(l)..];
                const out = acts[j * tw + at ..][0..layer.width];
                if (layer.conv) |cv| {
                    conv.forward(f32, s.gridIn(l), cv, w, b, in, out);
                    for (out) |*o| o.* = act(layer.act, o.*);
                } else for (out, 0..) |*o, k| {
                    o.* = act(layer.act, b[k] + dot(w[k * n_in ..][0..n_in], in));
                }
                if (drop.threshold != 0 and l + 1 < s.layers.len) {
                    const row: u32 = @intCast(first + j);
                    for (out, 0..) |*o, k| o.* = if (drop.keep(row, @intCast(at + k))) o.* * scale else 0;
                }
                in = out;
                at += layer.width;
            }
            const out = acts[j * tw + tw - n_out ..][0..n_out];
            const yr = t.y[row_index[j] * n_out ..][0..n_out];
            const d_out = deltas[j * tw + tw - n_out ..][0..n_out];
            switch (s.loss) {
                .mse => for (d_out, out, yr) |*d, a, target| {
                    loss += 0.5 * (a - target) * (a - target);
                    d.* = (a - target) * actGrad(s.layers[s.layers.len - 1].act, a);
                },
                .softmax_groups => |groups| {
                    @memset(d_out, 0);
                    for (groups) |grp| {
                        const z = out[grp.start..][0..grp.len];
                        const ys = yr[grp.start..][0..grp.len];
                        const lse = logSumExp(z);
                        var ysum: f32 = 0;
                        for (z, ys) |zi, target| {
                            loss -= target * (zi - lse);
                            ysum += target;
                        }
                        for (d_out[grp.start..][0..grp.len], z, ys) |*d, zi, target| d.* = @exp(zi - lse) * ysum - target;
                    }
                },
            }
        }

        // Backward, layer by layer over the chunk's rows.
        var l = s.layers.len;
        var at = tw - n_out;
        while (l > 0) {
            l -= 1;
            const width = s.layers[l].width;
            const n_in = s.fanIn(l);
            const gw = g[s.weightOffset(l)..];
            const gb = g[s.biasOffset(l)..];
            const w = params[s.weightOffset(l)..];
            if (s.layers[l].conv) |cv| {
                // One pass per row: weights, biases and the sums for the
                // layer below (unscaled, as the dense path: Adam divides by
                // the batch).
                for (0..count) |j| {
                    const d = deltas[j * tw + at ..][0..width];
                    const in = if (l == 0) t.x[row_index[j] * s.inputs ..][0..s.inputs] else acts[j * tw + at - n_in ..][0..n_in];
                    const d_in: ?[]f32 = if (l == 0) null else deltas[j * tw + at - n_in ..][0..n_in];
                    conv.backward(f32, s.gridIn(l), cv, w, in, d, 1, gw, gb, d_in);
                }
            } else for (0..count) |j| {
                const d = deltas[j * tw + at ..][0..width];
                const in = if (l == 0) t.x[row_index[j] * s.inputs ..][0..s.inputs] else acts[j * tw + at - n_in ..][0..n_in];
                for (d, 0..) |dk, k| {
                    axpy(gw[k * n_in ..][0..n_in], dk, in);
                    gb[k] += dk;
                }
            }
            if (l == 0) break;
            const below = s.layers[l - 1].act;
            for (0..count) |j| {
                const d = deltas[j * tw + at ..][0..width];
                const d_in = deltas[j * tw + at - n_in ..][0..n_in];
                const a_in = acts[j * tw + at - n_in ..][0..n_in];
                if (s.layers[l].conv == null) {
                    @memset(d_in, 0);
                    for (d, 0..) |dk, k| axpy(d_in, dk, w[k * n_in ..][0..n_in]);
                }
                if (drop.threshold == 0) {
                    for (d_in, a_in) |*di, a| di.* *= actGrad(below, a);
                } else {
                    // Stored outputs carry the mask and the scale (as in the
                    // reference).
                    const row: u32 = @intCast(first + j);
                    for (d_in, a_in, 0..) |*di, a, i| {
                        di.* = if (drop.keep(row, @intCast(at - n_in + i))) di.* * actGrad(below, a / scale) * scale else 0;
                    }
                }
            }
            at -= n_in;
        }
        t.partial_loss[p * t.n_chunks + c] = loss;
    }

    /// Adds the chunk partials (in chunk order), scales to the batch mean,
    /// and applies Adam, for one piece of one network's parameters.
    fn adamTask(t: *Trainer, worker: usize, item: usize) void {
        _ = worker;
        const pieces = (t.pc + adam_piece - 1) / adam_piece;
        const p = item / pieces;
        const lo = (item % pieces) * adam_piece;
        const hi = @min(lo + adam_piece, t.pc);
        const cfg = t.adam_cfg;
        const tf: f32 = @floatFromInt(t.t);
        const c1: f32 = 1 / (1 - std.math.pow(f32, cfg.beta1, tf));
        const c2: f32 = 1 / (1 - std.math.pow(f32, cfg.beta2, tf));
        const inv: f32 = 1 / @as(f32, @floatFromInt(t.batch));
        const lr = t.lr[p];
        const base = p * t.pc;
        const parts = t.partial[p * t.n_chunks * t.pc ..];
        const b1: V = @splat(cfg.beta1);
        const b2: V = @splat(cfg.beta2);
        const r1: V = @splat(1 - cfg.beta1);
        const r2: V = @splat(1 - cfg.beta2);
        const c1v: V = @splat(c1);
        const c2v: V = @splat(c2);
        const lrv: V = @splat(lr);
        const epsv: V = @splat(cfg.eps);
        const invv: V = @splat(inv);
        const wdv: V = @splat(cfg.weight_decay);
        const mov: V = @splat(cfg.momentum);
        var i = lo;
        while (i + n <= hi) : (i += n) {
            var gsum: V = @splat(0);
            for (0..t.n_chunks) |c| gsum += load(parts, c * t.pc + i);
            const g = gsum * invv;
            const w = load(t.params, base + i);
            const step = switch (cfg.method) {
                .adam => blk: {
                    const mm = b1 * load(t.m, base + i) + r1 * g;
                    const vv = b2 * load(t.v, base + i) + r2 * g * g;
                    t.m[base + i ..][0..n].* = mm;
                    t.v[base + i ..][0..n].* = vv;
                    break :blk (mm * c1v) / (@sqrt(vv * c2v) + epsv);
                },
                .momentum => blk: {
                    const mm = mov * load(t.m, base + i) + g;
                    t.m[base + i ..][0..n].* = mm;
                    break :blk mm;
                },
            };
            t.params[base + i ..][0..n].* = w - lrv * (step + wdv * w);
        }
        while (i < hi) : (i += 1) {
            var gsum: f32 = 0;
            for (0..t.n_chunks) |c| gsum += parts[c * t.pc + i];
            const g = gsum * inv;
            const w = t.params[base + i];
            const step = switch (cfg.method) {
                .adam => blk: {
                    const mm = cfg.beta1 * t.m[base + i] + (1 - cfg.beta1) * g;
                    const vv = cfg.beta2 * t.v[base + i] + (1 - cfg.beta2) * g * g;
                    t.m[base + i] = mm;
                    t.v[base + i] = vv;
                    break :blk (mm * c1) / (@sqrt(vv * c2) + cfg.eps);
                },
                .momentum => blk: {
                    const mm = cfg.momentum * t.m[base + i] + g;
                    t.m[base + i] = mm;
                    break :blk mm;
                },
            };
            t.params[base + i] = w - lr * (step + cfg.weight_decay * w);
        }
    }

    /// Network p's gradient of the last step (the chunk partials added in
    /// chunk order, as Adam saw them). Adam hides a gradient's scale, so
    /// tests check it directly.
    pub fn lastGrad(t: *const Trainer, p: usize, out: []f32) void {
        std.debug.assert(out.len == t.pc and t.n_chunks > 0);
        const inv: f32 = 1 / @as(f32, @floatFromInt(t.batch));
        const parts = t.partial[p * t.n_chunks * t.pc ..];
        for (out, 0..) |*o, i| {
            var s: f32 = 0;
            for (0..t.n_chunks) |c| s += parts[c * t.pc + i];
            o.* = s * inv;
        }
    }

    /// Predictions of network p for `rows` rows of `x`. Single-threaded.
    pub fn predict(t: *Trainer, p: usize, x: []const f32, rows: usize, out: []f32) void {
        forward(t.spec, t.params[p * t.pc ..][0..t.pc], x, rows, out, t.scratch[0..t.spec.totalWidth()]);
    }
};

/// One network's outputs for `rows` rows of `x`, from its parameter block
/// (any backend's). `acts` needs `s.totalWidth()` values.
pub fn forward(s: Spec, params: []const f32, x: []const f32, rows: usize, out: []f32, acts: []f32) void {
    std.debug.assert(params.len == s.paramCount() and acts.len >= s.totalWidth());
    const tw = s.totalWidth();
    const n_out = s.outputs();
    for (0..rows) |r| {
        var in: []const f32 = x[r * s.inputs ..][0..s.inputs];
        var at: usize = 0;
        for (s.layers, 0..) |layer, l| {
            const n_in = s.fanIn(l);
            const w = params[s.weightOffset(l)..];
            const b = params[s.biasOffset(l)..];
            const o = acts[at..][0..layer.width];
            if (layer.conv) |cv| {
                conv.forward(f32, s.gridIn(l), cv, w, b, in, o);
                for (o) |*ov| ov.* = act(layer.act, ov.*);
            } else for (o, 0..) |*ov, k| {
                ov.* = act(layer.act, b[k] + dot(w[k * n_in ..][0..n_in], in));
            }
            in = o;
            at += layer.width;
        }
        @memcpy(out[r * n_out ..][0..n_out], acts[tw - n_out .. tw]);
    }
}

// ---- tests ----------------------------------------------------------------------

const reference = @import("reference.zig");

const Case = struct { spec: Spec, rows: usize, batch: usize, steps: usize };
const conv_grid: spec_mod.Grid = .{ .h = 5, .w = 6, .c = 2 };

fn makeData(a: Allocator, s: Spec, rows: usize, seed: u64) !struct { x: []f32, y: []f32 } {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const x = try a.alloc(f32, rows * s.inputs);
    const y = try a.alloc(f32, rows * s.outputs());
    for (x) |*v| v.* = r.float(f32) * 2 - 1;
    for (y) |*v| v.* = r.float(f32);
    return .{ .x = x, .y = y };
}

fn expectClose(want: []const f32, got: []const f32, rel: f32) !void {
    for (want, got) |w, g| {
        if (@abs(w - g) > rel * @max(@abs(w), 1e-2)) {
            std.debug.print("want {d} got {d}\n", .{ w, g });
            return error.TestExpectedApproxEqRel;
        }
    }
}

test "matches the reference: odd widths, partial chunks, both losses" {
    const a = std.testing.allocator;
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 5 }, .{ .start = 5, .len = 9 } };
    const cases = [_]Case{
        .{ .spec = .{ .inputs = 13, .layers = &.{ .{ .width = 37, .act = .tanh }, .{ .width = 20, .act = .relu }, .{ .width = 3, .act = .identity } }, .loss = .mse }, .rows = 50, .batch = 21, .steps = 3 },
        .{ .spec = .{ .inputs = 64, .layers = &.{ .{ .width = 48, .act = .relu }, .{ .width = 14, .act = .identity } }, .loss = .{ .softmax_groups = &groups } }, .rows = 40, .batch = 40, .steps = 3 },
        .{ .spec = .{ .inputs = 11, .layers = &.{ .{ .width = 33, .act = .leaky_relu }, .{ .width = 18, .act = .sigmoid }, .{ .width = 17, .act = .softplus }, .{ .width = 16, .act = .elu }, .{ .width = 3, .act = .identity } }, .loss = .mse }, .rows = 45, .batch = 19, .steps = 3 },
        // Conv blocks on a 5x6 grid of 2 channels, then a wall; a batch of
        // two chunks, the second partial.
        .{ .spec = .{ .inputs = conv_grid.size(), .grid = conv_grid, .layers = &.{ .convOn(conv_grid, 4, 3, .relu), .convOn(conv_grid, 3, 1, .tanh), .{ .width = 3, .act = .identity } }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
        // Locally connected (every cell its own weights), masked, under a shared 1x1.
        .{ .spec = .{ .inputs = conv_grid.size(), .grid = conv_grid, .layers = &.{
            .convWith(conv_grid, .{ .channels = 3, .k = 3, .mask = spec_mod.Patch.x.mask(1), .shared = false }, .relu),
            .convOn(conv_grid, 2, 1, .identity),
        }, .loss = .mse }, .rows = 30, .batch = 23, .steps = 3 },
    };
    for (cases) |cs| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const d = try makeData(arena.allocator(), cs.spec, cs.rows, 11);
        const lrs = [_]f32{ 0.01, 0.003 };
        var ref: reference.Trainer = try .init(a, cs.spec, &lrs, 5, .{});
        defer ref.deinit();
        var fast: Trainer = try .init(a, cs.spec, &lrs, 5, .{}, null);
        defer fast.deinit();
        ref.setData(d.x, d.y, cs.rows);
        fast.setData(d.x, d.y, cs.rows);
        var l1: [2]f32 = undefined;
        var l2: [2]f32 = undefined;
        try ref.train(cs.steps, cs.batch, &l1);
        try fast.train(cs.steps, cs.batch, &l2);
        try expectClose(ref.params, fast.params, 1e-3);
        try expectClose(&l1, &l2, 1e-4);
        // Predictions agree too.
        var p1: [5 * 60]f32 = undefined;
        var p2: [5 * 60]f32 = undefined;
        const k = 5 * cs.spec.outputs();
        ref.predict(1, d.x[0 .. 5 * cs.spec.inputs], 5, p1[0..k]);
        fast.predict(1, d.x[0 .. 5 * cs.spec.inputs], 5, p2[0..k]);
        try expectClose(p1[0..k], p2[0..k], 1e-4);
    }
}

test "the gradient equals the reference's batch-mean gradient" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 9, .layers = &.{ .{ .width = 35, .act = .tanh }, .{ .width = 5, .act = .identity } }, .loss = .mse };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const rows = 40;
    const batch = 37; // three chunks, the last one partial
    const d = try makeData(aa, s, rows, 8);
    var tr: Trainer = try .init(a, s, &.{0.01}, 2, .{}, null);
    defer tr.deinit();
    tr.setData(d.x, d.y, rows);
    var l: [1]f32 = undefined;
    try tr.train(1, batch, &l);
    const got = try aa.alloc(f32, s.paramCount());
    tr.lastGrad(0, got);

    const params = try aa.alloc(f32, s.paramCount());
    spec_mod.initParams(s, 2, params);
    const xb = try aa.alloc(f32, batch * s.inputs);
    const yb = try aa.alloc(f32, batch * s.outputs());
    reference.fillBatch(s, d.x, d.y, rows, 0, batch, xb, yb);
    const want = try aa.alloc(f32, s.paramCount());
    @memset(want, 0);
    const scratch = try aa.alloc(f32, 2 * s.totalWidth());
    _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
    try expectClose(want, got, 1e-3);
}

test "a population trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const s: Spec = .{ .inputs = 11, .layers = &.{ .{ .width = 23, .act = .relu }, .{ .width = 4, .act = .identity } }, .loss = .mse };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const d = try makeData(arena.allocator(), s, 60, 3);
    const all_lrs = [_]f32{ 0.02, 0.005, 0.01, 0.03, 0.001, 0.015, 0.007, 0.002 };
    const pool = try Pool.init(a, 4);
    defer pool.deinit();
    // 3, 4 and 8 networks (4 and up once broke), one chunk and several.
    for ([_]usize{ 3, 4, 8 }) |np| for ([_]usize{ 20, 50 }) |batch| {
        const lrs = all_lrs[0..np];
        var all: Trainer = try .init(a, s, lrs, 7, .{}, pool);
        defer all.deinit();
        all.setData(d.x, d.y, 60);
        var ln: [8]f32 = undefined;
        try all.train(6, batch, ln[0..np]);
        for (lrs, 0..) |lr, p| {
            var one: Trainer = try .init(a, s, &.{lr}, 7 + p, .{}, pool);
            defer one.deinit();
            one.setData(d.x, d.y, 60);
            var l1: [1]f32 = undefined;
            try one.train(6, batch, &l1);
            try std.testing.expectEqualSlices(f32, one.params, all.params[p * s.paramCount() ..][0..s.paramCount()]);
            try std.testing.expectEqual(l1[0], ln[p]);
        }
    };
}

test "bit-identical at 1, 3 and 16 threads, walls and blocks" {
    const a = std.testing.allocator;
    const specs = [_]Spec{
        .{ .inputs = 33, .layers = &.{ .{ .width = 70, .act = .tanh }, .{ .width = 9, .act = .identity } }, .loss = .mse },
        .{ .inputs = conv_grid.size(), .grid = conv_grid, .layers = &.{ .convOn(conv_grid, 5, 3, .relu), .{ .width = 4, .act = .identity } }, .loss = .mse },
    };
    for (specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const d = try makeData(arena.allocator(), s, 300, 4);
        const lrs = [_]f32{ 0.01, 0.02, 0.005 };
        var first: ?[]f32 = null;
        for ([_]u32{ 1, 3, 16 }) |threads| {
            const pool = try Pool.init(a, threads);
            defer pool.deinit();
            var tr: Trainer = try .init(a, s, &lrs, 9, .{}, pool);
            defer tr.deinit();
            tr.setData(d.x, d.y, 300);
            var loss: [3]f32 = undefined;
            try tr.train(25, 100, &loss);
            if (first) |f| {
                try std.testing.expectEqualSlices(f32, f, tr.params);
            } else first = try arena.allocator().dupe(f32, tr.params);
        }
    }
}
