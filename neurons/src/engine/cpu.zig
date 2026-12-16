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
pub const Pool = @import("zstrata").Pool; // zstrata's by default (build.zig -Dpool, D3)
const simd = @import("simd.zig");
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;
const conv = @import("conv.zig");
const rowmath = @import("rowmath.zig");

const n = simd.width(f32);
const V = @Vector(n, f32);

/// Rows per task. Fixed, so the reduction order never depends on threads.
pub const chunk_rows = 16;
/// Parameters per Adam task.
const adam_piece = 4096;

inline fn load(s: []const f32, i: usize) V {
    return s[i..][0..n].*;
}

const O = rowmath.Ops(f32);
const dot = O.dot;
const axpy = O.axpy;
const actGrad = O.actGrad;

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
            // rowmath.Ops.forwardRow(.vector, ...) written out: called here it
            // ran the same instructions in 3% more cycles (2-64-64-8 nets,
            // one thread; 7% at 14 threads, where this loop is the critical
            // path), measured 2026-11-29. Keep the two the same.
            var in: []const f32 = xr;
            var at: usize = 0;
            for (s.layers, 0..) |layer, l| {
                const n_in = s.fanIn(l);
                const w = params[s.weightOffset(l)..];
                const b = params[s.biasOffset(l)..];
                const out = acts[j * tw + at ..][0..layer.width];
                if (layer.conv) |cv| {
                    conv.forward(f32, s.gridIn(l), cv, w, b, in, out);
                    for (out) |*o| o.* = O.act(layer.act, o.*);
                } else for (out, 0..) |*o, k| {
                    o.* = O.act(layer.act, b[k] + dot(w[k * n_in ..][0..n_in], in));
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
            loss += O.outputDelta(s, out, yr, deltas[j * tw + tw - n_out ..][0..n_out]);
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
        const k: AdamConsts = .{ .cfg = cfg, .c1 = c1, .c2 = c2, .lr = lr, .inv = inv };
        var i = lo;
        while (i + n <= hi) : (i += n) adamAt(V, t, k, parts, base, i);
        while (i < hi) : (i += 1) adamAt(f32, t, k, parts, base, i);
    }

    const AdamConsts = struct { cfg: spec_mod.Adam, c1: f32, c2: f32, lr: f32, inv: f32 };

    /// Adam (or momentum) on the parameters at `base + i`: one vector of
    /// them when W is V, one when W is f32 (the tail). One formula for both.
    inline fn adamAt(comptime W: type, t: *Trainer, k: AdamConsts, parts: []const f32, base: usize, i: usize) void {
        const S = struct {
            inline fn sp(x: f32) W {
                return if (W == f32) x else @splat(x);
            }
            inline fn get(sl: []const f32, at: usize) W {
                return if (W == f32) sl[at] else sl[at..][0..n].*;
            }
            inline fn put(sl: []f32, at: usize, v: W) void {
                if (W == f32) sl[at] = v else sl[at..][0..n].* = v;
            }
        };
        const cfg = k.cfg;
        var gsum: W = S.sp(0);
        for (0..t.n_chunks) |c| gsum += S.get(parts, c * t.pc + i);
        const g = gsum * S.sp(k.inv);
        const w = S.get(t.params, base + i);
        const step = switch (cfg.method) {
            .adam => blk: {
                const mm = S.sp(cfg.beta1) * S.get(t.m, base + i) + S.sp(1 - cfg.beta1) * g;
                const vv = S.sp(cfg.beta2) * S.get(t.v, base + i) + S.sp(1 - cfg.beta2) * g * g;
                S.put(t.m, base + i, mm);
                S.put(t.v, base + i, vv);
                break :blk (mm * S.sp(k.c1)) / (@sqrt(vv * S.sp(k.c2)) + S.sp(cfg.eps));
            },
            .momentum => blk: {
                const mm = S.sp(cfg.momentum) * S.get(t.m, base + i) + g;
                S.put(t.m, base + i, mm);
                break :blk mm;
            },
        };
        S.put(t.params, base + i, w - S.sp(k.lr) * (step + S.sp(cfg.weight_decay) * w));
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
        O.forwardRow(.vector, s, params, x[r * s.inputs ..][0..s.inputs], acts[0..tw], .{}, 0);
        @memcpy(out[r * n_out ..][0..n_out], acts[tw - n_out .. tw]);
    }
}

// ---- tests ----------------------------------------------------------------------

const reference = @import("reference.zig");
