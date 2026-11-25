// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro train` and `zneuro predict`: the same training method for any
//! data. A CSV file holds one row per example: the first N columns are the
//! inputs, the rest are the targets. Only the data and targets change; the
//! options choose among the methods zneuro has measured (docs/PLAN.md).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zneuro = @import("zneuro");

pub const train_usage =
    \\usage: zneuro train DATA.csv --inputs N [options]
    \\  the first N columns are inputs, the rest targets; a header line is skipped
    \\  --layers 64,64         hidden layer widths (default 64,64)
    \\  --act relu|tanh|leaky_relu|sigmoid|softplus|elu|identity
    \\                         hidden activation (default relu: measured better than tanh)
    \\  --optimizer adam|momentum  --momentum 0.9
    \\  --weight-decay W       pull every weight toward zero each step (default 0)
    \\  --dropout D            zero each hidden output with chance D while training (default 0)
    \\  --schedule constant|step:EVERY:FACTOR|cosine[:MIN]
    \\                         how the learning rate falls over the run
    \\  --loss mse|softmax|softmax:A,B,...
    \\                         mse for numbers; softmax for one choice among the
    \\                         targets, or several groups of A, B, ... targets
    \\  --lr 0.003 --batch 32 --steps 20000 --seed 1
    \\  --holdout 0.1          share held back to watch; 0 turns early stopping off
    \\  --check-every 100 --patience 20
    \\  --keep-last            end at the last step, not the best checked one
    \\  --no-shuffle           keep the file's row order (rows are shuffled by default)
    \\  --ensemble P           train P networks from different starts; predict averages them
    \\  --backend cpu|vk       (default cpu)
    \\  --out MODEL            where to save (default model.zn)
    \\
;

pub const predict_usage =
    \\usage: zneuro predict MODEL DATA.csv
    \\  inputs only: prints the outputs as CSV (probabilities for softmax)
    \\  inputs and targets: prints the error and, for softmax, the share right
    \\
;

const Table = struct { values: []f32, rows: usize, cols: usize };

/// Numbers separated by commas, one row per line; a first line that does
/// not parse is taken as a header and skipped. Every row the same width.
fn readCsv(arena: Allocator, io: std.Io, path: []const u8) !Table {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 30));
    var values: std.ArrayList(f32) = .empty;
    var rows: usize = 0;
    var cols: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var first = true;
    line: while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \r\t");
        if (line.len == 0) continue;
        const mark = values.items.len;
        var n: usize = 0;
        var fields = std.mem.splitScalar(u8, line, ',');
        while (fields.next()) |f| {
            const v = std.fmt.parseFloat(f32, std.mem.trim(u8, f, " \t")) catch {
                if (first) {
                    values.shrinkRetainingCapacity(mark);
                    first = false;
                    continue :line;
                }
                return error.NotANumber;
            };
            try values.append(arena, v);
            n += 1;
        }
        first = false;
        if (cols == 0) cols = n else if (n != cols) return error.RaggedRows;
        rows += 1;
    }
    if (rows == 0) return error.NoRows;
    return .{ .values = values.items, .rows = rows, .cols = cols };
}

const TrainOpts = struct {
    data: []const u8,
    inputs: u32 = 0,
    layers: []const u32 = &.{ 64, 64 },
    act: zneuro.spec.Activation = .relu,
    loss: []const u8 = "mse",
    lr: f32 = 0.003,
    batch: usize = 32,
    steps: usize = 20000,
    seed: u64 = 1,
    holdout: f32 = 0.1,
    check_every: usize = 100,
    patience: u8 = 20,
    keep_best: bool = true,
    shuffle: bool = true,
    ensemble: usize = 1,
    backend: zneuro.trainer.Backend = .cpu,
    out: []const u8 = "model.zn",
    optimizer: zneuro.spec.Adam = .{},
    schedule: zneuro.fit.Schedule = .constant,
};

/// "constant", "step:EVERY:FACTOR" or "cosine[:MIN]".
fn parseSchedule(v: []const u8) !zneuro.fit.Schedule {
    var it = std.mem.splitScalar(u8, v, ':');
    const kind = it.next().?;
    if (std.mem.eql(u8, kind, "constant")) return .constant;
    if (std.mem.eql(u8, kind, "step")) {
        const every = try std.fmt.parseInt(usize, it.next() orelse return error.BadSchedule, 10);
        const factor = if (it.next()) |f| try std.fmt.parseFloat(f32, f) else 0.5;
        return .{ .step = .{ .every = every, .factor = factor } };
    }
    if (std.mem.eql(u8, kind, "cosine")) {
        const min = if (it.next()) |f| try std.fmt.parseFloat(f32, f) else 0;
        return .{ .cosine = .{ .min_frac = min } };
    }
    return error.BadSchedule;
}

fn parseTrain(arena: Allocator, args: []const [:0]const u8) !TrainOpts {
    if (args.len == 0) return error.NoData;
    var o: TrainOpts = .{ .data = args[0] };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--keep-last")) {
            o.keep_best = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-shuffle")) {
            o.shuffle = false;
            continue;
        }
        if (i + 1 >= args.len) return error.MissingValue;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--inputs")) {
            o.inputs = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--layers")) {
            var ws: std.ArrayList(u32) = .empty;
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |p| try ws.append(arena, try std.fmt.parseInt(u32, p, 10));
            o.layers = ws.items;
        } else if (std.mem.eql(u8, a, "--act")) {
            o.act = std.meta.stringToEnum(zneuro.spec.Activation, v) orelse return error.BadActivation;
        } else if (std.mem.eql(u8, a, "--loss")) {
            o.loss = v;
        } else if (std.mem.eql(u8, a, "--lr")) {
            o.lr = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--batch")) {
            o.batch = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--steps")) {
            o.steps = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--seed")) {
            o.seed = try std.fmt.parseInt(u64, v, 10);
        } else if (std.mem.eql(u8, a, "--holdout")) {
            o.holdout = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--check-every")) {
            o.check_every = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--patience")) {
            o.patience = try std.fmt.parseInt(u8, v, 10);
        } else if (std.mem.eql(u8, a, "--ensemble")) {
            o.ensemble = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--backend")) {
            o.backend = std.meta.stringToEnum(zneuro.trainer.Backend, v) orelse return error.BadBackend;
        } else if (std.mem.eql(u8, a, "--out")) {
            o.out = v;
        } else if (std.mem.eql(u8, a, "--optimizer")) {
            o.optimizer.method = std.meta.stringToEnum(zneuro.spec.Method, v) orelse return error.BadOptimizer;
        } else if (std.mem.eql(u8, a, "--momentum")) {
            o.optimizer.momentum = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--weight-decay")) {
            o.optimizer.weight_decay = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--dropout")) {
            o.optimizer.dropout = try std.fmt.parseFloat(f32, v);
            try o.optimizer.check();
        } else if (std.mem.eql(u8, a, "--schedule")) {
            o.schedule = try parseSchedule(v);
        } else return error.UnknownOption;
    }
    if (o.inputs == 0) return error.NoInputs;
    if (o.ensemble == 0 or o.holdout < 0 or o.holdout >= 1) return error.BadValue;
    return o;
}

/// The loss from `--loss` for `n_out` targets: groups are owned by `arena`.
fn parseLoss(arena: Allocator, text: []const u8, n_out: u32) !zneuro.spec.Loss {
    if (std.mem.eql(u8, text, "mse")) return .mse;
    if (std.mem.eql(u8, text, "softmax")) {
        const g = try arena.alloc(zneuro.spec.Group, 1);
        g[0] = .{ .start = 0, .len = n_out };
        return .{ .softmax_groups = g };
    }
    if (std.mem.startsWith(u8, text, "softmax:")) {
        var gs: std.ArrayList(zneuro.spec.Group) = .empty;
        var at: u32 = 0;
        var it = std.mem.splitScalar(u8, text["softmax:".len..], ',');
        while (it.next()) |p| {
            const len = try std.fmt.parseInt(u32, p, 10);
            try gs.append(arena, .{ .start = at, .len = len });
            at += len;
        }
        if (at != n_out) return error.GroupsDoNotCoverTargets;
        return .{ .softmax_groups = gs.items };
    }
    return error.BadLoss;
}

pub fn train(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const o = parseTrain(arena, args) catch |e| {
        try out.print("{s}\n{s}", .{ @errorName(e), train_usage });
        return;
    };
    const tab = try readCsv(arena, io, o.data);
    if (tab.cols <= o.inputs) return error.NoTargetColumns;
    const n_out: u32 = @intCast(tab.cols - o.inputs);
    // Split each row into inputs and targets.
    const x = try arena.alloc(f32, tab.rows * o.inputs);
    const y = try arena.alloc(f32, tab.rows * n_out);
    for (0..tab.rows) |r| {
        @memcpy(x[r * o.inputs ..][0..o.inputs], tab.values[r * tab.cols ..][0..o.inputs]);
        @memcpy(y[r * n_out ..][0..n_out], tab.values[r * tab.cols + o.inputs ..][0..n_out]);
    }
    const layers = try arena.alloc(zneuro.spec.Layer, o.layers.len + 1);
    for (o.layers, 0..) |w, i| layers[i] = .{ .width = w, .act = o.act };
    layers[o.layers.len] = .{ .width = n_out, .act = .identity };
    const s: zneuro.Spec = .{ .inputs = o.inputs, .layers = layers, .loss = try parseLoss(arena, o.loss, n_out) };
    try s.validate();

    const lrs = try arena.alloc(f32, o.ensemble);
    @memset(lrs, o.lr);
    const cores = std.Thread.getCpuCount() catch 1;
    const pool = if (o.backend == .cpu) try zneuro.cpu.Pool.init(gpa, @intCast(@max(1, cores * 9 / 10))) else null;
    defer if (pool) |p| p.deinit();
    const dev = if (o.backend == .vk) try zneuro.vulkan.Device.init(gpa) else null;
    defer if (dev) |d| d.deinit(gpa);
    var t: zneuro.Trainer = try .init(gpa, io, s, lrs, o.seed, .{ .backend = o.backend, .pool = pool, .device = dev, .adam = o.optimizer });
    defer t.deinit();

    const t0 = std.Io.Clock.awake.now(io);
    const rep = try zneuro.fit.fit(gpa, &t, x, y, tab.rows, .{
        .steps = o.steps,
        .batch = o.batch,
        .shuffle = o.shuffle,
        .seed = o.seed,
        .holdout = o.holdout,
        .check_every = o.check_every,
        .patience = o.patience,
        .keep_best = o.keep_best,
        .schedule = o.schedule,
        .lr = lrs,
    });
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

    const params = try arena.alloc(f32, o.ensemble * s.paramCount());
    try t.readParams(params);
    const bytes = try zneuro.model.encode(gpa, s, params);
    defer gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = o.out, .data = bytes });

    try out.print("{d} rows: {d} inputs, {d} targets; {d} network{s} of {d} knobs on the {s}\n", .{ tab.rows, o.inputs, n_out, o.ensemble, if (o.ensemble == 1) "" else "s", s.paramCount(), @tagName(o.backend) });
    try out.print("trained {d} steps in {d:.2} s{s}", .{ rep.steps, secs, if (rep.stopped_early) " (stopped early)" else "" });
    if (!std.math.isNan(rep.held_loss)) try out.print("; best held-back loss {d:.5} at step {d}{s}", .{ rep.held_loss, rep.best_step, if (o.keep_best) " (kept)" else "" });
    try out.print("; training loss {d:.5}\n", .{rep.train_loss});
    // The held-back rows are the last ones after the shuffle fit did.
    const sp = zneuro.data.split(x, y, o.inputs, n_out, tab.rows, o.holdout);
    if (sp.held_rows > 0) try report(gpa, out, s, params, sp.held_x, sp.held_y, sp.held_rows, "held back");
    try out.print("saved {s}\n", .{o.out});
}

/// Error (and share right for softmax) of the ensemble's averaged answer.
fn report(gpa: Allocator, out: *std.Io.Writer, s: zneuro.Spec, params: []const f32, x: []const f32, y: []const f32, rows: usize, what: []const u8) !void {
    const n_out = s.outputs();
    const pred = try gpa.alloc(f32, rows * n_out);
    defer gpa.free(pred);
    try zneuro.eval.predictMean(gpa, s, params, x, rows, pred);
    switch (s.loss) {
        .mse => {
            var se: f64 = 0;
            for (pred, y[0 .. rows * n_out]) |p, t| se += (p - t) * (p - t);
            try out.print("{s}: root mean squared error {d:.5} over {d} rows\n", .{ what, @sqrt(se / @as(f64, @floatFromInt(rows * n_out))), rows });
        },
        .softmax_groups => |groups| {
            var right: usize = 0;
            for (0..rows) |r| for (groups) |g| {
                const p = pred[r * n_out + g.start ..][0..g.len];
                const t = y[r * n_out + g.start ..][0..g.len];
                right += @intFromBool(std.mem.findMax(f32, p) == std.mem.findMax(f32, t));
            };
            try out.print("{s}: {d:.2}% right ({d} rows, {d} group{s})\n", .{ what, 100 * @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(rows * groups.len)), rows, groups.len, if (groups.len == 1) "" else "s" });
        },
    }
}

pub fn predict(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    if (args.len != 2) return out.writeAll(predict_usage);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[0], arena, .limited(1 << 30));
    var m = try zneuro.model.decode(gpa, bytes);
    defer m.deinit(gpa);
    const s = m.spec;
    const tab = try readCsv(arena, io, args[1]);
    const n_out = s.outputs();
    const with_targets = tab.cols == s.inputs + n_out;
    if (tab.cols != s.inputs and !with_targets) return error.ColumnsDoNotMatchModel;
    const x = try arena.alloc(f32, tab.rows * s.inputs);
    const y = try arena.alloc(f32, tab.rows * n_out);
    for (0..tab.rows) |r| {
        @memcpy(x[r * s.inputs ..][0..s.inputs], tab.values[r * tab.cols ..][0..s.inputs]);
        if (with_targets) @memcpy(y[r * n_out ..][0..n_out], tab.values[r * tab.cols + s.inputs ..][0..n_out]);
    }
    if (with_targets) return report(gpa, out, s, m.params, x, y, tab.rows, "these rows");
    const pred = try arena.alloc(f32, tab.rows * n_out);
    try zneuro.eval.predictMean(gpa, s, m.params, x, tab.rows, pred);
    for (0..tab.rows) |r| {
        for (pred[r * n_out ..][0..n_out], 0..) |v, k| {
            if (k > 0) try out.writeByte(',');
            try out.print("{d:.6}", .{v});
        }
        try out.writeByte('\n');
    }
}
