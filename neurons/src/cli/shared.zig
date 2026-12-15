// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! What `zneuro train`, `predict` and `challenge` share: the options, the plain-number CSV
//! reader, the backend a run trains on, and the printed results.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zneuro = @import("zneuro");
const cli_args = @import("args");

pub const Table = struct { values: []f32, rows: usize, cols: usize };

/// Numbers separated by commas, one row per line; a first line that does
/// not parse is taken as a header and skipped. Every row the same width.
pub fn readCsv(arena: Allocator, io: std.Io, path: []const u8) !Table {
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

pub const TrainOpts = struct {
    /// The CSV file (empty for `zneuro challenge`).
    data: []const u8 = "",
    inputs: u32 = 0,
    /// Empty: mse, or softmax for a table (`label`).
    loss: []const u8 = "",
    /// A raw table: the answer column, columns left out, bins per number
    /// column, the most values a text column may have.
    label: []const u8 = "",
    drop: []const []const u8 = &.{},
    bins: u32 = 0,
    max_levels: u32 = 65_000,
    backend: zneuro.trainer.Backend = .cpu,
    out: []const u8 = "model.zn",
    recipe: zneuro.recipe.Recipe = .{},
    /// `zneuro challenge`: training rows (0: the challenge's default).
    rows: usize = 0,
    /// The run record (`zneuro.runrec`; tables only).
    record: zneuro.runrec.Flags = .{},
};

/// "constant", "step:EVERY:FACTOR" or "cosine[:MIN]".
pub fn parseSchedule(v: []const u8) !zneuro.fit.Schedule {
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

/// The training options shared by `zneuro train` and `zneuro challenge`.
pub fn parseOptions(arena: Allocator, out: *std.Io.Writer, args: []const [:0]const u8, o: *TrainOpts) !void {
    const r = &o.recipe;
    var it: cli_args.SliceIterator = .init(args);
    while (it.next()) |arg| switch (arg) {
        .positional => return error.UnknownOption,
        .bare => |k| {
            if (std.mem.eql(u8, k, "keep-last")) {
                r.keep_best = false;
            } else if (std.mem.eql(u8, k, "no-shuffle")) {
                r.shuffle = false;
            } else if (std.mem.eql(u8, k, "block-hub")) {
                r.block_hub = true;
            } else if (std.mem.eql(u8, k, "no-record")) {
                o.record.off = true;
            } else {
                // A key that takes a value, typed bare (`--steps 200`): name the spelling.
                var probe = o.*;
                const known = setValue(arena, &probe, k, "0") catch true;
                if (known) return cli_args.missingValue(out, k);
                return error.UnknownOption;
            }
        },
        .flag => |f| if (!try setValue(arena, o, f.key, f.val)) return error.UnknownOption,
    };
    if (r.ensemble == 0 or r.holdout < 0 or r.holdout >= 1) return error.BadValue;
}

/// One `--key=value`; false when `key` is not an option of these commands.
fn setValue(arena: Allocator, o: *TrainOpts, k: []const u8, v: []const u8) !bool {
    const r = &o.recipe;
    if (std.mem.eql(u8, k, "inputs")) {
        o.inputs = try std.fmt.parseInt(u32, v, 10);
    } else if (std.mem.eql(u8, k, "layers")) {
        r.layers = if (std.mem.eql(u8, v, "none")) &.{} else try parseList(arena, v);
    } else if (std.mem.eql(u8, k, "blocks")) {
        r.blocks = try parseList(arena, v);
    } else if (std.mem.eql(u8, k, "block-k")) {
        r.block_k = try std.fmt.parseInt(u32, v, 10);
    } else if (std.mem.eql(u8, k, "block-patch")) {
        r.block_patch = std.meta.stringToEnum(zneuro.spec.Patch, v) orelse return error.BadPatch;
    } else if (std.mem.eql(u8, k, "block-solid")) {
        r.block_solid = std.meta.stringToEnum(zneuro.spec.Solid, v) orelse return error.BadPatch;
    } else if (std.mem.eql(u8, k, "grid")) {
        // HxWxC (a flat board) or DxHxWxC (a volume, D boards deep).
        var it = std.mem.splitScalar(u8, v, 'x');
        var g: [4]u32 = undefined;
        var n: usize = 0;
        while (it.next()) |part| : (n += 1) {
            if (n == g.len) return error.BadGrid;
            g[n] = try std.fmt.parseInt(u32, part, 10);
        }
        r.grid = switch (n) {
            3 => .{ .h = g[0], .w = g[1], .c = g[2] },
            4 => .{ .d = g[0], .h = g[1], .w = g[2], .c = g[3] },
            else => return error.BadGrid,
        };
    } else if (std.mem.eql(u8, k, "act")) {
        r.act = std.meta.stringToEnum(zneuro.spec.Activation, v) orelse return error.BadActivation;
    } else if (std.mem.eql(u8, k, "loss")) {
        o.loss = v;
    } else if (std.mem.eql(u8, k, "label")) {
        o.label = v;
    } else if (std.mem.eql(u8, k, "drop")) {
        const more = try arena.alloc([]const u8, o.drop.len + 1);
        @memcpy(more[0..o.drop.len], o.drop);
        more[o.drop.len] = v;
        o.drop = more;
    } else if (std.mem.eql(u8, k, "bins")) {
        o.bins = try std.fmt.parseInt(u32, v, 10);
    } else if (std.mem.eql(u8, k, "max-levels")) {
        o.max_levels = try std.fmt.parseInt(u32, v, 10);
    } else if (std.mem.eql(u8, k, "lr")) {
        r.lr = try std.fmt.parseFloat(f32, v);
    } else if (std.mem.eql(u8, k, "batch")) {
        r.batch = try std.fmt.parseInt(usize, v, 10);
    } else if (std.mem.eql(u8, k, "steps")) {
        r.steps = try std.fmt.parseInt(usize, v, 10);
    } else if (std.mem.eql(u8, k, "seed")) {
        r.seed = try std.fmt.parseInt(u64, v, 10);
    } else if (std.mem.eql(u8, k, "holdout")) {
        r.holdout = try std.fmt.parseFloat(f32, v);
    } else if (std.mem.eql(u8, k, "check-every")) {
        r.check_every = try std.fmt.parseInt(usize, v, 10);
    } else if (std.mem.eql(u8, k, "patience")) {
        r.patience = try std.fmt.parseInt(u8, v, 10);
    } else if (std.mem.eql(u8, k, "fourier")) {
        r.fourier = try std.fmt.parseInt(u32, v, 10);
        if (r.fourier > zneuro.data.Encoding.max_fourier) return error.TooManyBands;
    } else if (std.mem.eql(u8, k, "ensemble")) {
        r.ensemble = try std.fmt.parseInt(usize, v, 10);
    } else if (std.mem.eql(u8, k, "backend")) {
        o.backend = std.meta.stringToEnum(zneuro.trainer.Backend, v) orelse return error.BadBackend;
    } else if (std.mem.eql(u8, k, "out")) {
        o.out = v;
    } else if (std.mem.eql(u8, k, "rows")) {
        o.rows = try std.fmt.parseInt(usize, v, 10);
    } else if (std.mem.eql(u8, k, "optimizer")) {
        r.optimizer.method = std.meta.stringToEnum(zneuro.spec.Method, v) orelse return error.BadOptimizer;
    } else if (std.mem.eql(u8, k, "momentum")) {
        r.optimizer.momentum = try std.fmt.parseFloat(f32, v);
    } else if (std.mem.eql(u8, k, "weight-decay")) {
        r.optimizer.weight_decay = try std.fmt.parseFloat(f32, v);
    } else if (std.mem.eql(u8, k, "dropout")) {
        r.optimizer.dropout = try std.fmt.parseFloat(f32, v);
        try r.optimizer.check();
    } else if (std.mem.eql(u8, k, "schedule")) {
        r.schedule = try parseSchedule(v);
    } else if (try o.record.take(k, v)) {
        // a run-record flag (zneuro.runrec)
    } else return false;
    return true;
}

/// "16,32,64" (arena-owned).
pub fn parseList(arena: Allocator, v: []const u8) ![]const u32 {
    var ws: std.ArrayList(u32) = .empty;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |p| try ws.append(arena, try std.fmt.parseInt(u32, p, 10));
    return ws.items;
}

/// The CPU pool or the card for a run, by `--backend`.
pub const Place = struct {
    pool: ?*zneuro.cpu.Pool = null,
    device: ?*zneuro.vulkan.Device = null,
    backend: zneuro.trainer.Backend,

    pub fn open(gpa: Allocator, backend: zneuro.trainer.Backend) !Place {
        const cores = std.Thread.getCpuCount() catch 1;
        return switch (backend) {
            .cpu => .{ .backend = .cpu, .pool = try zneuro.cpu.Pool.init(gpa, @intCast(@max(1, cores * 9 / 10))) },
            .vk => .{ .backend = .vk, .device = try zneuro.vulkan.Device.init(gpa) },
        };
    }

    pub fn close(p: *Place, gpa: Allocator) void {
        if (p.pool) |pl| pl.deinit();
        if (p.device) |d| d.deinit(gpa);
        p.* = undefined;
    }

    pub fn where(p: Place) zneuro.recipe.Where {
        return .{ .backend = p.backend, .pool = p.pool, .device = p.device };
    }
};

/// One line on how training went.
pub fn printRun(out: *std.Io.Writer, tr: *const zneuro.recipe.Trained, keep_best: bool) !void {
    const rep = tr.report;
    try out.print("{d} network{s} of {d} knobs; trained {d} steps in {d:.2} s{s}", .{ tr.networks, if (tr.networks == 1) "" else "s", tr.spec.paramCount(), rep.steps, tr.secs, if (rep.stopped_early) " (stopped early)" else "" });
    if (!std.math.isNan(rep.held_loss)) try out.print("; best held-back loss {d:.5} at step {d}{s}", .{ rep.held_loss, rep.best_step, if (keep_best) " (kept)" else "" });
    try out.print("; training loss {d:.5}\n", .{rep.train_loss});
}

/// The loss from `--loss` for `n_out` targets: groups are owned by `arena`.
pub fn parseLoss(arena: Allocator, text: []const u8, n_out: u32) !zneuro.spec.Loss {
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
            at = std.math.add(u32, at, len) catch return error.GroupsDoNotCoverTargets;
        }
        if (at != n_out) return error.GroupsDoNotCoverTargets;
        return .{ .softmax_groups = gs.items };
    }
    return error.BadLoss;
}

/// Error (and share right for softmax) of the ensemble's averaged answer.
pub fn report(gpa: Allocator, out: *std.Io.Writer, s: zneuro.Spec, params: []const f32, x: []const f32, y: []const f32, rows: usize, what: []const u8) !void {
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
