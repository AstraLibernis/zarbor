// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro train` and `zneuro predict`: the same training method for any
//! data. A CSV file holds one row per example: the first N columns are the
//! inputs, the rest are the targets. Only the data and targets change; the
//! options choose among the methods zneuro has measured (docs/PLAN.md).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zneuro = @import("zneuro");
const build_info = @import("build_info");

pub const train_usage =
    \\usage: zneuro train DATA.csv --inputs N [options]
    \\       zneuro train TABLE.csv --label COLUMN [options]
    \\  --inputs N             DATA.csv holds only numbers: the first N columns are
    \\                         inputs, the rest targets; a header line is skipped
    \\  --label COLUMN         TABLE.csv has a header and may hold text and empty
    \\                         fields: COLUMN is the answer, every other column an
    \\                         input. A number is scaled (and flagged when empty), a
    \\                         text column gets one input per value. The encoding is
    \\                         saved in the model, so predict reads a raw table too.
    \\                         The answer is a class (--loss softmax, the default
    \\                         here) or a number (--loss mse)
    \\  --drop COLUMN          with --label: leave a column out (repeatable)
    \\  --bins B               with --label: each number column also as B bins
    \\  --max-levels L         with --label: leave out text columns with more than
    \\                         L different values (default 65000)
    \\  --layers 64,64         hidden dense layers ("walls"), widths (default 64,64; none for none)
    \\  --grid HxWxC           the inputs are an H x W grid with C values per cell;
    \\                         DxHxWxC: a volume, D such boards deep
    \\  --blocks 16,16         conv layers ("blocks") before the walls: channels of each;
    \\                         each cell sees the --block-k (default 3) patch around it
    \\                         below; with --layers none the answer is per cell too
    \\  --block-patch square|plus|x|diamond|star|above|upper_half
    \\                         which cells of the patch a block sees (default square)
    \\  --block-solid cube|faces|edges|corners|star|ball|slab|column
    \\                         a 3D patch instead, --block-k deep too (volumes; k up to 5)
    \\  --block-hub            every block also reads a hub: the average of every cell
    \\                         below, so news from anywhere reaches every cell
    \\  --act relu|tanh|leaky_relu|sigmoid|softplus|elu|identity
    \\                         hidden activation (default relu: measured better than tanh)
    \\  --optimizer adam|momentum  --momentum 0.9
    \\  --weight-decay W       pull every weight toward zero each step (default 0)
    \\  --dropout D            zero each hidden output with chance D while training (default 0)
    \\  --fourier F            each input scaled to [-1,1] plus sin/cos at F doubling
    \\                         frequencies (default 0); for fine detail, e.g. pictures, mazes
    \\  --schedule constant|step:EVERY:FACTOR|cosine[:MIN]
    \\                         how the learning rate falls over the run
    \\  --loss mse|softmax|softmax:A,B,...
    \\                         mse for numbers; softmax for one choice among the
    \\                         targets, or several groups of A, B, ... targets
    \\  --lr 0.003 --batch 32 --steps 20000 --seed 1
    \\  --holdout 0.1          share held back to watch; 0 turns early stopping off
    \\  --check-every 100 --patience 50
    \\  --keep-last            end at the last step, not the best checked one
    \\  --no-shuffle           keep the file's row order (rows are shuffled by default)
    \\  --ensemble P           train P networks from different starts; predict averages them
    \\  --backend cpu|vk       (default cpu)
    \\  --out MODEL            where to save (default model.zn)
    \\
++ zneuro.runrec.usage;

pub const predict_usage =
    \\usage: zneuro predict MODEL DATA.csv
    \\  inputs only: prints the outputs as CSV (probabilities for softmax)
    \\  inputs and targets: prints the error and, for softmax, the share right
    \\  a model trained with --label reads a raw table, columns found by name:
    \\  with the answer column it prints the share right, without it one line
    \\  per row under a header naming the classes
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
    try parseOptions(arena, args[1..], &o);
    if (o.inputs == 0 and o.label.len == 0) return error.NoInputs;
    if (o.inputs != 0 and o.label.len != 0) return error.InputsOrLabelNotBoth;
    return o;
}

/// The training options shared by `zneuro train` and `zneuro challenge`.
pub fn parseOptions(arena: Allocator, args: []const [:0]const u8, o: *TrainOpts) !void {
    const r = &o.recipe;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--keep-last")) {
            r.keep_best = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-shuffle")) {
            r.shuffle = false;
            continue;
        }
        if (std.mem.eql(u8, a, "--block-hub")) {
            r.block_hub = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--no-record")) {
            o.record.off = true;
            continue;
        }
        if (i + 1 >= args.len) return error.MissingValue;
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--inputs")) {
            o.inputs = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--layers")) {
            r.layers = if (std.mem.eql(u8, v, "none")) &.{} else try parseList(arena, v);
        } else if (std.mem.eql(u8, a, "--blocks")) {
            r.blocks = try parseList(arena, v);
        } else if (std.mem.eql(u8, a, "--block-k")) {
            r.block_k = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--block-patch")) {
            r.block_patch = std.meta.stringToEnum(zneuro.spec.Patch, v) orelse return error.BadPatch;
        } else if (std.mem.eql(u8, a, "--block-solid")) {
            r.block_solid = std.meta.stringToEnum(zneuro.spec.Solid, v) orelse return error.BadPatch;
        } else if (std.mem.eql(u8, a, "--grid")) {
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
        } else if (std.mem.eql(u8, a, "--act")) {
            r.act = std.meta.stringToEnum(zneuro.spec.Activation, v) orelse return error.BadActivation;
        } else if (std.mem.eql(u8, a, "--loss")) {
            o.loss = v;
        } else if (std.mem.eql(u8, a, "--label")) {
            o.label = v;
        } else if (std.mem.eql(u8, a, "--drop")) {
            const more = try arena.alloc([]const u8, o.drop.len + 1);
            @memcpy(more[0..o.drop.len], o.drop);
            more[o.drop.len] = v;
            o.drop = more;
        } else if (std.mem.eql(u8, a, "--bins")) {
            o.bins = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--max-levels")) {
            o.max_levels = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, a, "--lr")) {
            r.lr = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--batch")) {
            r.batch = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--steps")) {
            r.steps = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--seed")) {
            r.seed = try std.fmt.parseInt(u64, v, 10);
        } else if (std.mem.eql(u8, a, "--holdout")) {
            r.holdout = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--check-every")) {
            r.check_every = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--patience")) {
            r.patience = try std.fmt.parseInt(u8, v, 10);
        } else if (std.mem.eql(u8, a, "--fourier")) {
            r.fourier = try std.fmt.parseInt(u32, v, 10);
            if (r.fourier > zneuro.data.Encoding.max_fourier) return error.TooManyBands;
        } else if (std.mem.eql(u8, a, "--ensemble")) {
            r.ensemble = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--backend")) {
            o.backend = std.meta.stringToEnum(zneuro.trainer.Backend, v) orelse return error.BadBackend;
        } else if (std.mem.eql(u8, a, "--out")) {
            o.out = v;
        } else if (std.mem.eql(u8, a, "--rows")) {
            o.rows = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, a, "--optimizer")) {
            r.optimizer.method = std.meta.stringToEnum(zneuro.spec.Method, v) orelse return error.BadOptimizer;
        } else if (std.mem.eql(u8, a, "--momentum")) {
            r.optimizer.momentum = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--weight-decay")) {
            r.optimizer.weight_decay = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, a, "--dropout")) {
            r.optimizer.dropout = try std.fmt.parseFloat(f32, v);
            try r.optimizer.check();
        } else if (std.mem.eql(u8, a, "--schedule")) {
            r.schedule = try parseSchedule(v);
        } else if (std.mem.startsWith(u8, a, "--") and try o.record.take(a[2..], v)) {
            // a run-record flag (zneuro.runrec)
        } else return error.UnknownOption;
    }
    if (r.ensemble == 0 or r.holdout < 0 or r.holdout >= 1) return error.BadValue;
}

/// "16,32,64" (arena-owned).
fn parseList(arena: Allocator, v: []const u8) ![]const u32 {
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
            at = std.math.add(u32, at, len) catch return error.GroupsDoNotCoverTargets;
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
        return error.Usage;
    };
    if (o.label.len != 0) return trainTable(init, out, o, args);
    const tab = try readCsv(arena, io, o.data);
    if (tab.cols <= o.inputs) return error.NoTargetColumns;
    const n_out: u32 = @intCast(tab.cols - o.inputs);
    // Split each row into inputs and targets.
    const raw = try arena.alloc(f32, tab.rows * o.inputs);
    const y = try arena.alloc(f32, tab.rows * n_out);
    for (0..tab.rows) |r| {
        @memcpy(raw[r * o.inputs ..][0..o.inputs], tab.values[r * tab.cols ..][0..o.inputs]);
        @memcpy(y[r * n_out ..][0..n_out], tab.values[r * tab.cols + o.inputs ..][0..n_out]);
    }
    const loss = try parseLoss(arena, if (o.loss.len == 0) "mse" else o.loss, n_out);
    var place: Place = try .open(gpa, o.backend);
    defer place.close(gpa);
    var tr = try zneuro.recipe.train(gpa, io, o.recipe, loss, raw, y, o.inputs, n_out, tab.rows, place.where());
    defer tr.deinit(gpa);

    const bytes = try zneuro.model.encode(gpa, tr.encoding, tr.spec, tr.params);
    defer gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = o.out, .data = bytes });

    try out.print("{d} rows: {d} inputs ({d} after encoding), {d} targets, on the {s}\n", .{ tab.rows, o.inputs, tr.spec.inputs, n_out, @tagName(o.backend) });
    try printRun(out, &tr, o.recipe.keep_best);
    const sp = tr.held();
    if (sp.held_rows > 0) try report(gpa, out, tr.spec, tr.params, sp.held_x, sp.held_y, sp.held_rows, "held back");
    try out.print("saved {s}\n", .{o.out});
}

/// `zneuro train TABLE.csv --label COLUMN`: a raw table through
/// `zneuro.table`, the encoding saved in the model.
fn trainTable(init: std.process.Init, out: *std.Io.Writer, o: TrainOpts, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const classes = !std.mem.eql(u8, o.loss, "mse");
    if (classes and o.loss.len != 0 and !std.mem.eql(u8, o.loss, "softmax")) return error.BadLoss;
    var frame = try zneuro.table.readFile(gpa, io, o.data, null);
    defer frame.deinit();
    // The run record: begun before training, so a run that fails still says what it tried.
    const plain = try arena.alloc([]const u8, args.len);
    for (plain, args) |*d, s| d.* = s;
    var rec = try zneuro.runrec.begin(gpa, io, arena, o.record, "zneuro-train", plain, o.data, o.out, build_info.version, build_info.commit);
    defer if (rec) |*r| r.deinit();
    var ids: zneuro.runrec.Ids = if (rec != null) try .from(gpa, &frame, o.record.id_col) else .{ .gpa = gpa };
    defer ids.deinit();
    const rows = try zneuro.table.allRows(arena, frame.n_rows);
    var t = zneuro.table.Table.fit(gpa, &frame, rows, .{ .label = o.label, .drop = o.drop, .bins = o.bins, .max_levels = o.max_levels, .classes = classes }) catch |e| {
        switch (e) {
            error.NoLabelColumn => try out.print("{s} has no column named {s}\n", .{ o.data, o.label }),
            error.OneClass => try out.print("column {s} holds fewer than two different answers\n", .{o.label}),
            else => {},
        }
        return e;
    };
    defer t.deinit(gpa);
    const n_in = t.width();
    const n_out = t.outputs();
    const raw = try arena.alloc(f32, rows.len * n_in);
    const y = try arena.alloc(f32, rows.len * n_out);
    try t.apply(gpa, &frame, rows, raw);
    t.targets(gpa, &frame, rows, y) catch |e| {
        if (e == error.UnknownClass) try out.print("column {s} has rows with no answer\n", .{o.label});
        return e;
    };
    const loss = try parseLoss(arena, if (classes) "softmax" else "mse", n_out);
    var place: Place = try .open(gpa, o.backend);
    defer place.close(gpa);
    var tr = try zneuro.recipe.train(gpa, io, o.recipe, loss, raw, y, n_in, n_out, rows.len, place.where());
    defer tr.deinit(gpa);

    const bytes = try zneuro.model.encodeTable(gpa, tr.encoding, tr.spec, tr.params, &t);
    defer gpa.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = o.out, .data = bytes });

    try out.print("{d} rows: {d} columns became {d} inputs ({d} after encoding), on the {s}\n", .{ rows.len, t.columns.len, n_in, tr.spec.inputs, @tagName(o.backend) });
    for (t.columns) |col| switch (col.what) {
        .number => |n| try out.print("  {s}: number, {d} input{s}{s}\n", .{ col.name, col.width(), if (col.width() == 1) "" else "s", if (n.flag) " (one says: empty)" else "" }),
        .text => |levels| try out.print("  {s}: text, {d} values + other\n", .{ col.name, levels.len }),
    };
    for (t.left_out) |name| try out.print("  {s}: left out (more than {d} values)\n", .{ name, o.max_levels });
    if (classes) {
        try out.print("answer {s}:", .{t.label});
        for (t.classes) |c| try out.print(" {s}", .{c});
        try out.writeByte('\n');
    } else try out.print("answer {s}: a number\n", .{t.label});
    try printRun(out, &tr, o.recipe.keep_best);
    const sp = tr.held();
    if (sp.held_rows > 0) try report(gpa, out, tr.spec, tr.params, sp.held_x, sp.held_y, sp.held_rows, "held back");
    try out.print("saved {s}\n", .{o.out});
    if (rec) |*r| try recordTable(gpa, r, o, &t, &tr, raw, y, &ids, out);
}

/// The run record of a table network: its held-back rows (the ones early stopping watched,
/// never trained on) explained against training rows.
fn recordTable(gpa: Allocator, r: *zneuro.runrec.Run, o: TrainOpts, t: *const zneuro.table.Table, tr: *const zneuro.recipe.Trained, raw: []const f32, y: []const f32, ids: *const zneuro.runrec.Ids, out: *std.Io.Writer) !void {
    try r.putStruct("recipe", o.recipe);
    try r.putf("recipe.layers", "{any}", .{o.recipe.layers});
    try r.put("label", t.label);
    for (t.classes, 0..) |c, i| {
        var key: [32]u8 = undefined;
        try r.put(try std.mem.print(&key, "class.{d}", .{i}), c);
    }
    try r.putf("columns", "{d}", .{t.columns.len});
    try r.putf("inputs", "{d}", .{t.width()});
    for (t.left_out) |name| try r.put("left_out", name);
    try r.putf("steps.best", "{d}", .{tr.report.best_step});
    const w = t.width();
    const k = t.outputs();
    const n_held = tr.held().held_rows;
    const n_train = tr.rows - n_held;
    try r.putf("rows.train", "{d}", .{n_train});
    try r.putf("rows.held", "{d}", .{n_held});
    var score: ?f64 = null;
    var metric: []const u8 = "";
    if (n_held > 0) {
        const n_bg = @min(o.record.background, n_train);
        // Out-of-sample rows, then background rows (the first training rows: already shuffled).
        const pick = tr.order[n_train..];
        const bg = tr.order[0..n_bg];
        const x = try gpa.alloc(f32, (n_held + n_bg) * w);
        defer gpa.free(x);
        const yh = try gpa.alloc(f32, n_held * k);
        defer gpa.free(yh);
        for (pick, 0..) |row, i| {
            @memcpy(x[i * w ..][0..w], raw[row * w ..][0..w]);
            @memcpy(yh[i * k ..][0..k], y[row * k ..][0..k]);
        }
        for (bg, 0..) |row, i| @memcpy(x[(n_held + i) * w ..][0..w], raw[row * w ..][0..w]);
        var col: zneuro.runrec.Collector = try .init(gpa, r, o.record, ids);
        defer col.deinit();
        try col.add(.{ .tr = tr, .t = t, .x = x, .y = yh, .rows = pick, .n_bg = n_bg, .fold = 0 });
        try col.finish();
        score = col.score();
        metric = col.metric();
        if (score) |s| try r.putf("score.held", "{d}", .{s});
    } else try r.put("per_row_files", "skipped: nothing held back (--holdout 0)");
    try r.finish(.{ .label = t.label, .model = "network", .metric = metric, .score = score, .sample = "out", .rows = tr.rows });
    try out.print("record {s}\n", .{r.path});
}

/// `zneuro predict` for a model that carries a table encoding.
fn predictTable(init: std.process.Init, out: *std.Io.Writer, m: *const zneuro.model.Model, path: []const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const t = &m.table.?;
    var frame = try zneuro.table.readFile(gpa, init.io, path, t);
    defer frame.deinit();
    const rows = try zneuro.table.allRows(arena, frame.n_rows);
    const n_out = t.outputs();
    const raw = try arena.alloc(f32, rows.len * t.width());
    t.apply(gpa, &frame, rows, raw) catch |e| {
        switch (e) {
            error.MissingColumn => for (t.columns) |col| {
                if (frame.columnIndex(col.name) == null) try out.print("{s} lacks the column {s} the model was trained on\n", .{ path, col.name });
            },
            else => {},
        }
        return e;
    };
    const x = try m.encoding.applyAll(arena, raw, rows.len);
    if (t.hasAnswers(&frame)) {
        const y = try arena.alloc(f32, rows.len * n_out);
        try t.targets(gpa, &frame, rows, y);
        return report(gpa, out, m.spec, m.params, x, y, rows.len, "these rows");
    }
    const pred = try arena.alloc(f32, rows.len * n_out);
    try zneuro.eval.predictMean(gpa, m.spec, m.params, x, rows.len, pred);
    if (t.classes.len == 0) try out.print("{s}\n", .{t.label}) else for (t.classes, 0..) |c, k| {
        try out.print("{s}{s}={s}", .{ if (k > 0) "," else "", t.label, c });
    } else try out.writeByte('\n');
    for (0..rows.len) |r| {
        for (pred[r * n_out ..][0..n_out], 0..) |v, k| {
            if (k > 0) try out.writeByte(',');
            try out.print("{d:.6}", .{v});
        }
        try out.writeByte('\n');
    }
}

pub const challenge_usage =
    \\usage: zneuro challenge spirals|maze|galaxy|noisy|smooth|life|rule|tictactoe|brackets|connect|parity|sorting|volume|history LEVEL [--rows N] [train options]
    \\  a problem with a known answer, trained with the same options as
    \\  `zneuro train` (no DATA, --inputs or --loss) and scored exactly:
    \\  spirals LEVEL arms: share of test points right
    \\  maze LEVEL cells per side: share right, pixel centres right, redrawn exactly?
    \\  galaxy LEVEL = windings x 2: share of the variance explained (1 is perfect)
    \\  noisy LEVEL x 100 rows with noise, 5 inputs: share of the true function explained
    \\  smooth LEVEL x 1000 clean rows, 4 inputs: share of the variance explained
    \\  life LEVEL x LEVEL board, next generation: cells right, boards entirely right
    \\       e.g. zneuro challenge life 8 --blocks 16,16 --layers none
    \\  rule LEVEL = 0 square (Life), 1 plus, 2 x, 3 star reach 2, 4 wind; 10x10 boards
    \\       100-199: random neighbourhoods in a 5x5 window
    \\  volume LEVEL = 0 3D Life B5/S45 (26 neighbours), 1 faces (6), 2 edges (12),
    \\       3 corners (8); needing the whole volume: 4 births only under 20% alive,
    \\       5 survivors die over 30% alive, 6 flip all when the total is odd;
    \\       a stack of boards, --grid DxHxWx1 (default 8x8x8x1);
    \\       e.g. zneuro challenge volume 0 --blocks 16 --block-solid cube --layers none
    \\  history LEVEL = 0 plain Life, 1 Life with memory, 2 Life over space and time:
    \\       the next 8x8 board from the last three, stacked as a volume 3 deep
    \\       e.g. zneuro challenge history 1 --blocks 16 --block-solid cube --layers none
    \\  exact answers, tested on every input where the space allows:
    \\  tictactoe 0: who wins with perfect play (all 5,478 positions); 1: a best move (4,520)
    \\  brackets L: is a string of L brackets balanced (all 2^L strings)
    \\  connect N: are two marked cells joined on an NxN grid; 100+N: how many open regions
    \\  parity N: is the number of ones in N bits odd (all 2^N)
    \\  sorting K: the rank of each of K numbers (every ordering)
    \\       e.g. zneuro challenge rule 3 --blocks 8,8 --layers none --batch 16
    \\  --rows N               training rows for the pictures (default 20000; 5000 test rows)
    \\  e.g. zneuro challenge maze 16 --fourier 6 --layers 128,128,128 --schedule cosine
    \\
;

pub fn challenge(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const usage_err = struct {
        fn f(o: *std.Io.Writer, e: anyerror) !void {
            try o.print("{s}\n{s}", .{ @errorName(e), challenge_usage });
            return error.Usage;
        }
    }.f;
    if (args.len < 2) return usage_err(out, error.MissingChallenge);
    const kind = std.meta.stringToEnum(zneuro.challenges.Kind, args[0]) orelse return usage_err(out, error.UnknownChallenge);
    const level = std.fmt.parseInt(u32, args[1], 10) catch |e| return usage_err(out, e);
    var o: TrainOpts = .{};
    parseOptions(arena, args[2..], &o) catch |e| return usage_err(out, e);
    var c: zneuro.challenges.Challenge = .{ .kind = kind, .level = level };
    if (o.rows > 0) c.rows = o.rows;
    // volume: --grid DxHxWx1 sets the stack's shape (default 8x8x8).
    if (kind == .volume) if (o.recipe.grid) |g| {
        c.vol = .{ g.d, g.h, g.w };
    };
    var set = zneuro.challenges.make(gpa, c) catch |e| return usage_err(out, e);
    defer set.deinit(gpa);
    var place: Place = try .open(gpa, o.backend);
    defer place.close(gpa);
    var tr = try set.train(gpa, io, o.recipe, place.where());
    defer tr.deinit(gpa);
    const sc = try zneuro.challenges.score(gpa, &set, &tr);
    try out.print("{t} {d}: {d} training rows, inputs {d} ({d} after encoding), on the {t}\n", .{ kind, level, set.challenge.rows, set.inputs, tr.spec.inputs, o.backend });
    try printRun(out, &tr, o.recipe.keep_best);
    switch (kind) {
        .spirals => try out.print("test: {d:.4} right (chance {d:.4})\n", .{ sc.value, 1 / @as(f64, @floatFromInt(level)) }),
        .maze => try out.print("test: {d:.4} right; pixel centres {d:.4} right; redrawn exactly: {s}\n", .{ sc.value, sc.pixels, if (sc.redrawn) "yes" else "no" }),
        .galaxy, .noisy, .smooth => try out.print("test: {d:.4} of the variance explained (error {d:.4} of it)\n", .{ sc.value, sc.unexplained }),
        .life, .rule => try out.print("test: {d:.4} of cells right; {d:.4} of boards entirely right\n", .{ sc.value, sc.whole }),
        .volume => try out.print("test: {d:.4} of cells right; {d:.4} of volumes entirely right\n", .{ sc.value, sc.whole }),
        .history => try out.print("test: {d:.4} of the next board's cells right; {d:.4} of boards entirely right\n", .{ sc.value, sc.whole }),
        .sorting => try out.print("test (every ordering): {d:.4} of items ranked right; {d:.4} of lists entirely right\n", .{ sc.value, sc.whole }),
        .tictactoe, .brackets, .connect, .parity => try out.print("test ({d} rows{s}): {d:.4} right, balanced over the classes; {d:.4} of rows right\n", .{ set.challenge.test_rows, if (kind == .connect) "" else ", every input", sc.value, sc.whole }),
    }
    if (set.seen.len > 0) {
        if (sc.unseen_rows == 0)
            try out.print("  training drew every test input: no unseen inputs to test generalisation on\n", .{})
        else
            try out.print("  on the {d} test inputs training never drew: {d:.4} right; {d:.4} entirely right\n", .{ sc.unseen_rows, sc.unseen, sc.unseen_whole });
    }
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
    if (args.len != 2) {
        try out.writeAll(predict_usage);
        return error.Usage;
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[0], arena, .limited(1 << 30));
    var m = try zneuro.model.decode(gpa, bytes);
    defer m.deinit(gpa);
    if (m.table != null) return predictTable(init, out, &m, args[1]);
    const s = m.spec;
    const tab = try readCsv(arena, io, args[1]);
    const n_out = s.outputs();
    const n_in = m.encoding.raw;
    const with_targets = tab.cols == n_in + n_out;
    if (tab.cols != n_in and !with_targets) return error.ColumnsDoNotMatchModel;
    const raw = try arena.alloc(f32, tab.rows * n_in);
    const y = try arena.alloc(f32, tab.rows * n_out);
    for (0..tab.rows) |r| {
        @memcpy(raw[r * n_in ..][0..n_in], tab.values[r * tab.cols ..][0..n_in]);
        if (with_targets) @memcpy(y[r * n_out ..][0..n_out], tab.values[r * tab.cols + n_in ..][0..n_out]);
    }
    const x = try m.encoding.applyAll(arena, raw, tab.rows);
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
