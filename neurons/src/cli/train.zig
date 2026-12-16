// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro train`: the same training method for any data. A CSV file holds one row per
//! example: the first N columns are the inputs, the rest are the targets. Only the data and
//! targets change; the options choose among the methods zneuro has measured (plans/zarbor/archive/neurons-PLAN-2026-11-30.md).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zneuro = @import("zneuro");
const version = @import("version");
const shared = @import("shared.zig");
const Table = shared.Table;
const readCsv = shared.readCsv;
const TrainOpts = shared.TrainOpts;
const parseOptions = shared.parseOptions;
const Place = shared.Place;
const printRun = shared.printRun;
const parseLoss = shared.parseLoss;
const report = shared.report;

pub const train_usage =
    \\usage: zneuro train DATA.csv --inputs=N [options]
    \\       zneuro train TABLE.csv --label=COLUMN [options]
    \\  --inputs=N             DATA.csv holds only numbers: the first N columns are
    \\                         inputs, the rest targets; a header line is skipped
    \\  --label=COLUMN         TABLE.csv has a header and may hold text and empty
    \\                         fields: COLUMN is the answer, every other column an
    \\                         input. A number is scaled (and flagged when empty), a
    \\                         text column gets one input per value. The encoding is
    \\                         saved in the model, so predict reads a raw table too.
    \\                         The answer is a class (--loss=softmax, the default
    \\                         here) or a number (--loss=mse)
    \\  --drop=COLUMN          with --label: leave a column out (repeatable)
    \\  --bins=B               with --label: each number column also as B bins
    \\  --max-levels=L         with --label: leave out text columns with more than
    \\                         L different values (default 65000)
    \\  --layers=64,64         hidden dense layers ("walls"), widths (default 64,64; none for none)
    \\  --grid=HxWxC           the inputs are an H x W grid with C values per cell;
    \\                         DxHxWxC: a volume, D such boards deep
    \\  --blocks=16,16         conv layers ("blocks") before the walls: channels of each;
    \\                         each cell sees the --block-k (default 3) patch around it
    \\                         below; with --layers=none the answer is per cell too
    \\  --block-patch=square|plus|x|diamond|star|above|upper_half
    \\                         which cells of the patch a block sees (default square)
    \\  --block-solid=cube|faces|edges|corners|star|ball|slab|column
    \\                         a 3D patch instead, --block-k deep too (volumes; k up to 5)
    \\  --block-hub            every block also reads a hub: the average of every cell
    \\                         below, so news from anywhere reaches every cell
    \\  --act=relu|tanh|leaky_relu|sigmoid|softplus|elu|identity
    \\                         hidden activation (default relu: measured better than tanh)
    \\  --optimizer=adam|momentum  --momentum=0.9
    \\  --weight-decay=W       pull every weight toward zero each step (default 0)
    \\  --dropout=D            zero each hidden output with chance D while training (default 0)
    \\  --fourier=F            each input scaled to [-1,1] plus sin/cos at F doubling
    \\                         frequencies (default 0); for fine detail, e.g. pictures, mazes
    \\  --schedule=constant|step:EVERY:FACTOR|cosine[:MIN]
    \\                         how the learning rate falls over the run
    \\  --loss=mse|softmax|softmax:A,B,...
    \\                         mse for numbers; softmax for one choice among the
    \\                         targets, or several groups of A, B, ... targets
    \\  --lr=0.003 --batch=32 --steps=20000 --seed=1
    \\  --holdout=0.1          share held back to watch; 0 turns early stopping off
    \\  --check-every=100 --patience=50
    \\  --keep-last            end at the last step, not the best checked one
    \\  --no-shuffle           keep the file's row order (rows are shuffled by default)
    \\  --ensemble=P           train P networks from different starts; predict averages them
    \\  --backend=cpu|vk       (default cpu)
    \\  --out=MODEL            where to save (default model.zn)
    \\
++ zneuro.runrec.usage;

fn parseTrain(arena: Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !TrainOpts {
    if (args.len == 0) return error.NoData;
    var o: TrainOpts = .{ .data = args[0] };
    try parseOptions(arena, out, args[1..], &o);
    if (o.inputs == 0 and o.label.len == 0) return error.NoInputs;
    if (o.inputs != 0 and o.label.len != 0) return error.InputsOrLabelNotBoth;
    return o;
}

pub fn train(init: std.process.Init, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    const o = parseTrain(arena, out, args) catch |e| {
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
    var rec = try zneuro.runrec.begin(gpa, io, arena, o.record, "zneuro-train", plain, o.data, o.out, version.number, version.commit);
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
