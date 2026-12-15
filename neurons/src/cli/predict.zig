// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! `zneuro predict MODEL DATA.csv`: a saved model's answers, or its score when the table
//! has the answers too.

const std = @import("std");
const zneuro = @import("zneuro");
const shared = @import("shared.zig");
const readCsv = shared.readCsv;
const report = shared.report;

pub const predict_usage =
    \\usage: zneuro predict MODEL DATA.csv
    \\  inputs only: prints the outputs as CSV (probabilities for softmax)
    \\  inputs and targets: prints the error and, for softmax, the share right
    \\  a model trained with --label reads a raw table, columns found by name:
    \\  with the answer column it prints the share right, without it one line
    \\  per row under a header naming the classes
    \\
;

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
