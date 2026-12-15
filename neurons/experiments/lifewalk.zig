// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Data for the Life walkthrough page (docs/view/lifewalk.html): one small
//! network learning the Game of Life, saved at several moments of its
//! training so the page can replay how it comes to weigh some cells and
//! ignore others, and run the network itself on real boards.
//!
//! The network: on an 8x8 board, one block of a few detectors, each reading
//! the 5x5 window around a cell (25 weights and a bias; Life needs only
//! the inner 3x3, so the outer ring is there to be ignored), ReLU, then a
//! 1x1 answer per cell: two scores, dead and alive, from the detectors'
//! outputs. Trained with Adam on random boards and their next generation.
//!
//! Writes docs/view/lifewalk.json: the settings, the saved moments (step,
//! every weight, test score and loss), and test boards.
//!
//!   zig build neurons-lifewalk && zig-out/bin/lifewalk [--detectors=N] [--decay=F] [--seed=N]

const std = @import("std");
const version = @import("version");
const zn = @import("zneuro");
const cli_args = @import("args");
const ch = zn.challenges;
const spec = zn.spec;
const history = @import("history.zig");
const json = @import("json.zig");

const out_path = "docs/view/lifewalk.json";
const side = 8;
const k = 5;
const train_boards = 400;
const test_boards = 500;
const shown_boards = 6;
const batch = 16;
const lr: f32 = 0.01;
/// Training steps at which every weight is saved: every 20 while the rule
/// is being found (the first 600 steps), then sparser to the end.
const moments = blk: {
    var m: [31 + 6]usize = undefined;
    for (0..31) |i| m[i] = i * 20;
    for ([_]usize{ 800, 1000, 1500, 2000, 3000, 4000 }, 31..) |v, i| m[i] = v;
    break :blk m;
};

const Score = struct { cells: f64, boards: f64 };

/// Share of test cells right, and of test boards entirely right.
fn score(gpa: std.mem.Allocator, s: spec.Spec, params: []const f32, set: *const ch.Set, out: []f32) !Score {
    const rows = set.challenge.test_rows;
    try zn.eval.predictMean(gpa, s, params, set.tx, rows, out);
    const cells = set.groups.len;
    var right: usize = 0;
    var whole: usize = 0;
    for (0..rows) |row| {
        var row_right: usize = 0;
        for (0..cells) |c| {
            const o = out[row * set.outputs + 2 * c ..][0..2];
            const t = set.ty[row * set.outputs + 2 * c ..][0..2];
            if ((o[1] > o[0]) == (t[1] > t[0])) row_right += 1;
        }
        right += row_right;
        if (row_right == cells) whole += 1;
    }
    const n: f64 = @floatFromInt(rows);
    return .{ .cells = @as(f64, @floatFromInt(right)) / (n * @as(f64, @floatFromInt(cells))), .boards = @as(f64, @floatFromInt(whole)) / n };
}

/// A rule whose neighbourhood is not a tidy square, learned by a 5x5 block
/// of 16 detectors: at every moment, how much weight each of the 25 window
/// cells carries (conv.weightMap) and the test score. Shows the shape a
/// block settles on by itself.
const shape_rules = [_]struct { level: u32, name: []const u8 }{
    .{ .level = 4, .name = "Wind: reads only the three cells above" },
    .{ .level = ch.random_rules + 5, .name = "A random rule: three scattered cells and the cell itself" },
};
const shape_detectors = 16;

fn writeShape(gpa: std.mem.Allocator, io: std.Io, w: *std.Io.Writer, log: *std.Io.Writer, level: u32, name: []const u8) !void {
    var set = try ch.make(gpa, .{ .kind = .rule, .level = level, .rows = train_boards, .test_rows = 200 });
    defer set.deinit(gpa);
    const g = set.grid.?;
    const layers = [_]spec.Layer{ .convOn(g, shape_detectors, k, .relu), .convOn(g, 2, 1, .identity) };
    const s: spec.Spec = .{ .inputs = g.size(), .grid = g, .layers = &layers, .loss = set.loss() };
    try s.validate();
    var t: zn.Trainer = try .init(gpa, io, s, &.{0.003}, 1, .{ .backend = .cpu });
    defer t.deinit();
    try t.setData(set.x, set.y, train_boards);
    const params = try gpa.alloc(f32, s.paramCount());
    defer gpa.free(params);
    const out = try gpa.alloc(f32, set.challenge.test_rows * set.outputs);
    defer gpa.free(out);
    const rule = ch.ruleOf(level);
    // What the rule reads. Wind's own cell is in `needs` for every rule's
    // sake, but rule 110 never reads it.
    var reads = zn.conv.recentre(k, false, rule.needs(), rule.reach);
    if (rule.wind) reads[k * k / 2] = false;
    try w.writeAll("{\"name\":");
    try json.str(w, name);
    try w.writeAll(",\"reads\":");
    try json.bools(w, &reads);
    try w.writeAll(",\"moments\":[");
    var loss: [1]f32 = .{0};
    var step: usize = 0;
    var last: Score = undefined;
    for (moments, 0..) |at, mi| {
        if (at > step) try t.train(at - step, 8, &loss);
        step = at;
        try t.readParams(params);
        last = try score(gpa, s, params, &set, out);
        const map = try zn.conv.weightMap(gpa, s, params, 0);
        defer gpa.free(map);
        if (mi > 0) try w.writeAll(",");
        try w.print("{{\"step\":{d},\"cells_right\":{d:.4},\"map\":", .{ step, last.cells });
        try json.floats(w, map);
        try w.writeAll("}");
    }
    try w.writeAll("]}");
    try log.print("{s}: {d:.4} of cells right, {d:.3} of boards at the end\n", .{ name, last.cells, last.boards });
    try log.flush();
}

pub fn main(init: std.process.Init) !void {
    version.answer(init, "lifewalk");
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var log_buf: [4096]u8 = undefined;
    var lw = std.Io.File.stderr().writerStreaming(io, &log_buf);
    const log = &lw.interface;
    const args = try init.minimal.args.toSlice(arena);
    // Two detectors are enough for Life (not from every start: some seeds
    // stay at "dead everywhere"), and no decay: the outer ring's weights go
    // to zero on their own.
    var detectors: u32 = 2;
    var decay: f32 = 0;
    var seed: u64 = 1;
    for (args[1..]) |a| switch (cli_args.parse(a)) {
        .flag => |f| if (std.mem.eql(u8, f.key, "detectors")) {
            detectors = try std.fmt.parseInt(u32, f.val, 10);
        } else if (std.mem.eql(u8, f.key, "decay")) {
            decay = try std.fmt.parseFloat(f32, f.val);
        } else if (std.mem.eql(u8, f.key, "seed")) {
            seed = try std.fmt.parseInt(u64, f.val, 10);
        } else return error.UnknownOption,
        else => return error.UnknownOption,
    };

    var set = try ch.make(gpa, .{ .kind = .life, .level = side, .rows = train_boards, .test_rows = test_boards });
    defer set.deinit(gpa);
    const g = set.grid.?;
    const layers = [_]spec.Layer{ .convOn(g, detectors, k, .relu), .convOn(g, 2, 1, .identity) };
    const s: spec.Spec = .{ .inputs = g.size(), .grid = g, .layers = &layers, .loss = set.loss() };
    try s.validate();
    var t: zn.Trainer = try .init(gpa, io, s, &.{lr}, seed, .{ .backend = .cpu, .adam = .{ .weight_decay = decay } });
    defer t.deinit();
    try t.setData(set.x, set.y, train_boards);

    const params = try gpa.alloc(f32, s.paramCount());
    defer gpa.free(params);
    const out = try gpa.alloc(f32, test_boards * set.outputs);
    defer gpa.free(out);

    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    const stamp = try history.stampNow(arena, io);
    try w.writeAll("{");
    try stamp.writeJson(w);
    try w.print(",\"side\":{d},\"k\":{d},\"detectors\":{d},\"weights\":{d},\"train_boards\":{d},\"test_boards\":{d},\"batch\":{d},\"lr\":{d},\"decay\":{d},\"seed\":{d},\"moments\":[", .{
        side, k, detectors, s.paramCount(), train_boards, test_boards, batch, lr, decay, seed,
    });
    var loss: [1]f32 = .{0};
    var step: usize = 0;
    for (moments, 0..) |at, mi| {
        if (at > step) try t.train(at - step, batch, &loss);
        step = at;
        try t.readParams(params);
        const sc = try score(gpa, s, params, &set, out);
        // The loss per cell on the test boards (the softmax loss sums a board's cells).
        const test_loss = try zn.eval.loss(gpa, s, params, set.tx, set.ty, test_boards) / (side * side);
        if (mi > 0) try w.writeAll(",");
        try w.print("{{\"step\":{d},\"cells_right\":{d:.4},\"boards_right\":{d:.4},\"loss\":{d:.5},\"params\":", .{ step, sc.cells, sc.boards, test_loss });
        try json.floats(w, params);
        try w.writeAll("}");
        if (mi % 5 == 0 or mi + 1 == moments.len) {
            try log.print("step {d}: {d:.4} of cells right, {d:.3} of boards, loss {d:.4} a cell\n", .{ step, sc.cells, sc.boards, test_loss });
            try log.flush();
        }
    }
    // Test boards and the rule's answers, for the page to run the network on.
    try w.writeAll("],\"boards\":[");
    const cells = side * side;
    for (0..shown_boards) |b| {
        if (b > 0) try w.writeAll(",");
        var board: [cells]bool = undefined;
        var next_board: [cells]bool = undefined;
        for (0..cells) |c| {
            board[c] = set.tx[b * set.inputs + c] > 0.5;
            next_board[c] = set.ty[b * set.outputs + 2 * c + 1] > 0.5;
        }
        try w.writeAll("{\"board\":");
        try json.bools(w, &board);
        try w.writeAll(",\"next\":");
        try json.bools(w, &next_board);
        try w.writeAll("}");
    }
    // Two rules with lopsided neighbourhoods: the shape each block finds.
    try w.writeAll("],\"shapes\":[");
    for (shape_rules, 0..) |sr, i| {
        if (i > 0) try w.writeAll(",");
        try writeShape(gpa, io, w, log, sr.level, sr.name);
    }
    try w.writeAll("]}\n");
    try history.write(io, out_path, aw.written(), "", "");
    // How much weight the inner 3x3 carries against the outer ring.
    const map = try zn.conv.weightMap(gpa, s, params, 0);
    defer gpa.free(map);
    var inner: f64 = 0;
    var outer: f64 = 0;
    for (map, 0..) |m, p| {
        const y = p / k;
        const x = p % k;
        if (y >= 1 and y <= 3 and x >= 1 and x <= 3) inner += m / 9 else outer += m / 16;
    }
    try log.print("wrote {s}: {d} detectors, decay {d}, seed {d}; mean |weight| inner 3x3 {d:.3}, outer ring {d:.3}\n", .{ out_path, detectors, decay, seed, inner, outer });
    try log.flush();
}
