// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Data for the patch page (docs/view/patches.html): what a block sees and
//! what it learned, rule by rule. For every grid rule shapeproof uses (the
//! 5 named ones and the first 12 random ones) on 10x10 boards:
//!
//!   1. train a 5x5 square block (16 channels, then a 1x1 answer per cell)
//!      on `boards` training boards;
//!   2. read where its weights went (conv.weightMap) and keep the positions
//!      with at least 0.3 of the largest (conv.maskFrom): the read-off shape;
//!   3. train that shape alone from the same start and data order;
//!   4. score both on 500 test boards, and keep a few test boards with each
//!      network's chance per cell of being alive.
//!
//! The rule's own neighbourhood (Rule.needs) goes alongside, so the page can
//! show the read-off shape against the true one. The data-efficiency curves
//! (boards right against training boards, per network) come from
//! docs/history/shapeproof.tsv, the latest run in it.
//!
//! Writes docs/view/patches.json.
//!
//!   zig build patchview && zig-out/bin/patchview [BOARDS] [dry]

const std = @import("std");
const zn = @import("zneuro");
const ch = zn.challenges;
const Recipe = zn.recipe.Recipe;
const history = @import("history.zig");

const out_path = "docs/view/patches.json";
const curves_path = "docs/history/shapeproof.tsv";
const random_n = 12;
const test_boards = 500;
const shown_boards = 4;
const read_cut = 0.3;
/// Every rule is shown in a 5x5 window (reach 2), whatever its own reach.
const win = 5;

const sixteen: []const u32 = &.{16};
const none: []const u32 = &.{};

fn square5(steps: usize) Recipe {
    return .{ .layers = none, .blocks = sixteen, .block_k = win, .batch = 8, .steps = steps, .holdout = 0, .seed = 100, .shuffle_seed = 100 };
}

/// Weights a masked network actually uses: masked-out window positions
/// hold stored zeros in every channel of the first block (one input channel).
fn used(s: zn.Spec, mask: zn.spec.Mask) usize {
    const dropped: usize = win * win - @popCount(mask);
    return s.paramCount() - dropped * sixteen[0];
}

/// A mask over a (2·reach + 1)² window as 25 cells of the 5x5 window.
fn to5(mask: zn.spec.Mask, reach: u32) [win * win]bool {
    var cells: [win * win]bool = @splat(false);
    const k = 2 * reach + 1;
    const off = 2 - reach;
    for (0..k) |y| for (0..k) |x| {
        if ((mask >> @intCast(y * k + x)) & 1 == 1) cells[(y + off) * win + x + off] = true;
    };
    return cells;
}

fn writeCells(w: *std.Io.Writer, cells: []const bool) !void {
    try w.writeAll("[");
    for (cells, 0..) |c, i| try w.print("{s}{d}", .{ if (i > 0) "," else "", @intFromBool(c) });
    try w.writeAll("]");
}

fn writeFloats(w: *std.Io.Writer, vals: anytype) !void {
    try w.writeAll("[");
    for (vals, 0..) |v, i| try w.print("{s}{d:.4}", .{ if (i > 0) "," else "", v });
    try w.writeAll("]");
}

/// JSON string body: the rule names have no quotes or backslashes, but
/// check rather than trust.
fn writeStr(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeAll("\"");
    for (s) |c| switch (c) {
        '"', '\\' => try w.print("\\{c}", .{c}),
        else => try w.writeByte(c),
    };
    try w.writeAll("\"");
}

const Net = struct {
    tr: zn.recipe.Trained,
    score: ch.Score,
    /// Chance alive per cell of the shown test boards.
    alive: []f32,
};

fn trainNet(gpa: std.mem.Allocator, io: std.Io, set: *const ch.Set, r: Recipe) !Net {
    var tr = try set.train(gpa, io, r, .{});
    errdefer tr.deinit(gpa);
    const sc = try ch.score(gpa, set, &tr);
    const cells = ch.rule_side * ch.rule_side;
    const out = try gpa.alloc(f32, shown_boards * set.outputs);
    defer gpa.free(out);
    try tr.predict(gpa, set.tx[0 .. shown_boards * set.inputs], shown_boards, out);
    const alive = try gpa.alloc(f32, shown_boards * cells);
    for (alive, 0..) |*a, i| a.* = out[2 * i + 1];
    return .{ .tr = tr, .score = sc, .alive = alive };
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var log_buf: [4096]u8 = undefined;
    var lw = std.Io.File.stderr().writerStreaming(io, &log_buf);
    const log = &lw.interface;

    const args = try init.minimal.args.toSlice(arena);
    var boards: usize = 50;
    var dry = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "dry")) {
            dry = true;
        } else boards = std.fmt.parseInt(usize, a, 10) catch {
            try log.print("usage: patchview [BOARDS] [dry]\n", .{});
            return log.flush();
        };
    }
    if (boards == 0) {
        try log.print("patchview: BOARDS must be at least 1\n", .{});
        return log.flush();
    }
    const steps: usize = if (dry) 400 else 4000;

    var levels: std.ArrayList(u32) = .empty;
    for (0..ch.rules.len) |i| try levels.append(arena, @intCast(i));
    for (0..random_n) |i| try levels.append(arena, @intCast(ch.random_rules + i));
    if (dry) levels.shrinkRetainingCapacity(2);

    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    const stamp = try history.stampNow(arena, io);
    try w.print("{{\"date\":\"{s}\",\"commit\":\"{s}\",\"dirty\":{s},\"boards\":{d},\"steps\":{d},\"test_boards\":{d},\"side\":{d},\"read_cut\":{d},\"rules\":[", .{
        stamp.date, stamp.commit, if (stamp.dirty) "true" else "false", boards, steps, test_boards, ch.rule_side, read_cut,
    });

    const t0 = std.Io.Clock.awake.now(io);
    for (levels.items, 0..) |lv, ri| {
        const rule = ch.ruleOf(lv);
        var set = try ch.make(gpa, .{ .kind = .rule, .level = lv, .rows = boards, .test_rows = test_boards });
        defer set.deinit(gpa);

        var sq = try trainNet(gpa, io, &set, square5(steps));
        defer sq.tr.deinit(gpa);
        defer gpa.free(sq.alive);
        const map = try zn.conv.weightMap(gpa, sq.tr.spec, sq.tr.params, 0);
        defer gpa.free(map);
        const read = zn.conv.maskFrom(map, read_cut);

        var r2 = square5(steps);
        r2.block_mask = read;
        var ro = try trainNet(gpa, io, &set, r2);
        defer ro.tr.deinit(gpa);
        defer gpa.free(ro.alive);

        var top: f64 = 0;
        for (map) |m| top = @max(top, m);
        const needs = to5(rule.needs(), rule.reach);
        const read_cells = to5(read, 2);

        if (ri > 0) try w.writeAll(",");
        try w.print("{{\"level\":{d},\"name\":", .{lv});
        if (lv >= ch.random_rules) {
            const nm = try arena.print("random {d}", .{lv - ch.random_rules});
            try writeStr(w, nm);
        } else try writeStr(w, rule.name);
        try w.print(",\"wind\":{s},\"born\":{d},\"survive\":{d},\"needs\":", .{ if (rule.wind) "true" else "false", rule.born, rule.survive });
        try writeCells(w, &needs);
        try w.writeAll(",\"weight_map\":");
        // Shares of the largest, so every rule reads on the same 0..1 scale.
        var shares: [win * win]f64 = undefined;
        for (&shares, map) |*s, m| s.* = if (top > 0) m / top else 0;
        try writeFloats(w, &shares);
        try w.writeAll(",\"read_off\":");
        try writeCells(w, &read_cells);
        try w.print(",\"square5\":{{\"weights\":{d},\"boards_right\":{d:.4},\"cells_right\":{d:.4},\"secs\":{d:.3}}}", .{
            sq.tr.spec.paramCount(), sq.score.whole, sq.score.value, sq.tr.secs,
        });
        try w.print(",\"read\":{{\"weights\":{d},\"boards_right\":{d:.4},\"cells_right\":{d:.4},\"secs\":{d:.3}}}", .{
            used(ro.tr.spec, read), ro.score.whole, ro.score.value, ro.tr.secs,
        });
        // The shown test boards: the board, the rule's answer, each net's
        // chance alive per cell.
        const cells = ch.rule_side * ch.rule_side;
        try w.writeAll(",\"examples\":[");
        for (0..shown_boards) |b| {
            if (b > 0) try w.writeAll(",");
            var board: [cells]bool = undefined;
            var truth: [cells]bool = undefined;
            for (0..cells) |c| {
                board[c] = set.tx[b * set.inputs + c] > 0.5;
                truth[c] = set.ty[b * set.outputs + 2 * c + 1] > 0.5;
            }
            try w.writeAll("{\"board\":");
            try writeCells(w, &board);
            try w.writeAll(",\"next\":");
            try writeCells(w, &truth);
            try w.writeAll(",\"square5\":");
            try writeFloats(w, sq.alive[b * cells ..][0..cells]);
            try w.writeAll(",\"read\":");
            try writeFloats(w, ro.alive[b * cells ..][0..cells]);
            try w.writeAll("}");
        }
        try w.writeAll("]}");
        try log.print("{s}: square 5x5 {d:.3} boards right, read-off {d:.3} ({d} of 25 cells)\n", .{
            rule.name, sq.score.whole, ro.score.whole, @popCount(read),
        });
        try log.flush();
    }
    try w.writeAll("],\"curves\":[");

    // The latest run in shapeproof's history: rule, boards, network, boards right.
    const tsv = try history.read(arena, io, curves_path);
    var latest: []const u8 = "";
    var lines = std.mem.tokenizeScalar(u8, tsv, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line| {
        const date = line[0 .. std.mem.findScalar(u8, line, '\t') orelse continue];
        if (std.mem.order(u8, date, latest) == .gt) latest = date;
    }
    var first = true;
    lines.reset();
    _ = lines.next();
    while (lines.next()) |line| {
        var f = std.mem.splitScalar(u8, line, '\t');
        var col: [10][]const u8 = undefined;
        var n: usize = 0;
        while (f.next()) |v| : (n += 1) if (n < col.len) {
            col[n] = v;
        };
        if (n < 8 or !std.mem.eql(u8, col[0], latest)) continue;
        try w.print("{s}[{s},{s},", .{ if (first) "" else ",", col[3], col[4] });
        try writeStr(w, col[5]);
        try w.print(",{s}]", .{col[7]});
        first = false;
    }
    try w.print("],\"curves_date\":\"{s}\"}}\n", .{latest});

    try history.write(io, out_path, aw.written(), "", "");
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    try log.print("wrote {s} in {d:.1} s\n", .{ out_path, secs });
    try log.flush();
}
