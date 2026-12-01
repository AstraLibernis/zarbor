// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Group hubs (docs/PLAN.md "Group hubs"): a network that reads, besides a passenger's own
//! row, a learned summary of a chosen group of other rows: the passengers who share a ticket,
//! a surname, a cabin. Which rows form a group is chosen (a key); what to read from them is
//! learned (a hub over the group's inputs).
//!
//! One board per passenger, a row of `max_cells` cells: cell 0 is the passenger, cells 1.. the
//! other members of their group, the rest padding (all zeros). Each cell holds a member's table
//! encoding, "present", and "survived" / "died", filled only for members in the training part
//! and never for cell 0 (mode `fates`; mode `features` leaves them empty). Only cell 0 has a
//! target. The network: one block of 1 x 1 cells with a hub (each cell also reads the average
//! over the board's inputs, an exact sum over the members since padding is zero), then a 1 x 1
//! output per cell.
//!
//! Leakage: a passenger's own answer is never in its board; a held-out passenger's answer is in
//! no board of its fold (tests below). Random groups of the same sizes as tickets are the
//! control: with no leakage they gain nothing.
//!
//!   zig build hubgroups && zig-out/bin/hubgroups TABLE.csv LABEL runs=DIR [dry]

const std = @import("std");
const zn = @import("zneuro");
const build_options = @import("build_options");
const history = @import("history.zig");
const tablecv = @import("tablecv.zig");
const tb = zn.table;
const record = zn.runrec.record;
const Allocator = std.mem.Allocator;

pub const max_cells = 8;
const starts = 3;
const header = "date\tcommit\tdirty\ttable\tkey\tmode\tstart\tright\tright_grouped\tright_alone\tfold_sd\tsecs\n";
const history_path = "docs/history/hubgroups.tsv";

/// The network over a board. `one`: one block of 32 with a hub over the inputs (exact: padding
/// is zero). `deep_first`: two blocks, the hub on the first only (same depth, same clean hub).
/// `deep_all`: two blocks, both with a hub; the second averages a hidden layer, where padding
/// cells are not zero (their output is the activation of the bias), so empty cells enter it.
pub const Arch = enum {
    one,
    deep_first,
    deep_all,

    fn recipe(a: Arch, seed: u64) zn.recipe.Recipe {
        const base: zn.recipe.Recipe = .{ .seed = seed, .layers = &.{}, .block_k = 1, .block_hub = true };
        var r = base;
        switch (a) {
            .one => {
                r.blocks = &.{32};
                r.hub_blocks = 1;
            },
            .deep_first => {
                r.blocks = &.{ 32, 32 };
                r.hub_blocks = 1;
            },
            .deep_all => {
                r.blocks = &.{ 32, 32 };
                r.hub_blocks = 0;
            },
        }
        return r;
    }
};

/// A column's text names the group: rows with the same text (up to `stop`, if given) share
/// one. Spelled `COLUMN` or `COLUMN/STOP` on the command line (`Name/,`: Titanic's surname).
pub const Column = struct {
    spec: []const u8,
    name: []const u8,
    stop: ?u8 = null,

    pub fn parse(spec: []const u8) error{BadKey}!Column {
        const slash = std.mem.findScalar(u8, spec, '/') orelse
            return if (spec.len == 0) error.BadKey else .{ .spec = spec, .name = spec };
        if (slash == 0 or spec.len != slash + 2) return error.BadKey;
        return .{ .spec = spec, .name = spec[0..slash], .stop = spec[slash + 1] };
    }
};

/// Which rows form a group: none, a column's text, or (the control) random groups with the
/// sizes of a column's groups.
pub const Key = union(enum) {
    none,
    column: Column,
    random: Column,

    pub fn label(k: Key, gpa: Allocator) ![]const u8 {
        return switch (k) {
            .none => "none",
            .column => |c| c.spec,
            .random => |c| try gpa.print("random (sizes of {s})", .{c.spec}),
        };
    }
};

/// Titanic's keys, used when none are named: ticket, surname, cabin.
const titanic_keys = [_][]const u8{ "Ticket", "Name/,", "Cabin" };

pub const Mode = enum { features, fates };

/// Per row, its group's id, or -1 for a row in no group (alone, or an empty key field).
pub fn groupsOf(gpa: Allocator, f: *const tb.Frame, key: Key, seed: u64) ![]i32 {
    const g = try gpa.alloc(i32, f.n_rows);
    errdefer gpa.free(g);
    @memset(g, -1);
    switch (key) {
        .none => {},
        .column => |col| {
            const c = f.columnIndex(col.name) orelse return error.NoGroupColumn;
            try idsByText(gpa, f, c, g, col.stop);
        },
        .random => |col| {
            // The column's group sizes, members drawn at random: the same sizes, no real link.
            const t = try groupsOf(gpa, f, .{ .column = col }, seed);
            defer gpa.free(t);
            const order = try tb.allRows(gpa, f.n_rows);
            defer gpa.free(order);
            var prng: std.Random.DefaultPrng = .init(seed);
            prng.random().shuffle(u32, order);
            for (order, t) |row, id| g[row] = id;
        },
    }
    return g;
}

/// Rows with the same text in column `c` (up to `stop`, if given) share an id; empty fields none.
fn idsByText(gpa: Allocator, f: *const tb.Frame, c: usize, g: []i32, stop: ?u8) !void {
    var ids: TextIds = .{};
    defer ids.deinit(gpa);
    try ids.assign(gpa, f, c, g, stop);
}

/// Group ids by text, shared across frames: the same text in two files is one group.
pub const TextIds = struct {
    map: std.array_hash_map.String(i32) = .empty,

    pub fn deinit(t: *TextIds, gpa: Allocator) void {
        for (t.map.keys()) |k| gpa.free(k);
        t.map.deinit(gpa);
    }

    pub fn assign(t: *TextIds, gpa: Allocator, f: *const tb.Frame, c: usize, g: []i32, stop: ?u8) !void {
        // A number column has no text to cut ("0001_01" reads as 101): every row would be alone.
        if (stop != null and f.kinds[c] != .categorical) return error.KeyCutOnNumberColumn;
        var text_buf: [64]u8 = undefined;
        for (g, 0..) |*out, r| {
            const v = f.values[c][r];
            if (std.math.isNan(v)) continue;
            var text: []const u8 = if (f.kinds[c] == .categorical)
                f.levels[c][@intFromFloat(v)] // zsnag:ok: a categorical value is its level's index
            else
                try std.mem.print(&text_buf, "{d}", .{v});
            if (stop) |s| if (std.mem.findScalar(u8, text, s)) |at| {
                text = text[0..at];
            };
            if (text.len == 0) continue;
            const e = try t.map.getOrPut(gpa, text);
            if (!e.found_existing) {
                // Own the key: `text` may be a buffer the next row overwrites.
                e.key_ptr.* = try gpa.dupe(u8, text);
                e.value_ptr.* = @intCast(t.map.count() - 1);
            }
            out.* = e.value_ptr.*;
        }
    }
};

/// Each row's other group members, in row order, at most `max_cells - 1`. Caller frees with
/// `freeMembers`.
pub fn membersOf(gpa: Allocator, g: []const i32) ![][]u32 {
    var by: std.array_hash_map.Auto(i32, std.ArrayList(u32)) = .empty;
    defer {
        for (by.values()) |*l| l.deinit(gpa);
        by.deinit(gpa);
    }
    for (g, 0..) |id, r| if (id >= 0) {
        const e = try by.getOrPut(gpa, id);
        if (!e.found_existing) e.value_ptr.* = .empty;
        try e.value_ptr.append(gpa, @intCast(r));
    };
    const m = try gpa.alloc([]u32, g.len);
    var made: usize = 0;
    errdefer freeMembers(gpa, m[0..made]);
    for (g, 0..) |id, r| {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(gpa);
        if (id >= 0) for (by.get(id).?.items) |o| {
            if (o == r) continue;
            if (list.items.len == max_cells - 1) break;
            try list.append(gpa, o);
        };
        m[r] = try list.toOwnedSlice(gpa);
        made += 1;
    }
    return m;
}

pub fn freeMembers(gpa: Allocator, m: [][]u32) void {
    for (m) |x| gpa.free(x);
    gpa.free(m);
}

/// The boards of `rows`: `max_cells` cells of `w + 3` inputs each (encoding, present, survived,
/// died). `x` holds every row's encoding (`w` each), `survived[r]` row r's answer, `known[r]`
/// whether row r's answer may be shown (training part). Cell 0's answer is never shown.
pub fn boards(x: []const f32, w: usize, members: []const []const u32, survived: []const bool, known: []const bool, mode: Mode, rows: []const u32, out: []f32) void {
    const c = w + 3;
    const per = max_cells * c;
    std.debug.assert(out.len == rows.len * per);
    @memset(out, 0);
    for (rows, 0..) |r, i| {
        const b = out[i * per ..][0..per];
        fillCell(b[0..c], x[r * w ..][0..w], null);
        for (members[r], 1..) |m, cell| {
            const fate: ?bool = if (mode == .fates and known[m]) survived[m] else null;
            fillCell(b[cell * c ..][0..c], x[m * w ..][0..w], fate);
        }
    }
}

fn fillCell(cell: []f32, enc: []const f32, fate: ?bool) void {
    const w = enc.len;
    @memcpy(cell[0..w], enc);
    cell[w] = 1;
    if (fate) |s| cell[w + @as(usize, if (s) 1 else 2)] = 1;
}

const Score = struct {
    right: usize = 0,
    rows: usize = 0,
    right_grouped: usize = 0,
    grouped: usize = 0,
    fold: [tablecv.n_folds]f64 = @splat(0),
    fn share(a: usize, b: usize) f64 {
        return if (b == 0) std.math.nan(f64) else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(b));
    }
};

/// Knock-outs and shuffles measured on held-out boards: the score lost.
const Probe = struct {
    tr: *const zn.recipe.Trained,
    gpa: Allocator,
    xb: []const f32,
    work: []f32,
    y: []const f32,
    n: usize,
    c: usize,
    /// Own columns: [off[i], off[i + 1]) of cell 0's encoding.
    off: []const usize,

    fn accuracy(p: *Probe, b: []const f32) !f64 {
        const k = 2 * max_cells;
        const out = try p.gpa.alloc(f32, p.n * k);
        defer p.gpa.free(out);
        try p.tr.predict(p.gpa, b, p.n, out);
        var right: usize = 0;
        for (0..p.n) |i| right += @intFromBool(std.mem.findMax(f32, out[i * k ..][0..2]) == std.mem.findMax(f32, p.y[i * 2 ..][0..2]));
        return @as(f64, @floatFromInt(right)) / @as(f64, @floatFromInt(p.n));
    }

    /// `inspect.Scorer`: cell 0's column `col` taken from boards `order`.
    fn own(ctx: *anyopaque, col: ?usize, order: []const u32) anyerror!f64 {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        @memcpy(p.work, p.xb);
        const per = max_cells * p.c;
        if (col) |ci| for (order, 0..) |src, i| {
            @memcpy(p.work[i * per ..][p.off[ci]..p.off[ci + 1]], p.xb[src * per ..][p.off[ci]..p.off[ci + 1]]);
        };
        return p.accuracy(p.work);
    }

    /// The boards with one column zeroed in every member (cells 1..), cell 0 untouched: how much
    /// the network reads that column from the group.
    fn knockMembersColumn(p: *Probe, ci: usize) !f64 {
        @memcpy(p.work, p.xb);
        const per = max_cells * p.c;
        for (0..p.n) |i| for (1..max_cells) |cell| {
            @memset(p.work[i * per + cell * p.c ..][p.off[ci]..p.off[ci + 1]], 0);
        };
        return p.accuracy(p.work);
    }

    /// The boards with every member removed (each passenger alone), or only the fates hidden.
    fn knockOut(p: *Probe, fates_only: bool) !f64 {
        @memcpy(p.work, p.xb);
        const per = max_cells * p.c;
        for (0..p.n) |i| for (1..max_cells) |cell| {
            const cl = p.work[i * per + cell * p.c ..][0..p.c];
            if (fates_only) @memset(cl[p.c - 2 ..], 0) else @memset(cl, 0);
        };
        return p.accuracy(p.work);
    }
};

/// Trains on four parts and scores the fifth, for each part; writes the record's per-row file
/// and adds up what each fold's network relies on.
fn crossValidate(gpa: Allocator, io: std.Io, f: *const tb.Frame, fold: []const u32, opt: tb.Options, members: []const []const u32, mode: Mode, recipe: zn.recipe.Recipe, where: zn.recipe.Where, preds: *record.Table, found: *Found) !Score {
    var score: Score = .{};
    const n = f.n_rows;
    var train_rows: std.ArrayList(u32) = .empty;
    defer train_rows.deinit(gpa);
    var held_rows: std.ArrayList(u32) = .empty;
    defer held_rows.deinit(gpa);
    const all = try tb.allRows(gpa, n);
    defer gpa.free(all);
    for (0..tablecv.n_folds) |k| {
        train_rows.clearRetainingCapacity();
        held_rows.clearRetainingCapacity();
        for (fold, 0..) |part, row| try (if (part == k) &held_rows else &train_rows).append(gpa, @intCast(row));
        var t = try tb.Table.fit(gpa, f, train_rows.items, opt);
        defer t.deinit(gpa);
        if (t.outputs() != 2) return error.TwoClassesOnly;
        const w = t.width();
        const c = w + 3;
        const per = max_cells * c;
        const x = try gpa.alloc(f32, n * w);
        defer gpa.free(x);
        try t.apply(gpa, f, all, x);
        const y = try gpa.alloc(f32, n * 2);
        defer gpa.free(y);
        try t.targets(gpa, f, all, y);
        // The surviving class: the one that sorts last ("1"), as zarbor counts it.
        const hi: usize = if (std.mem.lessThan(u8, t.classes[0], t.classes[1])) 1 else 0;
        const survived = try gpa.alloc(bool, n);
        defer gpa.free(survived);
        const known = try gpa.alloc(bool, n);
        defer gpa.free(known);
        for (survived, known, 0..) |*s, *kn, r| {
            s.* = y[r * 2 + hi] > 0.5;
            kn.* = fold[r] != k;
        }

        // Training boards: targets on cell 0 only.
        const nt = train_rows.items.len;
        const xt = try gpa.alloc(f32, nt * per);
        defer gpa.free(xt);
        boards(x, w, members, survived, known, mode, train_rows.items, xt);
        const yt = try gpa.alloc(f32, nt * 2 * max_cells);
        defer gpa.free(yt);
        @memset(yt, 0);
        for (train_rows.items, 0..) |r, i| @memcpy(yt[i * 2 * max_cells ..][0..2], y[r * 2 ..][0..2]);
        var groups: [max_cells]zn.spec.Group = undefined;
        for (&groups, 0..) |*g, i| g.* = .{ .start = @intCast(2 * i), .len = 2 };
        var r = recipe;
        r.grid = .{ .h = 1, .w = max_cells, .c = @intCast(c) };
        var tr = try zn.recipe.train(gpa, io, r, .{ .softmax_groups = &groups }, xt, yt, @intCast(per), 2 * max_cells, nt, where);
        defer tr.deinit(gpa);

        // Held-out boards.
        const nh = held_rows.items.len;
        const xh = try gpa.alloc(f32, nh * per);
        defer gpa.free(xh);
        boards(x, w, members, survived, known, mode, held_rows.items, xh);
        const yh = try gpa.alloc(f32, nh * 2);
        defer gpa.free(yh);
        for (held_rows.items, 0..) |row, i| @memcpy(yh[i * 2 ..][0..2], y[row * 2 ..][0..2]);
        const out = try gpa.alloc(f32, nh * 2 * max_cells);
        defer gpa.free(out);
        try tr.predict(gpa, xh, nh, out);
        var right: usize = 0;
        for (held_rows.items, 0..) |row, i| {
            const p = out[i * 2 * max_cells ..][0..2];
            const ok = std.mem.findMax(f32, p) == std.mem.findMax(f32, yh[i * 2 ..][0..2]);
            right += @intFromBool(ok);
            if (members[row].len > 0) {
                score.grouped += 1;
                score.right_grouped += @intFromBool(ok);
            }
            const ps = p[hi];
            try preds.int(row);
            try preds.cell("");
            try preds.int(k);
            try preds.cell("out");
            try preds.int(@intFromBool(survived[row]));
            try preds.int(0);
            try preds.num(ps);
            try preds.num(@log(@max(@as(f64, ps), 1e-7) / @max(@as(f64, p[1 - hi]), 1e-7)));
            try preds.end();
        }
        score.right += right;
        score.rows += nh;
        score.fold[k] = Score.share(right, nh);

        // What it relies on: own columns shuffled; the group and the fates knocked out.
        const off = try gpa.alloc(usize, t.columns.len + 1);
        defer gpa.free(off);
        off[0] = 0;
        for (t.columns, 0..) |col, i| off[i + 1] = off[i] + col.width();
        const work = try gpa.alloc(f32, xh.len);
        defer gpa.free(work);
        var probe: Probe = .{ .tr = &tr, .gpa = gpa, .xb = xh, .work = work, .y = yh, .n = nh, .c = c, .off = off };
        const base = try probe.accuracy(xh);
        if (k == 0) {
            found.names = try gpa.alloc([]const u8, t.columns.len);
            for (found.names, t.columns) |*nm, col| nm.* = try gpa.dupe(u8, col.name);
        } else {
            if (t.columns.len != found.names.len) return error.ColumnsDifferBetweenParts;
            for (found.names, t.columns) |nm, col| if (!std.mem.eql(u8, nm, col.name)) return error.ColumnsDifferBetweenParts;
        }
        const mean = try gpa.alloc(f64, t.columns.len);
        const sd = try gpa.alloc(f64, t.columns.len);
        defer gpa.free(sd);
        _ = try zn.runrec.inspect.permutation(gpa, nh, t.columns.len, 5, k + 1, true, .{ .ctx = &probe, .score = Probe.own }, mean, sd);
        found.own[k] = mean;
        const mem = try gpa.alloc(f64, t.columns.len);
        for (mem, 0..) |*v, ci| v.* = base - try probe.knockMembersColumn(ci);
        found.members[k] = mem;
        found.group[k] = base - try probe.knockOut(false);
        found.fates[k] = base - try probe.knockOut(true);
    }
    return score;
}

/// What the network relied on, per fold: each own column's permutation drop, and the accuracy
/// lost with the group removed or only its fates hidden.
const Found = struct {
    names: [][]const u8 = &.{},
    own: [tablecv.n_folds][]f64 = @splat(&.{}),
    /// Per column: accuracy lost with that column zeroed in every member.
    members: [tablecv.n_folds][]f64 = @splat(&.{}),
    group: [tablecv.n_folds]f64 = @splat(0),
    fates: [tablecv.n_folds]f64 = @splat(0),

    fn deinit(fd: *Found, gpa: Allocator) void {
        for (fd.names) |nm| gpa.free(nm);
        gpa.free(fd.names);
        for (fd.own) |o| gpa.free(o);
        for (fd.members) |o| gpa.free(o);
    }
};

fn meanSd(xs: []const f64) [2]f64 {
    var m: f64 = 0;
    for (xs) |v| m += v / @as(f64, @floatFromInt(xs.len));
    var ss: f64 = 0;
    for (xs) |v| ss += (v - m) * (v - m);
    return .{ m, @sqrt(ss / @as(f64, @floatFromInt(xs.len - 1))) };
}

fn featureRow(t: *record.Table, column: []const u8, measure: []const u8, ms: [2]f64) !void {
    try t.cell(column);
    try t.cell(column);
    try t.cell(measure);
    try t.num(ms[0]);
    try t.num(ms[1]);
    try t.cell("out");
    try t.end();
}

/// A Kaggle submission: trained on every row of the training file, the test passengers
/// predicted. Groups by ticket across both files: a test passenger's board holds the training
/// passengers on their ticket (fates shown, with `fates`) and other test passengers (features
/// only), as a held-out passenger's did in cross-validation. The starts' chances are averaged.
fn submit(gpa: Allocator, io: std.Io, out: *std.Io.Writer, train_path: []const u8, label: []const u8, test_path: []const u8, out_path: []const u8, arch: Arch, mode: Mode, n_starts: usize, pool: *zn.cpu.Pool) !void {
    var ftr = try tb.readFile(gpa, io, train_path, null);
    defer ftr.deinit();
    var fte = try tb.readFile(gpa, io, test_path, null);
    defer fte.deinit();
    const ntr = ftr.n_rows;
    const nte = fte.n_rows;
    const n = ntr + nte;
    const rows_tr = try tb.allRows(gpa, ntr);
    defer gpa.free(rows_tr);
    const rows_te = try tb.allRows(gpa, nte);
    defer gpa.free(rows_te);
    var t = try tb.Table.fit(gpa, &ftr, rows_tr, .{ .label = label, .max_levels = 255 });
    defer t.deinit(gpa);
    if (t.outputs() != 2) return error.TwoClassesOnly;
    const w = t.width();
    const c = w + 3;
    const per = max_cells * c;
    const x = try gpa.alloc(f32, n * w);
    defer gpa.free(x);
    try t.apply(gpa, &ftr, rows_tr, x[0 .. ntr * w]);
    try t.apply(gpa, &fte, rows_te, x[ntr * w ..]);
    const y = try gpa.alloc(f32, ntr * 2);
    defer gpa.free(y);
    try t.targets(gpa, &ftr, rows_tr, y);
    const hi: usize = if (std.mem.lessThan(u8, t.classes[0], t.classes[1])) 1 else 0;
    const survived = try gpa.alloc(bool, n);
    defer gpa.free(survived);
    const known = try gpa.alloc(bool, n);
    defer gpa.free(known);
    for (survived, known, 0..) |*s, *kn, r| {
        kn.* = r < ntr;
        s.* = r < ntr and y[r * 2 + hi] > 0.5;
    }
    // Ticket groups over both files.
    const g = try gpa.alloc(i32, n);
    defer gpa.free(g);
    @memset(g, -1);
    var ids: TextIds = .{};
    defer ids.deinit(gpa);
    try ids.assign(gpa, &ftr, ftr.columnIndex("Ticket") orelse return error.NoGroupColumn, g[0..ntr], null);
    try ids.assign(gpa, &fte, fte.columnIndex("Ticket") orelse return error.NoGroupColumn, g[ntr..], null);
    const members = try membersOf(gpa, g);
    defer freeMembers(gpa, members);
    var linked: usize = 0;
    for (members[ntr..]) |m| {
        for (m) |o| if (o < ntr) {
            linked += 1;
            break;
        };
    }

    const xt = try gpa.alloc(f32, ntr * per);
    defer gpa.free(xt);
    boards(x, w, members, survived, known, mode, rows_tr, xt);
    const yt = try gpa.alloc(f32, ntr * 2 * max_cells);
    defer gpa.free(yt);
    @memset(yt, 0);
    for (0..ntr) |i| @memcpy(yt[i * 2 * max_cells ..][0..2], y[i * 2 ..][0..2]);
    const test_rows = try gpa.alloc(u32, nte);
    defer gpa.free(test_rows);
    for (test_rows, 0..) |*r, i| r.* = @intCast(ntr + i);
    const xs = try gpa.alloc(f32, nte * per);
    defer gpa.free(xs);
    boards(x, w, members, survived, known, mode, test_rows, xs);

    var groups: [max_cells]zn.spec.Group = undefined;
    for (&groups, 0..) |*gr, i| gr.* = .{ .start = @intCast(2 * i), .len = 2 };
    const chance = try gpa.alloc(f64, nte);
    defer gpa.free(chance);
    @memset(chance, 0);
    const outp = try gpa.alloc(f32, nte * 2 * max_cells);
    defer gpa.free(outp);
    for (0..n_starts) |start| {
        var r = arch.recipe(start + 1);
        r.grid = .{ .h = 1, .w = max_cells, .c = @intCast(c) };
        var tr = try zn.recipe.train(gpa, io, r, .{ .softmax_groups = &groups }, xt, yt, @intCast(per), 2 * max_cells, ntr, .{ .pool = pool });
        defer tr.deinit(gpa);
        try tr.predict(gpa, xs, nte, outp);
        for (chance, 0..) |*ch, i| ch.* += outp[i * 2 * max_cells + hi] / @as(f64, @floatFromInt(n_starts));
    }

    const id_col = fte.columnIndex("PassengerId") orelse return error.NoIdColumn;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, "PassengerId,Survived\n");
    var lives: usize = 0;
    for (chance, 0..) |ch, i| {
        const s = ch >= 0.5;
        lives += @intFromBool(s);
        const line = try gpa.print("{d},{d}\n", .{ fte.values[id_col][i], @intFromBool(s) });
        defer gpa.free(line);
        try buf.appendSlice(gpa, line);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = buf.items });
    try out.print("trained on {d} rows ({d} inputs per passenger, boards of {d}), {t}, {t}, {d} start{s} averaged\n{d} test passengers, {d} share a ticket with a training passenger; {d} predicted to survive\nwrote {s}\n", .{
        ntr, w, max_cells, arch, mode, n_starts, if (n_starts == 1) "" else "s", nte, linked, lives, out_path,
    });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.smp_allocator;
    const arena = init.arena.allocator();
    const io = init.io;
    var out_buf: [16384]u8 = undefined;
    var wr = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &wr.interface;
    const args = try init.minimal.args.toSlice(arena);
    var dry = false;
    var runs: ?[]const u8 = null;
    var arch: Arch = .one;
    var test_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var fold_seed: u64 = 1;
    var drop: std.ArrayList([]const u8) = .empty;
    var key_specs: std.ArrayList([]const u8) = .empty;
    var only: ?Mode = null;
    // After each record: where it is wrong (src/errors_records.zig), printed after the table.
    var errors_on = true;
    var wrong_lines: std.Io.Writer.Allocating = .init(arena);
    var bad = args.len < 4;
    if (!bad) for (args[3..]) |a| {
        if (std.mem.eql(u8, a, "dry")) {
            dry = true;
        } else if (std.mem.startsWith(u8, a, "fold_seed=")) {
            fold_seed = std.fmt.parseInt(u64, a["fold_seed=".len..], 10) catch {
                bad = true;
                continue;
            };
        } else if (std.mem.startsWith(u8, a, "drop=")) {
            try drop.append(arena, a["drop=".len..]);
        } else if (std.mem.startsWith(u8, a, "key=")) {
            _ = Column.parse(a["key=".len..]) catch {
                bad = true;
                continue;
            };
            try key_specs.append(arena, a["key=".len..]);
        } else if (std.mem.startsWith(u8, a, "only=")) {
            only = std.meta.stringToEnum(Mode, a["only=".len..]) orelse {
                bad = true;
                continue;
            };
        } else if (std.mem.startsWith(u8, a, "arch=")) {
            arch = std.meta.stringToEnum(Arch, a["arch=".len..]) orelse {
                bad = true;
                continue;
            };
        } else if (std.mem.startsWith(u8, a, "runs=")) {
            runs = a["runs=".len..];
        } else if (std.mem.startsWith(u8, a, "submit=")) {
            test_path = a["submit=".len..];
        } else if (std.mem.startsWith(u8, a, "out=")) {
            out_path = a["out=".len..];
        } else if (std.mem.eql(u8, a, "errors=off")) {
            errors_on = false;
        } else bad = true;
    };
    if (bad or (runs == null and test_path == null) or (test_path != null and out_path == null)) {
        try out.print(
            \\usage: hubgroups TABLE.csv LABEL runs=DIR [arch=one|deep_first|deep_all] [dry]
            \\         [key=COLUMN[/STOP]]... [only=features|fates] [fold_seed=N] [drop=COLUMN]...
            \\         [errors=off]   (after each record: where it is wrong, one line + errors.csv)
            \\         (keys: rows with the same COLUMN text, cut at STOP, form a group; none named:
            \\          Titanic's Ticket, Name/, and Cabin. Always also no group, and random groups
            \\          with the first key's sizes)
            \\       hubgroups TRAIN.csv LABEL submit=TEST.csv out=SUBMISSION.csv [arch=...]
            \\         (ticket groups, members' features and fates, three starts averaged)
            \\
        , .{});
        try out.flush();
        std.process.exit(2);
    }
    if (test_path) |tp| {
        const cores = try std.Thread.getCpuCount();
        const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
        defer pool.deinit();
        return submit(gpa, io, out, args[1], args[2], tp, out_path.?, arch, .fates, if (dry) 1 else starts, pool);
    }
    var frame = try tb.readFile(gpa, io, args[1], null);
    defer frame.deinit();
    const class = try tablecv.classNumbers(arena, &frame, args[2]);
    const fold = try tb.folds(arena, class, tablecv.n_folds, fold_seed);
    const cores = try std.Thread.getCpuCount();
    const pool = try zn.cpu.Pool.init(gpa, @intCast(@max(1, cores - 1)));
    defer pool.deinit();
    const stamp = try history.stampNow(arena, io);
    const name = std.Io.Dir.path.basename(std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(args[1]) orelse "") orelse "");
    const n_starts: usize = if (dry) 1 else starts;
    // The same columns as tablecv's "without text columns over 255 values"; a key column with
    // more values is left out as an input (Titanic: Name, Ticket; Cabin stays).
    const opt: tb.Options = .{ .label = args[2], .drop = drop.items, .max_levels = 255 };

    // No group, each named key, then random groups with the first key's sizes.
    if (key_specs.items.len == 0) try key_specs.appendSlice(arena, &titanic_keys);
    var keys: std.ArrayList(Key) = .empty;
    try keys.append(arena, .none);
    for (key_specs.items) |s| try keys.append(arena, .{ .column = try Column.parse(s) });
    try keys.append(arena, .{ .random = try Column.parse(key_specs.items[0]) });

    try out.print("# Group hubs on {s}, answer {s}\n\n{d} rows; five parts as zarbor's cv (fold seed {d}); {d} start{s}; boards of {d} cells; {t}; {s}, {s}{s}. Records: {s}\n\n| group | members show | in a group | right | right, in a group | right, alone | s per start |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n", .{
        args[1], args[2], frame.n_rows, fold_seed, n_starts, if (n_starts == 1) "" else "s", max_cells, arch, stamp.date, stamp.commit, stamp.note(), runs.?,
    });
    try out.flush();
    var lines: std.Io.Writer.Allocating = .init(arena);
    for (keys.items) |key| {
        const key_label = try key.label(arena);
        const g = try groupsOf(gpa, &frame, key, 7);
        defer gpa.free(g);
        const members = try membersOf(gpa, g);
        defer freeMembers(gpa, members);
        var in_group: usize = 0;
        for (members) |m| in_group += @intFromBool(m.len > 0);
        for (std.enums.values(Mode)) |mode| {
            if (key == .none and mode == .fates) continue; // no members: nothing to show
            if (key != .none) if (only) |o| if (o != mode) continue;
            var mean: f64 = 0;
            var mg: f64 = 0;
            var ma: f64 = 0;
            var secs: f64 = 0;
            for (0..n_starts) |start| {
                var recipe = arch.recipe(start + 1);
                if (dry) recipe.steps = 300;
                const flags: zn.runrec.Flags = .{ .runs = runs };
                var rec_args: std.ArrayList([]const u8) = .empty;
                try rec_args.appendSlice(arena, &.{
                    args[1],   "--label", args[2],                        "--group", key_label, "--members-show", @tagName(mode), "--arch", @tagName(arch),
                    "--seed",  try arena.print("{d}", .{start + 1}), "--steps", try arena.print("{d}", .{recipe.steps}), "--fold-seed", try arena.print("{d}", .{fold_seed}),
                });
                for (drop.items) |d| try rec_args.appendSlice(arena, &.{ "--drop", d });
                var rec = (try zn.runrec.begin(gpa, io, arena, flags, "zneuro-hubgroups", rec_args.items, args[1], null, build_options.version, build_options.commit)).?;
                defer rec.deinit();
                var preds = try rec.table("predictions.csv", record.headers.predictions);
                var found: Found = .{};
                defer found.deinit(gpa);
                const t0 = std.Io.Clock.awake.now(io);
                const s = crossValidate(gpa, io, &frame, fold, opt, members, mode, recipe, .{ .pool = pool }, &preds, &found) catch |e| {
                    preds.abandon();
                    return e;
                };
                const took = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
                try preds.close();
                var ft = try rec.table("features.csv", record.headers.features);
                for (found.names, 0..) |nm, i| {
                    var per: [tablecv.n_folds]f64 = undefined;
                    for (&per, found.own) |*p, o| p.* = o[i];
                    try featureRow(&ft, nm, "perm_drop", meanSd(&per));
                    if (key != .none) {
                        for (&per, found.members) |*p, o| p.* = o[i];
                        const label = try arena.print("(members) {s}", .{nm});
                        try featureRow(&ft, label, "knockout_drop", meanSd(&per));
                    }
                }
                try featureRow(&ft, "(group members)", "knockout_drop", meanSd(&found.group));
                try featureRow(&ft, "(members' fates)", "knockout_drop", meanSd(&found.fates));
                try ft.close();
                const share = Score.share(s.right, s.rows);
                const sg = Score.share(s.right_grouped, s.grouped);
                const sa = Score.share(s.right - s.right_grouped, s.rows - s.grouped);
                try rec.put("group", key_label);
                try rec.putf("fold_seed", "{d}", .{fold_seed});
                try rec.put("arch", @tagName(arch));
                try rec.put("members_show", @tagName(mode));
                try rec.putf("rows.in_group", "{d}", .{in_group});
                try rec.putf("cells", "{d}", .{max_cells});
                try rec.putStruct("recipe", recipe);
                try rec.putf("folds", "{d}", .{tablecv.n_folds});
                for (s.fold, 0..) |v, k| try rec.putf(try arena.print("score.fold.{d}", .{k}), "{d}", .{v});
                try rec.putf("score.oof", "{d}", .{share});
                try rec.putf("score.in_group", "{d}", .{sg});
                try rec.putf("score.alone", "{d}", .{sa});
                try rec.finish(.{ .label = args[2], .model = try arena.print("group hub: {s}, {t}", .{ key_label, mode }), .metric = "accuracy", .score = share, .sample = "out", .rows = frame.n_rows });
                if (errors_on) {
                    try wrong_lines.writer.print("- {s}, {t}, start {d}: ", .{ key_label, mode, start + 1 });
                    try zn.errors_records.afterRecord(gpa, io, &wrong_lines.writer, rec.path);
                }
                const fsd = meanSd(&s.fold)[1];
                mean += share / @as(f64, @floatFromInt(n_starts));
                mg += sg / @as(f64, @floatFromInt(n_starts));
                ma += sa / @as(f64, @floatFromInt(n_starts));
                secs += took / @as(f64, @floatFromInt(n_starts));
                try lines.writer.print("{s}\t{s}\t{s}\t{s}\t{s}\t{t}\t{d}\t{d:.5}\t{d:.5}\t{d:.5}\t{d:.5}\t{d:.2}\n", .{ stamp.date, stamp.commit, stamp.yesNo(), name, if (fold_seed == 1) key_label else try arena.print("{s} (fold seed {d})", .{ key_label, fold_seed }), mode, start + 1, share, sg, sa, fsd, took });
            }
            try out.print("| {s} | {s} | {d} | {d:.2}% | {d:.2}% | {d:.2}% | {d:.1} |\n", .{ key_label, if (mode == .fates) "features and fates" else "features", in_group, 100 * mean, 100 * mg, 100 * ma, secs });
            try out.flush();
        }
    }
    if (wrong_lines.written().len > 0) {
        try out.print("\n## Where it is wrong, per record (src/errors_records.zig; errors.csv in each)\n\n{s}", .{wrong_lines.written()});
        try out.flush();
    }
    if (dry) return;
    // One history per network: `one` keeps the first file's name.
    const path = if (arch == .one) history_path else try arena.print("docs/history/hubgroups-{t}.tsv", .{arch});
    const old = try history.read(arena, io, path);
    try history.write(io, path, header, old, lines.written());
    try out.print("\nHistory: {s}\n", .{path});
    try out.flush();
}

// ---- tests -----------------------------------------------------------------

test "boards: own answer never shown, held-out answers never shown, padding zero" {
    const a = std.testing.allocator;
    // Five rows, w = 2; groups {0, 1, 2}, {3}, {4}; rows 2 and 4 held out.
    const g = [_]i32{ 0, 0, 0, -1, 1 };
    const members = try membersOf(a, &g);
    defer freeMembers(a, members);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, members[0]);
    try std.testing.expectEqual(@as(usize, 0), members[3].len);
    const x = [_]f32{ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5 };
    const survived = [_]bool{ true, false, true, false, true };
    const known = [_]bool{ true, true, false, true, false };
    const c = 2 + 3;
    var b: [5 * max_cells * c]f32 = undefined;
    boards(&x, 2, members, &survived, &known, .fates, &.{ 0, 1, 2, 3, 4 }, &b);
    for (0..5) |r| {
        const board = b[r * max_cells * c ..][0 .. max_cells * c];
        // Cell 0: the row itself, present, no answer.
        try std.testing.expectEqualSlices(f32, &.{ x[2 * r], x[2 * r + 1], 1, 0, 0 }, board[0..c]);
        for (1..max_cells) |cell| {
            const cl = board[cell * c ..][0..c];
            if (cell - 1 < members[r].len) {
                const m = members[r][cell - 1];
                try std.testing.expectEqual(@as(f32, 1), cl[2]);
                // A held-out member's answer is never shown.
                if (!known[m]) try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, cl[3..5]);
                if (known[m]) try std.testing.expectEqual(@as(f32, 1), cl[if (survived[m]) 3 else 4]);
            } else for (cl) |v| try std.testing.expectEqual(@as(f32, 0), v);
        }
    }
    // Row 0's board shows row 1 died, and row 2 (held out) without an answer.
    try std.testing.expectEqualSlices(f32, &.{ 2, 2, 1, 0, 1 }, b[1 * c ..][0..c]);
    try std.testing.expectEqualSlices(f32, &.{ 3, 3, 1, 0, 0 }, b[2 * c ..][0..c]);
    // Mode `features`: no answers anywhere.
    boards(&x, 2, members, &survived, &known, .features, &.{ 0, 1, 2, 3, 4 }, &b);
    for (0..5 * max_cells) |cell| try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, b[cell * c + 3 ..][0..2]);
}

test "membersOf: groups capped at max_cells - 1 others" {
    const a = std.testing.allocator;
    var g: [12]i32 = @splat(3);
    const m = try membersOf(a, &g);
    defer freeMembers(a, m);
    for (m) |x| try std.testing.expectEqual(@as(usize, max_cells - 1), x.len);
    for (m, 0..) |x, r| for (x) |o| try std.testing.expect(o != r);
}

test "keys named on the command line: a column's text, cut at a stop, random with its sizes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.BadKey, Column.parse(""));
    try std.testing.expectError(error.BadKey, Column.parse("/,"));
    try std.testing.expectError(error.BadKey, Column.parse("Name/,,"));
    const cut = try Column.parse("Name/,");
    try std.testing.expectEqualStrings("Name", cut.name);
    try std.testing.expectEqual(@as(?u8, ','), cut.stop);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "k.csv", .data = 
        \\Id,Group,Name,n
        \\1,g1,"Ash, A",1
        \\2,g1,"Ash, B",2
        \\3,g2,"Birch, C",3
        \\4,,"Cole, D",4
        \\5,g2,"Ash, E",5
        \\
    });
    const path = try std.Io.Dir.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "k.csv" });
    defer a.free(path);
    var frame = try tb.readFile(a, io, path, null);
    defer frame.deinit();

    const g = try groupsOf(a, &frame, .{ .column = try Column.parse("Group") }, 1);
    defer a.free(g);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 1, -1, 1 }, g);
    const s = try groupsOf(a, &frame, .{ .column = cut }, 1);
    defer a.free(s);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 1, 2, 0 }, s);
    // Random groups keep the key's sizes: two groups of two, one row alone.
    const r = try groupsOf(a, &frame, .{ .random = try Column.parse("Group") }, 3);
    defer a.free(r);
    var sizes: [2]usize = @splat(0);
    var alone: usize = 0;
    for (r) |id| if (id < 0) {
        alone += 1;
    } else {
        sizes[@intCast(id)] += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), alone);
    try std.testing.expectEqualSlices(usize, &.{ 2, 2 }, &sizes);
    // Cutting a number column is refused, not silently a group of one per row.
    try std.testing.expectError(error.KeyCutOnNumberColumn, groupsOf(a, &frame, .{ .column = try Column.parse("n/_") }, 1));
    try std.testing.expectError(error.NoGroupColumn, groupsOf(a, &frame, .{ .column = try Column.parse("Ticket") }, 1));
}
