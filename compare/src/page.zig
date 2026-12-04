// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The page: one self-contained HTML file with the scores, the agreement and what each model
//! relied on (`compare_page.html` beside this file, the data embedded as JSON; the error map's
//! way). The page computes nothing the text report does not print: every number in it comes
//! from the same `Scores`, `Agreement` and `Relied`.
//!
//! Models are in the scores table's order (best mean first) everywhere in the data.

const std = @import("std");
const load = @import("load.zig");
const scores = @import("scores.zig");
const agree = @import("agree.zig");
const relied = @import("relied.zig");
const Allocator = std.mem.Allocator;

const page_template = @embedFile("compare_page.html");

fn jsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '<' => try w.writeAll("\\u003c"),
        0...0x1f => try w.print("\\u{x:0>4}", .{ch}),
        else => try w.writeByte(ch),
    };
    try w.writeByte('"');
}

/// A number, or `null` for one that is not finite (a missing fold seed or column).
fn jsonNumber(w: *std.Io.Writer, v: f64) !void {
    if (std.math.isFinite(v)) try w.print("{d}", .{v}) else try w.writeAll("null");
}

fn jsonNumbers(w: *std.Io.Writer, vs: []const f64) !void {
    try w.writeByte('[');
    for (vs, 0..) |v, i| {
        if (i != 0) try w.writeByte(',');
        try jsonNumber(w, v);
    }
    try w.writeByte(']');
}

/// The place of `Loaded.models[i]` in the scores table.
fn placeOf(l: *const load.Loaded, s: *const scores.Scores, i: usize) usize {
    for (s.rows, 0..) |row, place| if (row.model == &l.models[i]) return place;
    unreachable; // every model has a row
}

/// The page's data as JSON.
pub fn writeData(w: *std.Io.Writer, arena: Allocator, l: *const load.Loaded, s: *const scores.Scores, a: *const agree.Agreement, r: *const relied.Relied) !void {
    var n_records: usize = 0;
    for (l.models) |m| n_records += m.records.items.len;
    try w.writeAll("{\"data\":");
    try jsonString(w, l.data);
    try w.writeAll(",\"label\":");
    try jsonString(w, l.label);
    try w.writeAll(",\"sha\":");
    try jsonString(w, l.sha256);
    try w.print(",\"rows\":{d},\"records\":{d},\"never\":{d},\"always\":{d},\"noise\":", .{ l.n_rows, n_records, a.never_right, a.always_right });
    if (s.noise) |noise| try jsonNumber(w, noise) else try w.writeAll("null");
    try w.writeAll(",\"seeds\":[");
    for (s.seeds, 0..) |seed, i| try w.print("{s}{d}", .{ if (i == 0) "" else ",", seed });

    try w.writeAll("],\"models\":[");
    for (s.rows, 0..) |row, i| {
        if (i != 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try jsonString(w, row.model.name);
        try w.writeAll(",\"per_seed\":");
        try jsonNumbers(w, row.per_seed);
        try w.print(",\"mean\":{d},\"range\":{d},\"starts\":[{d},{d}],\"auc\":{d},\"logloss\":{d},\"seconds\":{d},\"same_as\":", .{ row.mean, row.range, row.starts_least, row.starts_most, row.auc, row.logloss, row.model.seconds });
        if (row.same_as) |j| try w.print("{d}", .{j}) else try w.writeAll("null");
        try w.writeByte('}');
    }

    try w.writeAll("],\"pairs\":[");
    for (a.pairs, 0..) |p, i| {
        if (i != 0) try w.writeByte(',');
        // "ra": only a right, "rb": only b right, "ww": both wrong, "ind": that, if independent.
        try w.print("{{\"a\":{d},\"b\":{d},\"rr\":{d},\"ra\":{d},\"rb\":{d},\"ww\":{d},\"ind\":{d}}}", .{ placeOf(l, s, p.a), placeOf(l, s, p.b), p.both_right, p.only_a, p.only_b, p.both_wrong, p.both_wrong_independent });
    }

    try w.writeAll("],\"columns\":[");
    for (r.columns, 0..) |c, i| {
        if (i != 0) try w.writeByte(',');
        try jsonString(w, c);
    }
    // Reliance per model in the scores table's order.
    const from = try arena.alloc(usize, l.models.len);
    for (0..l.models.len) |i| from[placeOf(l, s, i)] = i;
    inline for (.{ "perm", "shap" }, .{ r.perm_drop, r.shap_share }) |key, values| {
        try w.writeAll("],\"" ++ key ++ "\":[");
        for (from, 0..) |mi, i| {
            if (i != 0) try w.writeByte(',');
            try jsonNumbers(w, values[mi]);
        }
    }
    try w.writeAll("],\"metric\":[");
    for (from, 0..) |mi, i| {
        if (i != 0) try w.writeByte(',');
        try jsonString(w, r.metric[mi]);
    }
    try w.print("],\"one_metric\":{}}}", .{r.one_metric});
}

/// The whole page: the template with its title and data filled in.
pub fn render(arena: Allocator, l: *const load.Loaded, s: *const scores.Scores, a: *const agree.Agreement, r: *const relied.Relied) ![]const u8 {
    var data: std.Io.Writer.Allocating = .init(arena);
    try writeData(&data.writer, arena, l, s, a, r);
    var title: std.Io.Writer.Allocating = .init(arena);
    for (std.Io.Dir.path.basename(l.data)) |ch| switch (ch) {
        '<' => try title.writer.writeAll("&lt;"),
        '&' => try title.writer.writeAll("&amp;"),
        else => try title.writer.writeByte(ch),
    };
    var page: []const u8 = page_template;
    for ([_][]const u8{ "__TITLE__", "__DATA__" }, [_][]const u8{ title.written(), data.written() }) |marker, value| {
        const at = std.mem.find(u8, page, marker) orelse return error.PageTemplateLacksMarker;
        page = try std.mem.concat(arena, u8, &.{ page[0..at], value, page[at + marker.len ..] });
    }
    return page;
}

pub fn writeFile(arena: Allocator, io: std.Io, path: []const u8, l: *const load.Loaded, s: *const scores.Scores, a: *const agree.Agreement, r: *const relied.Relied) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = try render(arena, l, s, a, r) });
}

const testing = std.testing;

test "the page's data is the report's numbers, models in the scores table's order" {
    var f = try load.Fixture.init();
    defer f.deinit();
    const arena = f.arena_state.allocator();
    // "weak" is read first but scores lower (rows 0 and 2 wrong), so it is model 1 in the data.
    var weak_rows = load.Fixture.four_rows;
    weak_rows[0].pred = 0.3;
    _ = try f.record_("a-weak", "weak <b>", "aa", 1, &.{}, &weak_rows);
    _ = try f.record_("b-good", "good", "aa", 1, &.{}, &load.Fixture.four_rows);
    try f.file("a-weak", "features.csv", "run_id,column,input,measure,value,sd,sample\na-weak,Age,Age,perm_drop,0.25,,out\n");
    var problem: load.Problem = .{};
    const l = try load.load(testing.allocator, arena, testing.io, &.{try std.Io.Dir.path.join(arena, &.{ f.base, "runs" })}, &problem);
    const s = try scores.measure(testing.allocator, arena, &l);
    const a = try agree.measure(arena, &l);
    const r = try relied.measure(testing.allocator, arena, testing.io, &l);

    var data: std.Io.Writer.Allocating = .init(arena);
    try writeData(&data.writer, arena, &l, &s, &a, &r);
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena, data.written(), .{});
    const root = parsed.object;
    try testing.expectEqual(4, root.get("rows").?.integer);
    try testing.expectEqual(2, root.get("records").?.integer);
    try testing.expect(root.get("noise").? == .null); // one fold seed
    const models = root.get("models").?.array.items;
    try testing.expectEqualStrings("good", models[0].object.get("name").?.string);
    try testing.expectEqualStrings("weak <b>", models[1].object.get("name").?.string);
    try testing.expectEqual(0.75, models[0].object.get("mean").?.float);
    try testing.expectEqual(0.5, models[1].object.get("mean").?.float);
    // The pair, renumbered: a = weak (place 1), b = good (place 0); only good is right on row 0.
    const pair = root.get("pairs").?.array.items[0].object;
    try testing.expectEqual(1, pair.get("a").?.integer);
    try testing.expectEqual(0, pair.get("b").?.integer);
    try testing.expectEqual(1, pair.get("rb").?.integer);
    try testing.expectEqual(1, pair.get("ww").?.integer);
    // Reliance follows the same order: good has no features.csv (null), weak has Age.
    const perm = root.get("perm").?.array.items;
    try testing.expect(perm[0].array.items[0] == .null);
    try testing.expectEqual(0.25, perm[1].array.items[0].float);

    // The page: both markers filled, and a "<" in a name cannot end the data script.
    const html = try render(arena, &l, &s, &a, &r);
    try testing.expect(std.mem.find(u8, html, "__DATA__") == null and std.mem.find(u8, html, "__TITLE__") == null);
    try testing.expect(std.mem.find(u8, html, "weak \\u003cb>") != null);
    try testing.expect(std.mem.find(u8, html, "<title>table.csv compared</title>") != null);
}
