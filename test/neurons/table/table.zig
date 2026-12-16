// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/table/table.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zarbor = @import("zarbor");
const Frame = @import("zneuro").table.Frame;
const Table = @import("zneuro").table.Table;

const testing = std.testing;

/// A frame from literal columns (the test owns nothing: arena).
fn testFrame(a: Allocator, names: []const []const u8, kinds: []const zarbor.csv.ColumnKind, values: []const []const f32, levels: []const []const []const u8) !Frame {
    const n = try a.alloc([]u8, names.len);
    const v = try a.alloc([]f32, names.len);
    const l = try a.alloc([][]u8, names.len);
    for (names, 0..) |name, c| {
        n[c] = try a.dupe(u8, name);
        v[c] = try a.dupe(f32, values[c]);
        l[c] = try a.alloc([]u8, levels[c].len);
        for (levels[c], 0..) |s, i| l[c][i] = try a.dupe(u8, s);
    }
    return .{ .gpa = a, .n_rows = values[0].len, .names = n, .kinds = try a.dupe(zarbor.csv.ColumnKind, kinds), .values = v, .levels = l };
}

const nan = std.math.nan(f32);

test "a number becomes value, empty flag and bin; text becomes one input per value" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // age: 10, 20, empty, 30; port: S, C, S, empty; answer: no, yes, no, yes.
    const f = try testFrame(a, &.{ "age", "port", "ok" }, &.{ .numeric, .categorical, .categorical }, &.{
        &.{ 10, 20, nan, 30 }, &.{ 0, 1, 0, nan }, &.{ 0, 1, 0, 1 },
    }, &.{ &.{}, &.{ "S", "C" }, &.{ "no", "yes" } });
    var t = try Table.fit(testing.allocator, &f, &.{ 0, 1, 2, 3 }, .{ .label = "ok", .bins = 3 });
    defer t.deinit(testing.allocator);

    // age: value, empty, three bins (boundaries 20 and 30); port: S, C, other.
    try testing.expectEqual(8, t.width());
    try testing.expectEqual(2, t.outputs());
    const age = t.columns[0].what.number;
    try testing.expectApproxEqAbs(20, age.mean, 1e-6);
    try testing.expectApproxEqAbs(@sqrt(200.0 / 3.0), age.scale, 1e-5);
    try testing.expect(age.flag);
    try testing.expectEqualSlices(f32, &.{ 20, 30 }, age.edges);

    var x: [4 * 8]f32 = undefined;
    try t.apply(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &x);
    const s = age.scale;
    try testing.expectEqualSlices(f32, &.{ -10 / s, 0, 1, 0, 0, 1, 0, 0 }, x[0..8]); // 10, S
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 1, 0, 0, 1, 0 }, x[8..16]); // 20, C
    try testing.expectEqualSlices(f32, &.{ 0, 1, 0, 0, 0, 1, 0, 0 }, x[16..24]); // empty, S
    try testing.expectEqualSlices(f32, &.{ 10 / s, 0, 0, 0, 1, 0, 0, 1 }, x[24..32]); // 30, empty

    var y: [8]f32 = undefined;
    try t.targets(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &y);
    try testing.expectEqualSlices(f32, &.{ 1, 0, 0, 1, 1, 0, 0, 1 }, &y);

    const names = try t.inputNames(testing.allocator);
    defer Table.freeNames(testing.allocator, names);
    try testing.expectEqualStrings("age empty", names[1]);
    try testing.expectEqualStrings("age bin 2", names[4]);
    try testing.expectEqualStrings("port=C", names[6]);
    try testing.expectEqualStrings("port other", names[7]);
}

test "another table is read by names and values, not by position: unseen and empty land on 'other'" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const train = try testFrame(a, &.{ "ok", "port", "fare" }, &.{ .numeric, .categorical, .numeric }, &.{
        &.{ 0, 1, 1 }, &.{ 0, 1, 0 }, &.{ 1, 2, 3 },
    }, &.{ &.{}, &.{ "S", "C" }, &.{} });
    var t = try Table.fit(testing.allocator, &train, &.{ 0, 1, 2 }, .{ .label = "ok" });
    defer t.deinit(testing.allocator);
    // No empty fare in training: no flag input. Inputs: S, C, other, fare.
    try testing.expectEqual(4, t.width());

    // Columns in another order, an extra column, the values numbered differently (Q, C, S),
    // one value training never saw (Q), an empty port and an empty fare.
    const later = try testFrame(a, &.{ "fare", "extra", "port" }, &.{ .numeric, .numeric, .categorical }, &.{
        &.{ 2, nan, 3 }, &.{ 9, 9, 9 }, &.{ 0, 1, nan },
    }, &.{ &.{}, &.{}, &.{ "Q", "C", "S" } });
    var x: [12]f32 = undefined;
    try t.apply(testing.allocator, &later, &.{ 0, 1, 2 }, &x);
    const s = t.columns[1].what.number.scale;
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 0 }, x[0..4]); // Q: other; fare 2 is the mean
    try testing.expectEqualSlices(f32, &.{ 0, 1, 0, 0 }, x[4..8]); // C; empty fare: the mean
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 1 / s }, x[8..12]); // empty port: other
    try testing.expect(!t.hasAnswers(&later));

    // The same rows twice give the same inputs.
    var again: [12]f32 = undefined;
    try t.apply(testing.allocator, &later, &.{ 0, 1, 2 }, &again);
    try testing.expectEqualSlices(f32, &x, &again);

    // A missing column and a column that changed kind are refused.
    const lacking = try testFrame(a, &.{"fare"}, &.{.numeric}, &.{&.{1}}, &.{&.{}});
    try testing.expectError(error.MissingColumn, t.apply(testing.allocator, &lacking, &.{0}, x[0..4]));
    const changed = try testFrame(a, &.{ "fare", "port" }, &.{ .numeric, .numeric }, &.{ &.{1}, &.{1} }, &.{ &.{}, &.{} });
    try testing.expectError(error.ColumnKindChanged, t.apply(testing.allocator, &changed, &.{0}, x[0..4]));
}

test "fitting uses only the given rows; dropped and too-wide columns stay out" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const f = try testFrame(a, &.{ "id", "name", "port", "y" }, &.{ .numeric, .categorical, .categorical, .numeric }, &.{
        &.{ 1, 2, 3, 4 }, &.{ 0, 1, 2, 3 }, &.{ 0, 0, 1, 2 }, &.{ 0, 1, 0, 1 },
    }, &.{ &.{}, &.{ "a", "b", "c", "d" }, &.{ "S", "C", "Q" }, &.{} });
    var t = try Table.fit(testing.allocator, &f, &.{ 0, 1, 2 }, .{ .label = "y", .drop = &.{"id"}, .max_levels = 2 });
    defer t.deinit(testing.allocator);
    try testing.expectEqual(1, t.columns.len);
    try testing.expectEqualStrings("port", t.columns[0].name);
    // Q is only in row 3, which was not given.
    try testing.expectEqual(2, t.columns[0].what.text.len);
    try testing.expectEqual(1, t.left_out.len);
    try testing.expectEqualStrings("name", t.left_out[0]);
    try testing.expectEqualStrings("0", t.classes[0]);
    try testing.expectEqualStrings("1", t.classes[1]);
    try testing.expectError(error.OneClass, Table.fit(testing.allocator, &f, &.{ 0, 2 }, .{ .label = "y" }));
    try testing.expectError(error.NoLabelColumn, Table.fit(testing.allocator, &f, &.{0}, .{ .label = "z" }));
}

test "the encoding survives writing and reading; a cut-short one is refused" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const f = try testFrame(a, &.{ "age", "port", "ok" }, &.{ .numeric, .categorical, .categorical }, &.{
        &.{ 10, 20, nan, 30 }, &.{ 0, 1, 0, nan }, &.{ 0, 1, 0, 1 },
    }, &.{ &.{}, &.{ "S", "C" }, &.{ "no", "yes" } });
    var t = try Table.fit(testing.allocator, &f, &.{ 0, 1, 2, 3 }, .{ .label = "ok", .bins = 3 });
    defer t.deinit(testing.allocator);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(testing.allocator);
    try t.write(testing.allocator, &bytes);

    var at: usize = 0;
    var back = try Table.read(testing.allocator, bytes.items, &at);
    defer back.deinit(testing.allocator);
    try testing.expectEqual(bytes.items.len, at);
    var x: [32]f32 = undefined;
    var x_back: [32]f32 = undefined;
    try t.apply(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &x);
    try back.apply(testing.allocator, &f, &.{ 0, 1, 2, 3 }, &x_back);
    try testing.expectEqualSlices(f32, &x, &x_back);
    try testing.expectEqualStrings("yes", back.classes[1]);
    try testing.expect(back.label_text);

    for (0..bytes.items.len) |cut| {
        var from: usize = 0;
        try testing.expectError(error.Truncated, Table.read(testing.allocator, bytes.items[0..cut], &from));
    }
}
