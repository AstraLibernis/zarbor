// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/table/table_cv.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const tb = @import("zneuro").table;
const n_folds = @import("zneuro").table_cv.n_folds;
const classNumbers = @import("zneuro").table_cv.classNumbers;
const crossValidate = @import("zneuro").table_cv.crossValidate;

test "cross-validation on a small table: a rule in a text column is found, parts are scored apart" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The answer is yes exactly for colour red; `noise` says nothing; some sizes are empty.
    var text: std.Io.Writer.Allocating = .init(a);
    defer text.deinit();
    try text.writer.writeAll("id,colour,size,noise,answer\n");
    var prng: std.Random.DefaultPrng = .init(5);
    const r = prng.random();
    var first_red = false;
    for (0..200) |i| {
        const red = r.boolean();
        if (i == 0) first_red = red;
        try text.writer.print("{d},{s},", .{ i, if (red) "red" else if (r.boolean()) "blue" else "green" });
        if (r.uintLessThan(u8, 5) != 0) try text.writer.print("{d}", .{r.uintLessThan(u8, 50)});
        try text.writer.print(",{c},{s}\n", .{ @as(u8, 'a') + r.uintLessThan(u8, 6), if (red) "yes" else "no" });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "t.csv", .data = text.written() });
    const path = try std.Io.Dir.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "t.csv" });
    defer a.free(path);

    var frame = try tb.readFile(a, io, path, null);
    defer frame.deinit();
    try std.testing.expectEqual(200, frame.n_rows);
    const class = try classNumbers(a, &frame, "answer");
    defer a.free(class);
    // "no" sorts before "yes".
    try std.testing.expectEqual(@as(f32, if (first_red) 1 else 0), class[0]);
    const fold = try tb.folds(a, class, n_folds, 1);
    defer a.free(fold);
    var sizes: [n_folds]usize = @splat(0);
    for (fold) |k| sizes[k] += 1;
    for (sizes) |n| try std.testing.expectEqual(40, n);

    const s = try crossValidate(a, io, &frame, fold, .{ .label = "answer" }, .{ .steps = 400, .layers = &.{8} }, .{}, null, 0);
    try std.testing.expectEqual(200, s.rows);
    try std.testing.expect(s.share() > 0.95);
    // id, colour (3 values + other), size (value, empty flag), noise (6 + other).
    try std.testing.expectEqual(1 + 4 + 2 + 7, s.inputs);
}
