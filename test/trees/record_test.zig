// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Run records (src/base/record.zig): the fingerprint, the folder per run, the index, CSV
//! quoting, and reading a record back.

const std = @import("std");
const Io = std.Io;
const record = @import("record");
const csv = @import("csv");
const Pool = @import("zstrata").Pool;

test "fingerprint: flag order and output paths do not matter; settings and data do" {
    const sha: [64]u8 = @splat('0');
    const other: [64]u8 = @splat('1');
    const a = record.fingerprintOf("t", &.{ "d.csv", "--label=y", "--max_depth=4", "--save=a.zm" }, &sha);
    const b = record.fingerprintOf("t", &.{ "d.csv", "--max_depth=4", "--save=b.zm", "--label=y", "--n_threads=3" }, &sha);
    try std.testing.expectEqualSlices(u8, &a, &b);
    const c = record.fingerprintOf("t", &.{ "d.csv", "--label=y", "--max_depth=5" }, &sha);
    try std.testing.expect(!std.mem.eql(u8, &a, &c));
    const d = record.fingerprintOf("t", &.{ "d.csv", "--label=y", "--max_depth=4" }, &other);
    try std.testing.expect(!std.mem.eql(u8, &a, &d));
    // `--key value` reads as `--key=value`.
    const e = record.fingerprintOf("t", &.{ "d.csv", "--label", "y", "--max_depth=4" }, &sha);
    try std.testing.expectEqualSlices(u8, &a, &e);
}

test "utc: a known instant" {
    // 2026-12-01 14:03:22 UTC (`date -u -d '2026-12-01 14:03:22' +%s`)
    const t = record.utc(1796133802);
    try std.testing.expectEqual(@as(u16, 2026), t.year);
    try std.testing.expectEqual(@as(u8, 12), t.month);
    try std.testing.expectEqual(@as(u8, 1), t.day);
    try std.testing.expectEqual(@as(u8, 14), t.hour);
    try std.testing.expectEqual(@as(u8, 3), t.minute);
    try std.testing.expectEqual(@as(u8, 22), t.second);
}

test "two runs: two folders, two index lines, quoted cells" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);
    const data_path = try Io.Dir.path.join(gpa, &.{ base, "d.csv" });
    defer gpa.free(data_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "d.csv", .data = "a,y\n1,0\n2,1\n" });
    const root = try Io.Dir.path.join(gpa, &.{ base, "runs" });
    defer gpa.free(root);

    var ids: [2][]u8 = undefined;
    var made: usize = 0;
    defer for (ids[0..made]) |id| gpa.free(id);
    for (0..2) |i| {
        var r = try record.Run.begin(gpa, io, .{ .root = root, .tool = "test", .args = &.{ data_path, "--label=y" }, .data_path = data_path, .version = "0" });
        defer r.deinit();
        ids[i] = try gpa.dupe(u8, r.id);
        made += 1;
        var t = try r.table("features.csv", record.headers.features);
        try t.cell("name, with comma");
        try t.cell("");
        try t.cell("gain");
        try t.num(1.5);
        try t.num(std.math.nan(f64));
        try t.cell("in");
        try t.end();
        try t.close();
        try r.finish(.{ .label = "y", .metric = "auc", .score = 0.75, .rows = 2 });
    }
    // Two folders even within one second: the second then takes a suffix.
    try std.testing.expect(!std.mem.eql(u8, ids[0], ids[1]));
    // Same settings, same data: same fingerprint, the id's last 8 hex before any suffix.
    try std.testing.expectEqualSlices(u8, ids[0][ids[0].len - 8 ..], ids[1][0 .. ids[0].len][ids[0].len - 8 ..]);

    const index = try tmp.dir.readFileAlloc(io, "runs/index.csv", gpa, .limited(1 << 20));
    defer gpa.free(index);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, index, "\n"));
    try std.testing.expect(std.mem.startsWith(u8, index, record.index_header ++ "\n"));

    const fpath = try gpa.print("runs/{s}/features.csv", .{ids[0]});
    defer gpa.free(fpath);
    const feats = try tmp.dir.readFileAlloc(io, fpath, gpa, .limited(1 << 20));
    defer gpa.free(feats);
    const want = try gpa.print("{s}\n{s},\"name, with comma\",,gain,1.5,,in\n", .{ record.headers.features, ids[0] });
    defer gpa.free(want);
    try std.testing.expectEqualStrings(want, feats);

    const rpath = try gpa.print("runs/{s}/run.csv", .{ids[0]});
    defer gpa.free(rpath);
    const kv = try tmp.dir.readFileAlloc(io, rpath, gpa, .limited(1 << 20));
    defer gpa.free(kv);
    try std.testing.expect(std.mem.find(u8, kv, ",arg.label,y\n") != null);
    try std.testing.expect(std.mem.find(u8, kv, ",seconds,") != null);
}

test "flags: taken by key, in either style; bad values refused; root beside the model" {
    var f: record.Flags = .{};
    try std.testing.expect(try f.take("record-weights", "all"));
    try std.testing.expectEqual(record.Flags.Weights.all, f.weights);
    try std.testing.expect(try f.take("no-record", ""));
    try std.testing.expect(f.off);
    try std.testing.expect(!try f.take("label", "y"));
    try std.testing.expectError(error.BadRecordWeights, f.take("record-weights", "some"));
    try std.testing.expectError(error.BadRecordShapSamples, f.take("record-shap-samples", "0"));
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("runs", try (record.Flags{}).root(a, null));
    try std.testing.expectEqualStrings(try std.Io.Dir.path.join(a, &.{ "out", "runs" }), try (record.Flags{}).root(a, "out/m.zm"));
    try std.testing.expectEqualStrings("elsewhere", try (record.Flags{ .runs = "elsewhere" }).root(a, "out/m.zm"));
}

test "reading back: run.csv fields by key, a relative data path found beside the runs folder" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);
    // A name no working directory has, so the relative lookup below must go beside the runs.
    const name = "record_reader_test_data.csv";
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "a,y\n1,0\n2,1\n" });
    const data_path = try Io.Dir.path.join(gpa, &.{ base, name });
    defer gpa.free(data_path);
    const root = try Io.Dir.path.join(gpa, &.{ base, "runs" });
    defer gpa.free(root);

    var r = try record.Run.begin(gpa, io, .{ .root = root, .tool = "test", .args = &.{ data_path, "--label=y", "--folds=3" }, .data_path = data_path, .version = "0" });
    defer r.deinit();
    try r.finish(.{ .label = "y", .metric = "auc", .score = 0.75, .rows = 2 });

    var pool = try Pool.init(gpa, 1);
    defer pool.deinit();
    const run_csv = try Io.Dir.path.join(gpa, &.{ r.path, "run.csv" });
    defer gpa.free(run_csv);
    var f = try csv.readCsv(gpa, io, pool, run_csv, 1 << 20);
    defer f.deinit();

    try std.testing.expectEqualStrings("test", record.field(&f, "tool").?);
    try std.testing.expectEqualStrings("y", record.field(&f, "arg.label").?);
    try std.testing.expectEqualStrings(data_path, record.field(&f, "data").?);
    try std.testing.expect(record.field(&f, "no such key") == null);
    // text: a categorical cell's text; null for a number column.
    const c_key = f.columnIndex("key").?;
    try std.testing.expectEqualStrings("run_id", f.names[0]);
    try std.testing.expectEqualStrings("tool", record.text(&f, c_key, 0).?);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // Absolute: as given. Relative and not in the working directory: beside the runs folder.
    try std.testing.expectEqualStrings(data_path, try record.resolveData(a, io, r.path, data_path));
    try std.testing.expectEqualStrings(data_path, try record.resolveData(a, io, r.path, name));
    try std.testing.expectError(error.DataFileNotFound, record.resolveData(a, io, r.path, "missing_record_reader.csv"));
}
