// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of tools/rules.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const testBlockLine = @import("rules").testBlockLine;
const stampPaths = @import("rules").stampPaths;
const contains = @import("rules").contains;
const isCodeOrDocument = @import("rules").isCodeOrDocument;
const partOf = @import("rules").partOf;
const resolve = @import("rules").resolve;
const findCycles = @import("rules").findCycles;
const secrets = @import("rules").secrets;

test "partOf and resolve: a path import that leaves its part is seen" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const g = arena.allocator();
    try std.testing.expectEqualStrings("neurons", partOf("neurons/src/x.zig"));
    try std.testing.expectEqualStrings("trees", partOf("src/root.zig"));
    try std.testing.expectEqualStrings("trees", partOf("build.zig"));
    try std.testing.expectEqualStrings("src/csv.zig", try resolve(g, "neurons/src/table.zig", "../../src/csv.zig"));
    try std.testing.expectEqualStrings("neurons/src/spec.zig", try resolve(g, "neurons/src/conv.zig", "spec.zig"));
}

test "secrets: home paths, emails, key words and key-shaped strings are caught; ordinary lines pass" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "pub const x = \"/home/someone/data\";"));
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "// ask me at someone@example.com"));
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "const password = \"x\";"));
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "const k = \"ghp_abcdefghijklmnopqrstuvwxyz0123\";"));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, ".sha256 = \"db6df9666818c69a753cd85d743e01502c8518b00579b6aada0d4fc5a66ccb9d\","));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, ".{ .name = \"kaggle token\", .env = \"ZKAGGLE_TOKEN_FILE\" },"));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, "pub const data_root = \"~/workspace/zarbor-data\";"));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, "//! Never in this file: passwords, tokens, keys."));
}

test "findCycles: loops are found with their members, a graph without one passes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 0 -> 1 -> 2 -> 0, and 3 -> 1 (into the loop, not part of it); 4 imports itself.
    const looped = [_][]const usize{ &.{1}, &.{2}, &.{0}, &.{1}, &.{4} };
    const found = try findCycles(a, &looped);
    try std.testing.expectEqual(@as(usize, 2), found.len);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, found[0]);
    try std.testing.expectEqualSlices(usize, &.{4}, found[1]);
    // A diamond (two ways to one file) is no cycle.
    const diamond = [_][]const usize{ &.{ 1, 2 }, &.{3}, &.{3}, &.{} };
    try std.testing.expectEqual(@as(usize, 0), (try findCycles(a, &diamond)).len);
}

test "stampPaths: a folded copy's listed files, below the STAMP's folder" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var list: std.ArrayList([]const u8) = .empty;
    const text = "# folded copy\nversion 0.3.0\ncommit abc1234\nfile 00ff vulkan/vk.xml\nfile 11ee pool.zig\n";
    try stampPaths(arena.allocator(), &list, "src/vendor/zstrata", text);
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
    try std.testing.expectEqualStrings("src/vendor/zstrata/vulkan/vk.xml", list.items[0]);
    try std.testing.expect(!contains(list.items, "src/vendor/zstrata/extra.csv"));
}

test "isCodeOrDocument: code and documents pass, data does not" {
    try std.testing.expect(isCodeOrDocument("src/root.zig"));
    try std.testing.expect(isCodeOrDocument("neurons/shaders/nn_loss.comp"));
    try std.testing.expect(isCodeOrDocument("COPYING.LESSER"));
    try std.testing.expect(!isCodeOrDocument("test/golden/titanic3.csv"));
    try std.testing.expect(!isCodeOrDocument("neurons/docs/view/patches.json"));
    try std.testing.expect(!isCodeOrDocument("bench/arena/fig_light.png"));
}

test "testBlockLine: a named or anonymous top-level test block, not one in a string or indented" {
    try std.testing.expectEqual(@as(?usize, 3), testBlockLine("const a = 1;\n\ntest \"x\" {\n}\n"));
    try std.testing.expectEqual(@as(?usize, 1), testBlockLine("test {\n    _ = a;\n}\n"));
    try std.testing.expectEqual(@as(?usize, null), testBlockLine("const s = \"test {\";\n    test \"x\" {}\n// test \"y\"\n"));
    try std.testing.expectEqual(@as(?usize, null), testBlockLine("pub fn testing() void {}\n"));
}
