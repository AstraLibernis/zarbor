// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of the base module `args` (src/base/args.zig), reached by name (W3).

const std = @import("std");
const args = @import("args");
const Arg = args.Arg;
const parse = args.parse;
const option = args.option;
const SliceIterator = args.SliceIterator;
const missingValue = args.missingValue;

test "the syntax" {
    const e = std.testing.expectEqualDeep;
    try e(Arg{ .positional = "train.csv" }, parse("train.csv"));
    try e(Arg{ .flag = .{ .key = "label", .val = "y" } }, parse("--label=y"));
    try e(Arg{ .flag = .{ .key = "key", .val = "Name/," } }, parse("--key=Name/,"));
    try e(Arg{ .flag = .{ .key = "where", .val = "a=b" } }, parse("--where=a=b"));
    try e(Arg{ .flag = .{ .key = "out", .val = "" } }, parse("--out="));
    try e(Arg{ .bare = "dry" }, parse("--dry"));
    try e(Arg{ .positional = "-" }, parse("-"));
    try e(Arg{ .positional = "x=1" }, parse("x=1"));
}

test "an option without its dashes" {
    try std.testing.expectEqualStrings("runs=DIR", option("--runs=DIR").?);
    try std.testing.expectEqualStrings("dry", option("--dry").?);
    try std.testing.expect(option("runs=DIR") == null);
    try std.testing.expect(option("dry") == null);
}

test "a slice of arguments" {
    const argv = [_][:0]const u8{ "a.csv", "--steps=200", "--dry" };
    var it: SliceIterator = .init(&argv);
    try std.testing.expectEqualStrings("a.csv", it.next().?.positional);
    try std.testing.expectEqualStrings("200", it.next().?.flag.val);
    try std.testing.expectEqualStrings("dry", it.next().?.bare);
    try std.testing.expect(it.next() == null);
}

test "a bare key that takes a value names the spelling" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectEqual(error.MissingValue, missingValue(&w, "steps"));
    try std.testing.expectEqualStrings("--steps takes a value: write --steps=VALUE\n", w.buffered());
}
