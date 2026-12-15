// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The family's one argument syntax (F5, owner 2026-12-15): positionals (data files and
//! command words) and `--key=value`; a flag is `--key` alone. Each program decides what an
//! unknown key or a bare flag means. `--key value` is not this syntax: a program that knows
//! `key` takes a value answers a bare `--key` with `missingValue`, which names the spelling.

const std = @import("std");

pub const Arg = union(enum) {
    positional: []const u8,
    flag: struct { key: []const u8, val: []const u8 },
    /// `--key` with no `=value`.
    bare: []const u8,
};

/// One argument, read by the syntax.
pub fn parse(arg: []const u8) Arg {
    if (!std.mem.startsWith(u8, arg, "--")) return .{ .positional = arg };
    const body = arg[2..];
    const eq = std.mem.findScalar(u8, body, '=') orelse return .{ .bare = body };
    return .{ .flag = .{ .key = body[0..eq], .val = body[eq + 1 ..] } };
}

/// An option without its dashes (`--runs=DIR` -> `runs=DIR`, `--dry` -> `dry`), for a program
/// that matches whole `key=value` words; null for a positional (which then is not an option).
pub fn option(arg: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, arg, "--")) arg[2..] else null;
}

/// The arguments of the process.
pub const Iterator = struct {
    inner: std.process.Args.Iterator,

    /// Skips argv[0], then `skip` more (a subcommand name).
    pub fn init(args: std.process.Args, skip: usize) Iterator {
        var inner = std.process.Args.Iterator.init(args);
        for (0..skip + 1) |_| _ = inner.skip();
        return .{ .inner = inner };
    }

    pub fn next(it: *Iterator) ?Arg {
        return parse(it.inner.next() orelse return null);
    }
};

/// Arguments already in a slice (a command handed the rest of argv).
pub const SliceIterator = struct {
    items: []const [:0]const u8,
    i: usize = 0,

    pub fn init(items: []const [:0]const u8) SliceIterator {
        return .{ .items = items };
    }

    pub fn next(it: *SliceIterator) ?Arg {
        if (it.i == it.items.len) return null;
        defer it.i += 1;
        return parse(it.items[it.i]);
    }
};

/// A key that takes a value came bare (`--key` or `--key VALUE`): says how to write it.
pub fn missingValue(out: *std.Io.Writer, key: []const u8) error{ MissingValue, WriteFailed } {
    out.print("--{s} takes a value: write --{s}=VALUE\n", .{ key, key }) catch |e| return e;
    return error.MissingValue;
}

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
