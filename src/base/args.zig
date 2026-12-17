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

/// The arguments of the process. Read as a slice on the process arena: the no-allocation
/// `std.process.Args.Iterator.init` is a compile error on Windows (it needs `initAllocator`).
pub const Iterator = struct {
    rest: SliceIterator,

    /// Skips argv[0], then `skip` more (a subcommand name).
    pub fn init(process: std.process.Init, skip: usize) error{ OutOfMemory, Unexpected }!Iterator {
        const all = try process.minimal.args.toSlice(process.arena.allocator());
        return .{ .rest = .init(all[@min(all.len, skip + 1)..]) };
    }

    pub fn next(it: *Iterator) ?Arg {
        return it.rest.next();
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
