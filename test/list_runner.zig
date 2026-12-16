// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test runner for `zig build <test step> -Dtest-list`: prints one line per test block,
//! `test-name <binary-root>: <name>`, and runs nothing. Used to prove a move keeps every test
//! (the names before and after the same; plans/zarbor/PLAN.md, W3 T1).

const std = @import("std");
const builtin = @import("builtin");

pub fn main() void {
    for (builtin.test_functions) |t| std.debug.print("test-name {s}\n", .{t.name});
}
