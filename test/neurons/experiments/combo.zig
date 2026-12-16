// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/experiments/combo.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const Row = @import("experiments").combo.Row;
const markFronts = @import("experiments").combo.markFronts;

test "the front keeps only settings nothing beats on both score and time" {
    var rows = [_]Row{
        .{ .problem = "a", .setting = "slow best", .seeds = 3, .score = 0.99, .sd = 0, .worst = 0.99, .secs = 10, .card = 0 },
        .{ .problem = "a", .setting = "fast ok", .seeds = 3, .score = 0.90, .sd = 0, .worst = 0.9, .secs = 1, .card = 0 },
        .{ .problem = "a", .setting = "beaten", .seeds = 3, .score = 0.89, .sd = 0, .worst = 0.89, .secs = 2, .card = 0 },
        .{ .problem = "a", .setting = "tie on score, slower", .seeds = 3, .score = 0.90, .sd = 0, .worst = 0.9, .secs = 3, .card = 0 },
        .{ .problem = "b", .setting = "alone", .seeds = 3, .score = 0.1, .sd = 0, .worst = 0.1, .secs = 50, .card = 0 },
    };
    markFronts(&rows);
    try std.testing.expect(rows[0].front and rows[1].front and rows[4].front);
    try std.testing.expect(!rows[2].front and !rows[3].front);
}
