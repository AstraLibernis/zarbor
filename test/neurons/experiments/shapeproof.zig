// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/experiments/shapeproof.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const history = @import("experiments").history;
const Mode = @import("experiments").shapeproof.Mode;
const shape_mode = @import("experiments").shapeproof.shape_mode;
const dropout_mode = @import("experiments").shapeproof.dropout_mode;
const has = @import("experiments").shapeproof.has;

test {
    _ = history;
}

test "every network a mode compares is in its list" {
    for ([_]Mode{ shape_mode, dropout_mode }) |m| {
        for (m.pairs) |p| try std.testing.expect(has(m, p[0]) and has(m, p[1]));
        try std.testing.expect(m.per_rule < m.counts.len);
        // The read-off shape is read off the 5x5.
        if (has(m, .read_off)) try std.testing.expect(has(m, .square5));
    }
}
