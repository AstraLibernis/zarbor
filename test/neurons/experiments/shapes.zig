// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/experiments/shapes.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const shapes = @import("experiments").shapes.shapes;
const zn = @import("zneuro");

test "every shape builds a network on a small table" {
    const a = std.testing.allocator;
    for (shapes) |shape| {
        var r = shape.r;
        if (r.blocks.len > 0) r.grid = .{ .h = 1, .w = 7, .c = 1 };
        const groups = [_]zn.spec.Group{.{ .start = 0, .len = 2 }};
        const s = try zn.recipe.specFor(a, r, .{ .softmax_groups = &groups }, 7, 2);
        a.free(s.layers);
    }
}
