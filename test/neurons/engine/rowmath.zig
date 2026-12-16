// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of neurons/src/engine/rowmath.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const spec_mod = @import("zneuro").spec;
const Spec = @import("zneuro").spec.Spec;
const Ops = @import("zneuro").rowmath.Ops;

test "dot and axpy match plain loops on every tail length" {
    inline for (.{ f32, f64 }) |T| {
        const O = Ops(T);
        var a: [70]T = undefined;
        var b: [70]T = undefined;
        for (&a, &b, 0..) |*x, *y, i| {
            x.* = @floatFromInt(i % 7);
            y.* = @as(T, @floatFromInt(i % 5)) - 2;
        }
        for (0..a.len + 1) |len| {
            var want: T = 0;
            for (a[0..len], b[0..len]) |x, y| want += x * y;
            // Small integers: exact in any order.
            try std.testing.expectEqual(want, O.dot(a[0..len], b[0..len]));
            var y1 = b;
            var y2 = b;
            O.axpy(y1[0..len], 3, a[0..len]);
            for (y2[0..len], a[0..len]) |*y, x| y.* += 3 * x;
            try std.testing.expectEqualSlices(T, &y2, &y1);
        }
    }
}

test "outputDelta's loss is rowLoss exactly, both losses" {
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 3 }, .{ .start = 4, .len = 2 } };
    const specs = [_]Spec{
        .{ .inputs = 1, .layers = &.{.{ .width = 6, .act = .identity }}, .loss = .mse },
        .{ .inputs = 1, .layers = &.{.{ .width = 6, .act = .identity }}, .loss = .{ .softmax_groups = &groups } },
    };
    const out = [_]f32{ 0.3, -1.2, 2.5, 0.7, -0.4, 0.9 };
    const y = [_]f32{ 0, 1, 0, 0.5, 0.25, 0.75 };
    for (specs) |s| {
        var d: [6]f32 = undefined;
        try std.testing.expectEqual(Ops(f32).rowLoss(s, &out, &y), Ops(f32).outputDelta(s, &out, &y, &d));
    }
}
