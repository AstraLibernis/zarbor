// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Dealing rows into folds, for any model: stratified or plain (`assignFolds`), or by group so
//! rows sharing a group share a fold (`assignGroupFolds`). Moved unchanged out of src/cv.zig,
//! which re-exports both; every part deals its folds here, so the same seed gives the same folds
//! to every engine.

const std = @import("std");

/// Assign every row a fold. `stratify` (for logistic) shuffles and deals each
/// class separately, so no fold gets a skewed share of a rare positive class.
/// Round-robin dealing keeps folds within one row of equal size.
pub fn assignFolds(
    gpa: std.mem.Allocator,
    labels: []const f32,
    n_folds: u32,
    seed: u64,
    stratify: bool,
) ![]u32 {
    const n = labels.len;
    const fold = try gpa.alloc(u32, n);
    errdefer gpa.free(fold);

    var order = try gpa.alloc(u32, n);
    defer gpa.free(order);

    var top: f32 = 0;
    for (labels) |y| top = @max(top, y);
    if (stratify and top > 1) {
        // Multiclass: each class's rows, highest class first, each shuffled alone, dealt from one
        // counter. The binary case below is the same rule at two classes.
        const n_class: usize = @as(usize, @intFromFloat(top)) + 1;
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        var at: usize = 0;
        var c = n_class;
        while (c > 0) {
            c -= 1;
            const start = at;
            for (labels, 0..) |y, i| if (y == @as(f32, @floatFromInt(c))) {
                order[at] = @intCast(i);
                at += 1;
            };
            shuffle(r, order[start..at]);
        }
        var f: u32 = 0;
        for (order) |row| {
            fold[row] = f;
            f += 1;
            if (f == n_folds) f = 0;
        }
        return fold;
    }

    var head: usize = 0;
    if (stratify) {
        // Positives then negatives, each shuffled alone, dealt from one counter.
        for (labels, 0..) |y, i| if (y >= 0.5) {
            order[head] = @intCast(i);
            head += 1;
        };
        var tail = head;
        for (labels, 0..) |y, i| if (y < 0.5) {
            order[tail] = @intCast(i);
            tail += 1;
        };
    } else {
        for (order, 0..) |*p, i| p.* = @intCast(i);
        head = n;
    }

    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    shuffle(r, order[0..head]);
    if (head < n) shuffle(r, order[head..]);

    var k: u32 = 0;
    for (order) |row| {
        fold[row] = k;
        k += 1;
        if (k == n_folds) k = 0;
    }
    return fold;
}

/// Assign folds by *group*: rows sharing a group id share a fold. Without it,
/// panel-data CV lies: a ZIP code in May and June split by row scores memory,
/// not generalisation ("new month, known place" vs "unseen place" can differ
/// by several RMSE). Groups go largest-first into the smallest fold, since
/// uneven sizes under round-robin leave folds lopsided.
pub fn assignGroupFolds(
    gpa: std.mem.Allocator,
    groups: []const f32,
    n_folds: u32,
    seed: u64,
) ![]u32 {
    const n = groups.len;
    const fold = try gpa.alloc(u32, n);
    errdefer gpa.free(fold);

    // Distinct group ids, and how many rows each holds.
    var counts: std.array_hash_map.Auto(u64, u32) = .empty;
    defer counts.deinit(gpa);
    for (groups) |g| {
        const key: u64 = @bitCast(@as(f64, g));
        const e = try counts.getOrPut(gpa, key);
        e.value_ptr.* = if (e.found_existing) e.value_ptr.* + 1 else 1;
    }
    const n_groups = counts.count();
    if (n_groups < n_folds) return error.FewerGroupsThanFolds;

    const order = try gpa.alloc(u32, n_groups);
    defer gpa.free(order);
    for (order, 0..) |*v, i| v.* = @intCast(i);

    // Shuffle, then sort by size: ties keep shuffled, not appearance, order.
    var prng: std.Random.DefaultPrng = .init(seed);
    shuffle(prng.random(), order);
    const sizes = counts.values();
    const By = struct {
        s: []const u32,
        fn gt(c: @This(), a: u32, b: u32) bool {
            return c.s[a] > c.s[b];
        }
    };
    std.sort.pdq(u32, order, By{ .s = sizes }, By.gt);

    const load = try gpa.alloc(u32, n_folds);
    defer gpa.free(load);
    @memset(load, 0);

    const of = try gpa.alloc(u32, n_groups);
    defer gpa.free(of);
    for (order) |gi| {
        var best: u32 = 0;
        for (1..n_folds) |k| if (load[k] < load[best]) {
            best = @intCast(k);
        };
        of[gi] = best;
        load[best] += sizes[gi];
    }

    for (groups, 0..) |g, i| {
        const key: u64 = @bitCast(@as(f64, g));
        // getIndex, not a scan: a linear lookup would be rows x groups.
        fold[i] = of[counts.getIndex(key).?];
    }
    return fold;
}

fn shuffle(r: std.Random, xs: []u32) void {
    var i: usize = xs.len;
    while (i > 1) {
        i -= 1;
        const j = r.uintLessThan(usize, i + 1);
        std.mem.swap(u32, &xs[i], &xs[j]);
    }
}
