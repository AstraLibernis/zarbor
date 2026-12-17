// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Partitioning a node's rows between its children, in parallel.

const std = @import("std");
const data = @import("data.zig");
const prof = @import("prof.zig");
const split = @import("split.zig");

// `b: anytype` below is always builder.zig's `*Builder`; taking it generically keeps this file
// from importing builder.zig, which imports it (rule 4). One instantiation, so the code is the same.

/// Below this many rows the barriers cost more than the scan saves. Tuned by a sweep (cost rises
/// steadily above this value); see docs/measurements.md. Output identical at every setting.
/// builder.zig's `batch_max_rows` must stay below it (asserted in `partitionSmall`, Debug only).
const parallel_partition_min: usize = 2048;

/// Takes the four fields the decision needs (`split.SplitTest`), not the whole `Split`, which is
/// large (`@sizeOf(Split)`, inline categorical id array): read per row per pass, it slowed
/// partition severely (see docs/measurements.md). Bin element width, blamed twice, was worth
/// nothing.
pub inline fn goesLeft(bin: data.BinIdx, t: split.SplitTest) bool {
    if (bin == 0) return t.missing_left;
    if (t.is_cat) return split.catContains(t.ids, bin);
    return bin <= t.threshold;
}

/// A numeric split as one unsigned compare: `(bin - lo) <= hi` in wrapping u32 arithmetic, with
/// `lo = 1` when missing goes right (bin 0 wraps to the top and fails) and `lo = 0` when it goes
/// left (bin 0 passes). `goesLeft` compiled to three conditional jumps per row; near a good split
/// the side is a coin flip, so they mispredicted constantly. Same decision for every bin. The one
/// split with `threshold = 0` is missing-vs-present, always `missing_left` (`lo = 0`, `hi = 0`:
/// only bin 0 passes); with missing right, `threshold >= 1`, so `hi` never wraps.
const NumTest = struct {
    lo: u32,
    hi: u32,

    fn of(t: split.SplitTest) NumTest {
        std.debug.assert(!t.is_cat and (t.threshold != 0 or t.missing_left));
        const lo: u32 = @intFromBool(!t.missing_left);
        return .{ .lo = lo, .hi = @as(u32, t.threshold) - lo };
    }

    inline fn left(self: NumTest, bin: data.BinIdx) bool {
        return @as(u32, bin) -% self.lo <= self.hi;
    }
};

const CatTest = struct {
    t: split.SplitTest,

    inline fn left(self: CatTest, bin: data.BinIdx) bool {
        return goesLeft(bin, self.t);
    }
};

/// Reorder `rows[start..end]` so the left child's rows come first; only row ids move (gradients are
/// looked up by id). Count / prefix-sum / scatter, with count and scatter (and the copy back) on the
/// pool: done serially, this per-level O(rows) work capped thread scaling (see
/// docs/measurements.md) and made time scale with depth, not node count.
pub fn partition(b: anytype, start: usize, end: usize, sp: split.Split) usize {
    if (b.ds.isWide(sp.feature))
        return partitionOn(b, data.BinIdx, b.ds.columnWide(sp.feature), start, end, sp);
    return partitionOn(b, u8, b.ds.columnNarrow(sp.feature), start, end, sp);
}

/// `partition` on the calling thread, for a node small enough that `partition` would run it serially
/// anyway (`parallel_partition_min`); safe from pool tasks on disjoint row ranges, which is how the
/// builder expands a batch of small nodes at once.
pub fn partitionSmall(b: anytype, start: usize, end: usize, sp: split.Split) usize {
    std.debug.assert(end - start < parallel_partition_min);
    const t = split.SplitTest.of(&sp);
    if (b.ds.isWide(sp.feature)) return serialFor(b, data.BinIdx, b.ds.columnWide(sp.feature), start, end, t);
    return serialFor(b, u8, b.ds.columnNarrow(sp.feature), start, end, t);
}

fn serialFor(b: anytype, comptime C: type, col: []const C, start: usize, end: usize, t: split.SplitTest) usize {
    if (t.is_cat) return partitionSerial(b, C, CatTest, col, start, end, .{ .t = t });
    return partitionSerial(b, C, NumTest, col, start, end, NumTest.of(t));
}

/// Picks the test once per partition, so the row loops are specialised at compile time.
fn partitionOn(b: anytype, comptime C: type, col: []const C, start: usize, end: usize, sp: split.Split) usize {
    const t = split.SplitTest.of(&sp);
    if (t.is_cat) return partitionWith(b, C, CatTest, col, start, end, .{ .t = t });
    return partitionWith(b, C, NumTest, col, start, end, NumTest.of(t));
}

fn partitionWith(
    b: anytype,
    comptime C: type,
    comptime T: type,
    col: []const C,
    start: usize,
    end: usize,
    t: T,
) usize {
    const n = end - start;
    if (n < parallel_partition_min or b.pool.workerCount() == 1)
        return partitionSerial(b, C, T, col, start, end, t);

    const n_chunks = b.pool.workerCount() * 4;
    const csize = (n + n_chunks - 1) / n_chunks;
    const used = (n + csize - 1) / csize;
    std.debug.assert(used <= b.part_counts.len);

    var ctx = PartCtx(C, T){
        .rows = b.rows,
        .rows_out = b.rows_out,
        .col = col,
        .t = t,
        .start = start,
        .chunk = csize,
        .counts = b.part_counts[0..used],
        .left = b.part_left[0..used],
        .right = b.part_right[0..used],
    };

    // 1. How many of each chunk's rows go left.
    const t_c = prof.start();
    b.pool.parallelFor(n, &ctx, PartCtx(C, T).count, csize);
    prof.stop(.part_count, t_c);

    // 2. Prefix sums. `used` is a few dozen at most, so serial is right.
    var total_left: usize = 0;
    for (ctx.counts) |c| total_left += c;
    var l: usize = start;
    var r: usize = start + total_left;
    for (ctx.counts, 0..) |c, i| {
        ctx.left[i] = l;
        ctx.right[i] = r;
        l += c;
        r += (@min((i + 1) * csize, n) - i * csize) - c;
    }

    // 3. Scatter to the scratch buffers, then copy the touched range back.
    const t_s = prof.start();
    b.pool.parallelFor(n, &ctx, PartCtx(C, T).scatter, csize);
    prof.stop(.part_scatter, t_s);
    const t_b = prof.start();
    b.pool.parallelFor(n, &ctx, PartCtx(C, T).copyBack, 8192);
    prof.stop(.part_copy, t_b);

    return start + total_left;
}

/// The one-thread path, stable like the parallel one. Not an in-place Hoare swap: that leaves rows
/// in arbitrary order, and the histogram kernel needs ascending rows for the hardware prefetcher
/// over the row-major matrix. Two branchless passes and a memcpy beat mispredicted swaps anyway.
fn partitionSerial(
    b: anytype,
    comptime C: type,
    comptime T: type,
    col: []const C,
    start: usize,
    end: usize,
    t: T,
) usize {
    const rows = b.rows[start..end];
    const out = b.rows_out;
    var n_left: usize = 0;
    for (rows) |row| n_left += @intFromBool(t.left(col[row]));

    var li = start;
    var ri = start + n_left;
    for (rows) |row| {
        const left = t.left(col[row]);
        const dst = if (left) li else ri;
        out[dst] = row;
        li += @intFromBool(left);
        ri += @intFromBool(!left);
    }
    @memcpy(rows, out[start..end]);
    return start + n_left;
}

/// Generic over the column element type so byte-wide tables keep reading bytes. The one place bin
/// width is visibly paid: one feature walked down scattered rows costs a cache line per row, so the
/// element size is not amortised. Making the whole matrix `u16` made partition much slower while
/// the row-major accumulate did not move (see docs/measurements.md). So the row-major mirror is
/// uniformly `u16` and only this stays narrow.
/// `parallelFor` hands out fixed-size chunks of exactly `chunk` rows (`partitionWith` asks for the
/// size the pool would pick and never runs this with one worker or a range of one chunk, where a
/// single call would get everything), so `begin / chunk` recovers the chunk: count and scatter
/// agree on each chunk's output position with no coordination.
/// The loops copy what they read into locals first: through `self` the compiler reloaded every
/// field per row, since a store to `rows_out` might alias it.
fn PartCtx(comptime C: type, comptime T: type) type {
    return struct {
        const Self = @This();

        rows: []u32,
        rows_out: []u32,
        col: []const C,
        t: T,
        start: usize,
        chunk: usize,
        counts: []usize,
        left: []usize,
        right: []usize,

        fn count(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
            _ = worker;
            const self: *Self = @ptrCast(@alignCast(ctx));
            const col = self.col;
            const t = self.t;
            var n: usize = 0;
            for (self.rows[self.start + begin .. self.start + end]) |row| n += @intFromBool(t.left(col[row]));
            self.counts[begin / self.chunk] = n;
        }

        fn scatter(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
            _ = worker;
            const self: *Self = @ptrCast(@alignCast(ctx));
            const c = begin / self.chunk;
            const col = self.col;
            const t = self.t;
            const out = self.rows_out;
            var li = self.left[c];
            var ri = self.right[c];
            for (self.rows[self.start + begin .. self.start + end]) |row| {
                // Branchless: near a good split the side is a coin flip, so a branch mispredicts
                // about half the time; selecting the cursor costs one cmov.
                const left = t.left(col[row]);
                const dst = if (left) li else ri;
                out[dst] = row;
                li += @intFromBool(left);
                ri += @intFromBool(!left);
            }
        }

        fn copyBack(ctx: *anyopaque, worker: usize, begin: usize, end: usize) void {
            _ = worker;
            const self: *Self = @ptrCast(@alignCast(ctx));
            const a = self.start + begin;
            const b_ = self.start + end;
            @memcpy(self.rows[a..b_], self.rows_out[a..b_]);
        }
    };
}
