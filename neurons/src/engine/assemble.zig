// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Building a whole from parts a network has scored, with an exact check
//! of what fits. The network guides; the check decides. Whatever the parts
//! are (squares in a box, moves, pieces), the caller gives:
//!
//!   ctx.fits(placed: []const usize, part: usize) bool
//!
//! with parts as indices into the caller's own list, and one score per
//! part (higher: more likely to belong; the network's log-odds will do).
//!
//! - `greedy`: best first, keep every part that fits, stop at the target.
//!   One confident wrong part can block the right ones for good.
//! - `repair`: greedy, then while short of the target, ban one of the
//!   build's least confident parts and build again; keep a ban that places
//!   more. It optimises the count the caller needs.
//!
//! Tried and dropped (Göbel strip packing, plans/zarbor/archive/neurons-PLAN-2026-11-30.md): a beam over
//! take-or-skip decisions ranked by the network's likelihood of the whole
//! set. With left-out parts free it filled with builds that took a wrong
//! part early (blocked parts cost nothing); charging them fixed that, but
//! the likelihood itself was the wrong goal: every right square overlaps
//! look-alike decoys the network is unsure of, so the most likely builds
//! took almost nothing (about 100 of 974 squares). A packing wants the
//! most parts placed, not the most probable set.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Result = struct {
    /// Parts placed (indices into the caller's list), in the order taken.
    placed: []usize,
    /// Whether the target was reached.
    complete: bool,

    pub fn deinit(r: *Result, gpa: Allocator) void {
        gpa.free(r.placed);
        r.* = undefined;
    }
};

/// The parts by score, best first (ties by index). Caller frees.
fn ranked(gpa: Allocator, scores: []const f32) Allocator.Error![]usize {
    const order = try gpa.alloc(usize, scores.len);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, scores, struct {
        fn lt(sc: []const f32, a: usize, b: usize) bool {
            return sc[a] > sc[b] or (sc[a] == sc[b] and a < b);
        }
    }.lt);
    return order;
}

/// Best first, every part that fits, up to `target`. Caller deinits.
pub fn greedy(gpa: Allocator, ctx: anytype, scores: []const f32, target: usize) Allocator.Error!Result {
    const order = try ranked(gpa, scores);
    defer gpa.free(order);
    return greedyOver(gpa, ctx, order, null, target);
}

/// Greedy along `order`, leaving out the parts in `banned`.
fn greedyOver(gpa: Allocator, ctx: anytype, order: []const usize, banned: ?*const std.bit_set.Dynamic, target: usize) Allocator.Error!Result {
    var placed: std.ArrayList(usize) = .empty;
    errdefer placed.deinit(gpa);
    for (order) |i| {
        if (placed.items.len == target) break;
        if (banned) |b| if (b.isSet(i)) continue;
        if (ctx.fits(placed.items, i)) try placed.append(gpa, i);
    }
    const complete = placed.items.len == target;
    return .{ .placed = try placed.toOwnedSlice(gpa), .complete = complete };
}

pub const RepairOptions = struct {
    /// Parts tried per round: the build's least confident first.
    tries: usize = 64,
    /// Rounds; each keeps one ban that placed more.
    rounds: usize = 16,
};

/// Greedy, then repair (see the file comment). Each round costs up to
/// `tries` greedy builds. Caller deinits.
pub fn repair(gpa: Allocator, ctx: anytype, scores: []const f32, target: usize, opts: RepairOptions) Allocator.Error!Result {
    const order = try ranked(gpa, scores);
    defer gpa.free(order);
    var banned: std.bit_set.Dynamic = try .initEmpty(gpa, scores.len);
    defer banned.deinit(gpa);
    var best = try greedyOver(gpa, ctx, order, null, target);
    errdefer best.deinit(gpa);
    var round: usize = 0;
    while (!best.complete and round < opts.rounds) : (round += 1) {
        const doubt = try gpa.dupe(usize, best.placed);
        defer gpa.free(doubt);
        std.mem.sort(usize, doubt, scores, struct {
            fn lt(sc: []const f32, a: usize, b: usize) bool {
                return sc[a] < sc[b] or (sc[a] == sc[b] and a < b);
            }
        }.lt);
        var improved = false;
        for (doubt[0..@min(opts.tries, doubt.len)]) |p| {
            banned.set(p);
            var trial = try greedyOver(gpa, ctx, order, &banned, target);
            if (trial.placed.len > best.placed.len) {
                best.deinit(gpa);
                best = trial;
                improved = true;
                break;
            }
            trial.deinit(gpa);
            banned.unset(p);
        }
        if (!improved) break;
    }
    return best;
}

// ---- tests ----------------------------------------------------------------------

/// Unit intervals [pos, pos + 1) on a line: a part fits when it overlaps
/// none placed.
pub const Line = struct {
    pos: []const f32,

    pub fn fits(l: Line, placed: []const usize, part: usize) bool {
        for (placed) |q| if (@abs(l.pos[q] - l.pos[part]) < 1) return false;
        return true;
    }
};
