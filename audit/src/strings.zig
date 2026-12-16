// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! M3 — spelling variants beyond case, punctuation-only values, missing
//! markers matched on base form (plans/zarbor/archive/audit-PLAN-2026-12-15.md).
//!
//! The base-form rule is deepchecks' `string_baseform` (`utils/strings.py`,
//! re-read at 98475d1; ideas only, AGPL): drop every non-alphanumeric
//! character, lowercase; if nothing is left, keep the value. Its checks
//! `string_mismatch`, `string_mismatch_comparison`, `special_chars` (warn
//! above 0.1% of rows) and `mixed_nulls` ({none, null, nan, na, ""} on base
//! form) are the models for the findings here. Differences, and why:
//! - Base-form groups are **reported, not merged** by default: dropping
//!   punctuation joins values that differ ("A-1"/"A1", "C++"/"C"). `clean`
//!   folds case only unless `--fold spelling` is given.
//! - Values that parse as numbers never join a base-form group: "-5"/"5"
//!   and "1.5"/"15" share a base form and are different values.
//! - Unicode: zscour has no Unicode alphanumeric table. Non-ASCII code points
//!   count as letters, except the common punctuation and space blocks below;
//!   case folding is ASCII only. A known gap (M10).

const std = @import("std");
const an = @import("analyze.zig");
const Role = an.Role;

/// How values become one level.
pub const Fold = enum {
    /// "Eco" = "eco" = "ECO". Safe; the default.
    case,
    /// Also "New-York" = "new york" = "NEW YORK!". Opt-in.
    spelling,
};

/// Non-ASCII code points treated as punctuation or space: Latin-1
/// punctuation and NBSP, × and ÷, General Punctuation (dashes, curly quotes,
/// zero-width and odd spaces), CJK punctuation, the small-form and fullwidth
/// ASCII-punctuation blocks.
fn isUnicodePunct(cp: u21) bool {
    return (cp >= 0x00A0 and cp <= 0x00BF) or cp == 0x00D7 or cp == 0x00F7 or
        (cp >= 0x2000 and cp <= 0x206F) or (cp >= 0x3000 and cp <= 0x303F) or
        (cp >= 0xFE10 and cp <= 0xFE6F) or (cp >= 0xFF00 and cp <= 0xFF0F) or
        (cp >= 0xFF1A and cp <= 0xFF20) or (cp >= 0xFF3B and cp <= 0xFF40) or
        (cp >= 0xFF5B and cp <= 0xFF65) or cp == 0xFEFF;
}

/// Alphanumerics of `s`, ASCII lowercased, into `out` (at least `s.len`
/// bytes). Empty when `s` has none. Invalid UTF-8 bytes are kept.
pub fn baseFormRaw(out: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            if (std.ascii.isAlphanumeric(b)) {
                out[n] = std.ascii.toLower(b);
                n += 1;
            }
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(b) catch {
            out[n] = b;
            n += 1;
            i += 1;
            continue;
        };
        if (i + len > s.len) {
            @memcpy(out[n..][0 .. s.len - i], s[i..]);
            n += s.len - i;
            break;
        }
        const decoded = switch (len) {
            2 => std.unicode.utf8Decode2(s[i..][0..2].*),
            3 => std.unicode.utf8Decode3(s[i..][0..3].*),
            4 => std.unicode.utf8Decode4(s[i..][0..4].*),
            else => error.Utf8ExpectedContinuation, // len 1 is ASCII, handled above
        };
        const cp = decoded catch {
            out[n] = b;
            n += 1;
            i += 1;
            continue;
        };
        if (!isUnicodePunct(cp)) {
            @memcpy(out[n..][0..len], s[i..][0..len]);
            n += len;
        }
        i += len;
    }
    return out[0..n];
}

/// deepchecks' base form: alphanumerics lowercased, or `s` itself when it
/// has none.
pub fn baseForm(out: []u8, s: []const u8) []const u8 {
    const b = baseFormRaw(out, s);
    return if (b.len == 0) s else b;
}

/// Punctuation and spaces only: "?", "-", "***", "…".
pub fn isPunctuationOnly(s: []const u8) bool {
    if (s.len == 0) return false;
    var buf: [64]u8 = undefined;
    if (s.len > buf.len) {
        // Long values: scan without copying.
        var i: usize = 0;
        while (i < s.len) : (i += 1) if (s[i] < 0x80 and std.ascii.isAlphanumeric(s[i])) return false;
        var tmp: [4]u8 = undefined;
        i = 0;
        while (i < s.len) {
            const len = std.unicode.utf8ByteSequenceLength(s[i]) catch return false;
            if (len == 1 or i + len > s.len) {
                i += 1;
                continue;
            }
            if (baseFormRaw(&tmp, s[i..][0..len]).len > 0) return false;
            i += len;
        }
        return true;
    }
    return baseFormRaw(&buf, s).len == 0;
}

fn looksNumeric(s: []const u8) bool {
    _ = std.fmt.parseFloat(f64, s) catch return false;
    return true;
}

/// The key two values share when they are one level: lowercase (`case`), or
/// the base form (`spelling`) for values that are not numbers. Written into
/// `buf`, or the arena when `s` does not fit.
pub fn key(arena: std.mem.Allocator, buf: []u8, s: []const u8, mode: Fold) ![]const u8 {
    const out = if (s.len <= buf.len) buf[0..s.len] else try arena.alloc(u8, s.len);
    if (mode == .spelling and !looksNumeric(s)) {
        const b = baseFormRaw(out, s);
        if (b.len > 0) return b;
    }
    return std.ascii.lowerString(out, s);
}

/// Missing-value spellings, matched on base form so "N/A", "n.a.", "#N/A",
/// "(null)", "<NA>" and "NULL" all count (deepchecks' `mixed_nulls` list).
const marker_bases = [_][]const u8{ "na", "nan", "null", "none", "nil" };

pub fn isMarker(s: []const u8) bool {
    if (std.mem.eql(u8, s, "?")) return true;
    if (s.len == 0 or s.len > 8) return false;
    // Fast reject, run on every field while sniffing types: every marker's
    // first letter or digit is an "n". Numbers fail on their first byte.
    for (s) |b| {
        if (b < 0x80 and std.ascii.isAlphanumeric(b)) {
            if (b != 'n' and b != 'N') return false;
            break;
        }
    }
    var buf: [8]u8 = undefined;
    const b = baseFormRaw(&buf, s);
    for (marker_bases) |m| if (std.mem.eql(u8, b, m)) return true;
    return false;
}

/// Characters a reader cannot see or tell from a plain space: ASCII control
/// characters, NBSP, the Unicode space and zero-width runs, BOM, ideographic
/// space.
fn isInvisible(cp: u21) bool {
    return cp < 0x20 or cp == 0x7F or cp == 0x00A0 or cp == 0x00AD or
        (cp >= 0x2000 and cp <= 0x200F) or (cp >= 0x2028 and cp <= 0x202F) or
        (cp >= 0x205F and cp <= 0x206F) or cp == 0x3000 or cp == 0xFEFF;
}

/// A value as a reader should see it: invisible characters written as
/// `<U+00A0>`, so "New York" and "New<U+00A0>York" do not look identical.
/// Format with `{f}`.
pub const Visible = struct {
    s: []const u8,

    pub fn format(v: Visible, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var i: usize = 0;
        const s = v.s;
        while (i < s.len) {
            const len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
            if (i + len > s.len) {
                try w.writeAll(s[i..]);
                return;
            }
            const cp: u21 = switch (len) {
                1 => s[i],
                2 => std.unicode.utf8Decode2(s[i..][0..2].*) catch 0xFFFD,
                3 => std.unicode.utf8Decode3(s[i..][0..3].*) catch 0xFFFD,
                4 => std.unicode.utf8Decode4(s[i..][0..4].*) catch 0xFFFD,
                else => 0xFFFD,
            };
            if (isInvisible(cp)) {
                try w.print("<U+{X:0>4}>", .{cp});
            } else try w.writeAll(s[i..][0..len]);
            i += len;
        }
    }
};

pub fn visible(s: []const u8) Visible {
    return .{ .s = s };
}

// ------------------------------------------------------------------ checks

/// Share of a file's rows of punctuation-only values above which they are a
/// warning, not a note (deepchecks' `special_chars` default, 0.1%).
const punct_warn_share = 0.001;

pub const Spelling = struct {
    text: []const u8,
    /// Rows per file: train, test, extra.
    rows: [3]usize,
    level: u32,
};

/// Spellings that share a base form but are separate levels.
pub const Group = struct {
    column: usize,
    base: []const u8,
    spellings: []const Spelling,
};

const roles = [_]Role{ .train, .@"test", .extra };

/// Add spelling-variant and punctuation-only findings for every categorical
/// column, and fill `cx.a.spelling_groups`.
pub fn run(cx: an.Ctx) !void {
    const a = cx.a;
    const arena = cx.arena;
    var groups: std.ArrayList(Group) = .empty;
    var buf: [256]u8 = undefined;

    for (a.columns, 0..) |*c, ci| {
        if (c.kind != .categorical) continue;

        // Work from the distinct spellings `analyze` collected; rows are
        // scanned only for a column that has something to report.
        var punct_set: std.array_hash_map.String(void) = .empty;
        var by_base: std.array_hash_map.String(std.ArrayList(Spelling)) = .empty;
        for (c.spellings, 0..) |sps, id| for (sps) |sp| {
            if (!isMarker(sp) and isPunctuationOnly(sp)) try punct_set.put(arena, sp, {});
            if (looksNumeric(sp)) continue;
            const b = baseFormRaw(if (sp.len <= buf.len) buf[0..sp.len] else try arena.alloc(u8, sp.len), sp);
            if (b.len == 0) continue;
            const gop = try by_base.getOrPut(arena, try arena.dupe(u8, b));
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(arena, .{ .text = sp, .rows = .{ 0, 0, 0 }, .level = @intCast(id) });
        };
        var interesting: std.array_hash_map.String(void) = .empty;
        for (punct_set.keys()) |sp| try interesting.put(arena, sp, {});
        for (by_base.values()) |list| {
            var separate = false;
            for (list.items[1..]) |sp| separate = separate or sp.level != list.items[0].level;
            if (separate) for (list.items) |sp| try interesting.put(arena, sp.text, {});
        }
        if (interesting.count() == 0) continue;

        // Rows per interesting spelling per file.
        var spellings: std.array_hash_map.String([3]usize) = .empty;
        var punct: [3]std.array_hash_map.String(usize) = .{ .empty, .empty, .empty };
        for (roles, 0..) |role, k| {
            const t = a.table(role) orelse continue;
            const p = c.at(role) orelse continue;
            for (t.cols[p.src]) |raw| {
                const sp = an.trim(raw);
                if (sp.len == 0 or !interesting.contains(sp)) continue;
                const gop = try spellings.getOrPut(arena, sp);
                if (!gop.found_existing) gop.value_ptr.* = .{ 0, 0, 0 };
                gop.value_ptr[k] += 1;
                if (punct_set.contains(sp)) {
                    const pg = try punct[k].getOrPut(arena, sp);
                    if (!pg.found_existing) pg.value_ptr.* = 0;
                    pg.value_ptr.* += 1;
                }
            }
        }
        for (by_base.values()) |list| for (list.items) |*sp| {
            sp.rows = spellings.get(sp.text) orelse .{ 0, 0, 0 };
        };

        // Punctuation-only values, per file.
        for (roles, 0..) |role, k| {
            if (punct[k].count() == 0) continue;
            const p = c.at(role).?;
            var total: usize = 0;
            for (punct[k].values()) |v| total += v;
            var list: std.ArrayList(u8) = .empty;
            for (punct[k].keys()[0..@min(punct[k].count(), 4)], punct[k].values()[0..@min(punct[k].count(), 4)], 0..) |s, v, i|
                try list.print(arena, "{s}\"{f}\" ×{d}", .{ if (i > 0) ", " else "", visible(s), v });
            if (punct[k].count() > 4) try list.print(arena, ", … {d} more", .{punct[k].count() - 4});
            const share = @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(@max(p.n, 1)));
            try cx.add(if (share > punct_warn_share) .warn else .info, .punctuation_only, role, c.name, "{d} values are only punctuation — placeholders for unknown? {s}", .{ total, list.items });
        }

        // Base-form groups whose spellings are separate levels.
        for (by_base.keys(), by_base.values()) |b, list| {
            if (list.items.len < 2) continue;
            var separate = false;
            for (list.items[1..]) |sp| separate = separate or sp.level != list.items[0].level;
            if (!separate) continue; // one level: case_variants already reports it
            try groups.append(arena, .{ .column = ci, .base = b, .spellings = list.items });
            var text: std.ArrayList(u8) = .empty;
            for (list.items[0..@min(list.items.len, 6)], 0..) |sp, i| {
                try text.print(arena, "{s}\"{f}\" (", .{ if (i > 0) ", " else "", visible(sp.text) });
                var first = true;
                for (roles, sp.rows) |role, k| if (k > 0) {
                    try text.print(arena, "{s}{s} {d}", .{ if (first) "" else ", ", role.label(), k });
                    first = false;
                };
                try text.appendSlice(arena, ")");
            }
            if (list.items.len > 6) try text.print(arena, ", … {d} more", .{list.items.len - 6});
            try cx.add(.warn, .spelling_variants, null, c.name, "{d} spellings of one value are separate levels: {s}; --fold=spelling merges them", .{ list.items.len, text.items });

            // Test spellings train never uses, for a value train has.
            var train_has = false;
            for (list.items) |sp| train_has = train_has or sp.rows[0] > 0;
            if (!train_has) continue;
            for (list.items) |sp| if (sp.rows[0] == 0 and sp.rows[1] > 0) {
                var in_train = false;
                for (list.items) |o| in_train = in_train or (o.level == sp.level and o.rows[0] > 0);
                if (!in_train) try cx.add(.warn, .spelling_variants, .@"test", c.name, "\"{f}\" ({d} rows) is spelled a way train never uses; a model will treat it as an unseen level", .{ visible(sp.text), sp.rows[1] });
            };
        }
    }
    a.spelling_groups = groups.items;
}

// ------------------------------------------------------------------ tests

const tbl = @import("table.zig");

pub fn count(a: *const an.Analysis, code: an.Code, table: ?Role) usize {
    var n: usize = 0;
    for (a.findings.items) |f| n += @intFromBool(f.code == code and f.table == table);
    return n;
}
