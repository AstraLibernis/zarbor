// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/strings.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const an = @import("audit").analyze;
const Fold = @import("audit").strings.Fold;
const baseFormRaw = @import("audit").strings.baseFormRaw;
const baseForm = @import("audit").strings.baseForm;
const isPunctuationOnly = @import("audit").strings.isPunctuationOnly;
const key = @import("audit").strings.key;
const isMarker = @import("audit").strings.isMarker;
const visible = @import("audit").strings.visible;
const tbl = @import("audit").table;
const count = @import("audit").strings.count;

const testing = std.testing;

test "baseForm: deepchecks' rule, with the empty fallback" {
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("newyork", baseForm(&buf, "New-York"));
    try testing.expectEqualStrings("newyork", baseForm(&buf, " new york! "));
    try testing.expectEqualStrings("***", baseForm(&buf, "***"));
    try testing.expectEqualStrings("", baseFormRaw(&buf, "***"));
    // Non-ASCII letters stay; NBSP, en dash and curly quotes go.
    try testing.expectEqualStrings("café", baseForm(&buf, "Café"));
    try testing.expectEqualStrings("newyork", baseForm(&buf, "New\u{00A0}York"));
    try testing.expectEqualStrings("ab", baseForm(&buf, "a\u{2013}b"));
    try testing.expectEqualStrings("ok", baseForm(&buf, "\u{201C}OK\u{201D}"));
    // Invalid UTF-8 bytes are kept, never dropped silently.
    try testing.expectEqualStrings("a\xFFb", baseForm(&buf, "a\xFF-b"));
}

test "punctuation only, short and long" {
    try testing.expect(isPunctuationOnly("?"));
    try testing.expect(isPunctuationOnly("— —"));
    try testing.expect(!isPunctuationOnly(""));
    try testing.expect(!isPunctuationOnly("a-"));
    try testing.expect(isPunctuationOnly(&@as([100]u8, @splat('-'))));
    try testing.expect(!isPunctuationOnly(&@as([100]u8, @splat('-')) ++ "x"));
    try testing.expect(!isPunctuationOnly(&@as([100]u8, @splat('-')) ++ "é"));
}

test "markers on base form" {
    for ([_][]const u8{ "NA", "N/A", "n.a.", "#N/A", "(null)", "<NA>", "NULL", "None", "nan", "?" }) |m| try testing.expect(isMarker(m));
    for ([_][]const u8{ "", "-", "Nancy", "nano", "nullable", "a" }) |m| try testing.expect(!isMarker(m));
}

test "key: numbers never fold on base form" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings("new-york", try key(arena, &buf, "New-York", .case));
    try testing.expectEqualStrings("newyork", try arena.dupe(u8, try key(arena, &buf, "New-York", .spelling)));
    try testing.expectEqualStrings("-5", try arena.dupe(u8, try key(arena, &buf, "-5", .spelling)));
    try testing.expectEqualStrings("1.5", try arena.dupe(u8, try key(arena, &buf, "1.5", .spelling)));
    // Longer than the buffer: the arena takes it.
    try testing.expectEqualStrings("averyveryverylongvalue", try key(arena, &buf, "A-Very-Very-Very-Long-Value", .spelling));
}

fn analyzed(arena: std.mem.Allocator, train: []const u8, tst: ?[]const u8, fold: Fold) !an.Analysis {
    var tables: std.ArrayList(tbl.Table) = .empty;
    try tables.append(arena, try tbl.parse(arena, .train, "train", train));
    if (tst) |t| try tables.append(arena, try tbl.parse(arena, .@"test", "test", t));
    return an.analyze(arena, tables.items, .{ .shift_warn = 1, .fold = fold });
}

test "spelling variants: reported and kept apart by default, merged with --fold=spelling" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const train = "id,c\n0,New York\n1,New York\n2,new-york\n3,Boston\n4,-5\n5,5\n";
    const tst = "id,c\n6,NEW YORK!\n7,Boston\n";
    const a = try analyzed(arena, train, tst, .case);
    // "New York"/"new-york"/"NEW YORK!" are 3 levels; -5 and 5 never group.
    try testing.expectEqual(@as(usize, 1), a.spelling_groups.len);
    try testing.expectEqual(@as(usize, 3), a.spelling_groups[0].spellings.len);
    try testing.expectEqual(@as(usize, 1), count(&a, .spelling_variants, null));
    try testing.expectEqual(@as(usize, 1), count(&a, .spelling_variants, .@"test"));
    const merged = try analyzed(arena, train, tst, .spelling);
    try testing.expectEqual(@as(usize, 0), merged.spelling_groups.len);
    try testing.expectEqual(@as(usize, 0), count(&merged, .spelling_variants, .@"test"));
    // One level for all three spellings, written the most common way.
    const c = &merged.columns[1];
    try testing.expectEqual(c.at(.train).?.cat[0], c.at(.train).?.cat[2]);
    try testing.expectEqual(c.at(.train).?.cat[0], c.at(.@"test").?.cat[0]);
    try testing.expectEqualStrings("New York", c.levels[c.at(.train).?.cat[0]]);
    try testing.expect(c.at(.train).?.cat[4] != c.at(.train).?.cat[5]);
}

test "punctuation-only values: noted when rare, warned past 0.1%, markers excluded" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var csv: std.ArrayList(u8) = .empty;
    try csv.appendSlice(arena, "id,c\n");
    for (0..2000) |i| try csv.print(arena, "{d},{s}\n", .{ i, if (i == 7) "-" else if (i == 8) "?" else "a" });
    const rare = try analyzed(arena, csv.items, null, .case);
    var sev: ?an.Severity = null;
    var msg: []const u8 = "";
    for (rare.findings.items) |f| if (f.code == .punctuation_only) {
        sev = f.sev;
        msg = f.msg;
    };
    // "-" counts; "?" is a missing marker, reported as such, not here.
    try testing.expect(std.mem.startsWith(u8, msg, "1 values are only punctuation"));
    try testing.expect(std.mem.find(u8, msg, "\"?\"") == null);
    try testing.expectEqual(an.Severity.info, sev.?);
    const many = try analyzed(arena, "id,c\n0,***\n1,a\n2,b\n", null, .case);
    for (many.findings.items) |f| if (f.code == .punctuation_only) {
        sev = f.sev;
    };
    try testing.expectEqual(an.Severity.warn, sev.?);
}

test "mixed missing: two marker spellings with no empty values still count" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const two = try analyzed(arena, "id,x\n0,1\n1,NA\n2,null\n3,4\n", null, .case);
    try testing.expectEqual(@as(usize, 1), count(&two, .mixed_missing, .train));
    const one = try analyzed(arena, "id,x\n0,1\n1,NA\n2,NA\n3,4\n", null, .case);
    try testing.expectEqual(@as(usize, 0), count(&one, .mixed_missing, .train));
    // Base-form markers make a numeric column's "n.a." missing, not junk.
    const dotted = try analyzed(arena, "id,x\n0,1\n1,n.a.\n2,3\n", null, .case);
    try testing.expectEqual(@as(usize, 0), count(&dotted, .junk, .train));
}

test "visible: invisible characters are shown, everything else is untouched" {
    var buf: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try buf.writer.print("{f}|{f}|{f}|{f}", .{ visible("New\u{00A0}York"), visible("a\u{200B}b\tc"), visible("Café “x”"), visible("bad\xFF") });
    try testing.expectEqualStrings("New<U+00A0>York|a<U+200B>b<U+0009>c|Café “x”|bad\xFF", buf.written());
}

test "a merged group is not reported even when its column has other findings" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // "-" makes the column worth a row scan; the New York spellings are one
    // level under --fold spelling and must not come back as variants.
    const a = try analyzed(arena, "id,c\n0,New York\n1,new-york\n2,-\n3,Boston\n", null, .spelling);
    try testing.expectEqual(@as(usize, 0), a.spelling_groups.len);
    try testing.expectEqual(@as(usize, 0), count(&a, .spelling_variants, null));
    try testing.expectEqual(@as(usize, 1), count(&a, .punctuation_only, .train));
}
