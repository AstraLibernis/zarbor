// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of compare/src/relied.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const record = @import("record");
const load = @import("compare").load;
const measure = @import("compare").relied.measure;
const write = @import("compare").relied.write;

const testing = std.testing;

test "a model's value is the mean over its records; a column one engine lacks is missing, not zero" {
    var f = try load.Fixture.init();
    defer f.deinit();
    const arena = f.arena_state.allocator();
    const rows = &load.Fixture.four_rows;
    _ = try f.record_("t1", "trees", "aa", 1, &.{}, rows);
    _ = try f.record_("n1", "net", "aa", 1, &.{.{ "seed", "1" }}, rows);
    _ = try f.record_("n2", "net", "aa", 1, &.{.{ "seed", "2" }}, rows);
    const head = record.headers.features ++ "\n";
    // Trees: Age and Fare; `gain` is not a shared measure and is left out.
    try f.file("t1", "features.csv", head ++ "t1,Age,Age,perm_drop,0.02,,out\nt1,Fare,Fare,perm_drop,0.10,,out\nt1,Age,Age,shap_mean_abs,1,,out\nt1,Fare,Fare,shap_mean_abs,3,,out\nt1,Age,Age,gain,99,,in\n");
    // The network: Age in both records (0.04 and 0.08), Deck in one; no Fare at all.
    try f.file("n1", "features.csv", head ++ "n1,Age,Age,perm_drop,0.04,,out\nn1,Deck,Deck,perm_drop,0.30,,out\nn1,Age,Age,shap_mean_abs,2,,out\nn1,Deck,Deck,shap_mean_abs,2,,out\nn1,Age,(column),w1_abs,7,,in\n");
    try f.file("n2", "features.csv", head ++ "n2,Age,Age,perm_drop,0.08,,out\nn2,Age,Age,shap_mean_abs,5,,out\n");
    try f.file("", "index.csv", record.index_header ++ "\nt1,trees,,,,,,accuracy,,,,,\nn1,net,,,,,,accuracy,,,,,\nn2,net,,,,,,accuracy,,,,,\n");

    var problem: load.Problem = .{};
    const l = try load.load(testing.allocator, arena, testing.io, &.{try std.Io.Dir.path.join(arena, &.{ f.base, "runs" })}, &problem);
    const r = try measure(testing.allocator, arena, testing.io, &l);

    // Deck 0.30 (network only), Fare 0.10 (trees only), Age (0.02 + 0.06) / 2 = 0.04.
    try testing.expectEqual(3, r.columns.len);
    try testing.expectEqualStrings("Deck", r.columns[0]);
    try testing.expectEqualStrings("Fare", r.columns[1]);
    try testing.expectEqualStrings("Age", r.columns[2]);
    const net: usize = if (std.mem.eql(u8, l.models[0].name, "net")) 0 else 1;
    const trees = 1 - net;
    try testing.expect(std.math.isNan(r.perm_drop[trees][0])); // trees have no Deck
    try testing.expect(std.math.isNan(r.perm_drop[net][1])); // the network has no Fare
    try testing.expect(std.math.isNan(r.shap_share[net][1]));
    try testing.expectApproxEqAbs(0.02, r.perm_drop[trees][2], 1e-7);
    try testing.expectApproxEqAbs(0.06, r.perm_drop[net][2], 1e-7); // the mean of 0.04 and 0.08
    try testing.expectApproxEqAbs(0.30, r.perm_drop[net][0], 1e-7); // one record has it: its value
    try testing.expectApproxEqAbs(0.25, r.shap_share[trees][2], 1e-7); // 1 of 1 + 3
    try testing.expectApproxEqAbs(0.75, r.shap_share[net][2], 1e-7); // the mean of 2/4 and 5/5
    try testing.expect(r.one_metric);
    try testing.expectEqualStrings("accuracy", r.metric[0]);

    var text: std.Io.Writer.Allocating = .init(arena);
    try write(&text.writer, &l, &r);
    // Fare: a number for the trees, an empty cell for the network (whichever comes first).
    const fare = if (trees == 0) "| Fare | 10.00 | |" else "| Fare | | 10.00 |";
    try testing.expect(std.mem.find(u8, text.written(), fare) != null);
    try testing.expect(std.mem.find(u8, text.written(), "accuracy for every model") != null);
}
