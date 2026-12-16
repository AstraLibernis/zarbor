// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The tests of audit/src/clean.zig, reaching it by name (plans/zarbor/PLAN.md W3).

const std = @import("std");
const cleaned = @import("audit").clean.cleaned;

const testing = std.testing;

test "clean: trim, missing, case fold, bool target, id sort, column order, quoting" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const out = try cleaned(arena, "\xEF\xBB\xBFid,x,c,y\r\n" ++
        "2, 7 ,Eco,False\r\n" ++
        "0,NA,eco,True\r\n" ++
        "1,,\"a,b\",True\r\n" ++
        "3,1e3,Eco,False\r\n", "c,id,x\n Eco ,5,1\nECO,4,2\n");
    try testing.expectEqualStrings("id,x,c,y\n" ++
        "0,,Eco,1\n" ++
        "1,,\"a,b\",1\n" ++
        "2,7,Eco,0\n" ++
        "3,1e3,Eco,0\n", out[0]);
    try testing.expectEqualStrings("id,x,c\n4,2,Eco\n5,1,Eco\n", out[1]);
}

test "clean: a clean file comes back byte-identical" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const train = "id,x,c,y\n0,1.5,a,1\n1,2,\"q\"\"uote\",0\n";
    const out = try cleaned(arena, train, "id,x,c\n2,3,a\n");
    try testing.expectEqualStrings(train, out[0]);
}
