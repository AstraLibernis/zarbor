// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test root of compare (plans/zarbor/PLAN.md W3): one file per source file of compare/src, reaching
//! it by name (`compare`, compare/src/compare.zig).

test {
    _ = @import("agree.zig");
    _ = @import("load.zig");
    _ = @import("relied.zig");
    _ = @import("run.zig");
    _ = @import("scores.zig");
}
