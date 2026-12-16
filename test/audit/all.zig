// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test root of audit (plans/zarbor/PLAN.md W3): one file per source file of audit/src, reaching it
//! by name (`audit`, audit/src/audit.zig).

test {
    _ = @import("adversarial.zig");
    _ = @import("analyze.zig");
    _ = @import("assoc.zig");
    _ = @import("bars.zig");
    _ = @import("clean.zig");
    _ = @import("discrete.zig");
    _ = @import("drift.zig");
    _ = @import("missingness.zig");
    _ = @import("report.zig");
    _ = @import("signal.zig");
    _ = @import("stats.zig");
    _ = @import("strings.zig");
    _ = @import("table.zig");
    _ = @import("target_rate.zig");
}
