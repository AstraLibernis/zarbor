// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! audit's files as one module, `audit`, for its tests in test/audit/ (`zig build audit-test`;
//! plans/zarbor/PLAN.md W3). The program's root is main.zig.

pub const adversarial = @import("adversarial.zig");
pub const analyze = @import("analyze.zig");
pub const assoc = @import("assoc.zig");
pub const bars = @import("bars.zig");
pub const clean = @import("clean.zig");
pub const discrete = @import("discrete.zig");
pub const drift = @import("drift.zig");
pub const missingness = @import("missingness.zig");
pub const report = @import("report.zig");
pub const signal = @import("signal.zig");
pub const stats = @import("stats.zig");
pub const strings = @import("strings.zig");
pub const table = @import("table.zig");
pub const target_rate = @import("target_rate.zig");
