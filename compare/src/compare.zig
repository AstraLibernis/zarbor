// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! compare's files as one module, `compare`, for its tests in test/compare/ (`zig build
//! compare-test`; plans/zarbor/PLAN.md W3). The program's root is main.zig.

pub const agree = @import("agree.zig");
pub const load = @import("load.zig");
pub const relied = @import("relied.zig");
pub const run = @import("run.zig");
pub const scores = @import("scores.zig");
