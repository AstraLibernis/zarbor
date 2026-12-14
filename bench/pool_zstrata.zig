// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zstrata's pool under base `pool`'s names, for decision D3's real jobs (docs/PLAN.md section 8,
//! LATER-D3 P1). Only `zig build -Dpool=zstrata` (or the neurons default) points the name `pool`
//! here; base itself never imports zstrata. Removed when one pool is kept (P2).

const std = @import("std");

pub const Pool = @import("zstrata").Pool;
pub const TaskFn = *const fn (ctx: *anyopaque, worker: usize, begin: usize, end: usize) void;
pub const cache_line = std.atomic.cache_line;
/// zstrata keeps the same budget (8192, its cpu/pool.zig) but does not export it.
pub const spin_budget: u32 = 8192;
