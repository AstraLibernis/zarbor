// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The experiments as one module, `experiments`, for their tests in test/neurons/experiments/
//! (`zig build neurons-test`; plans/zarbor/PLAN.md W3). Each is still built as its own program.

pub const allchallenges = @import("allchallenges.zig");
pub const blockspeed = @import("blockspeed.zig");
pub const blocksweep = @import("blocksweep.zig");
pub const combo = @import("combo.zig");
pub const goebel = @import("goebel.zig");
pub const gradients = @import("gradients.zig");
pub const history = @import("history.zig");
pub const matrix = @import("matrix.zig");
pub const placecost = @import("placecost.zig");
pub const selfplay = @import("selfplay.zig");
pub const shapeproof = @import("shapeproof.zig");
pub const shapes = @import("shapes.zig");
pub const hubgroups = @import("hubgroups.zig");
pub const volshape = @import("volshape.zig");
pub const volwindow = @import("volwindow.zig");
pub const volhub = @import("volhub.zig");
pub const timestack = @import("timestack.zig");
pub const tablecv = @import("tablecv.zig");
