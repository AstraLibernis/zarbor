// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Every experiment's own tests in one binary (`zig build neurons-test`); importing
//! a file also checks that it still compiles against the library.

test {
    _ = @import("allchallenges.zig");
    _ = @import("blockspeed.zig");
    _ = @import("blocksweep.zig");
    _ = @import("combo.zig");
    _ = @import("goebel.zig");
    _ = @import("gradients.zig");
    _ = @import("history.zig");
    _ = @import("lifewalk.zig");
    _ = @import("matrix.zig");
    _ = @import("patchview.zig");
    _ = @import("placecost.zig");
    _ = @import("selfplay.zig");
    _ = @import("shapeproof.zig");
    _ = @import("shapes.zig");
    _ = @import("hubgroups.zig");
    _ = @import("volshape.zig");
    _ = @import("volwindow.zig");
    _ = @import("volhub.zig");
    _ = @import("timestack.zig");
    _ = @import("tablecv.zig");
    _ = @import("json.zig");
}
