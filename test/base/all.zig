// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Test root of the base modules (router.zig `base`; plans/zarbor/PLAN.md W3). Each file tests one
//! module, reached by name. The folded copies (src/vendor/) keep their own tests.

test {
    _ = @import("args.zig");
    _ = @import("bins.zig");
    _ = @import("errors.zig");
    _ = @import("version.zig");
}
