// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! zneuro: neural networks that scale from one CPU core to the whole GPU.
//! One spec and one parameter layout, several backends, chosen by
//! measurement. See docs/PLAN.md.

pub const spec = @import("spec.zig");
pub const Spec = spec.Spec;
pub const reference = @import("reference.zig");
pub const cpu = @import("cpu.zig");
pub const vulkan = @import("vulkan.zig");

test {
    _ = spec;
    _ = reference;
    _ = cpu;
    _ = vulkan;
}
