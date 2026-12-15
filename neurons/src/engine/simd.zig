// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Vector width and multiply-add for hot loops, as in zstrata's lib/simd.zig
//! (which cannot be imported next to zstrata's Vulkan layer: Zig allows a
//! file in only one module). Zig 0.17 leaves plain float loops scalar, so the
//! loops that matter use `@Vector`.

const std = @import("std");
const builtin = @import("builtin");

/// What `std.simd` suggests for the build's CPU (16 floats with AVX-512, 8
/// with AVX2), or 4.
pub fn width(comptime T: type) comptime_int {
    return std.simd.suggestVectorLength(T) orelse 4;
}

/// Without an FMA instruction, `@mulAdd` is a library call per value
/// (measured 20-35x slower than a separate multiply and add).
pub const fused_is_an_instruction = builtin.cpu.has(.x86, .fma) or builtin.cpu.arch.isAARCH64();

pub inline fn mulAdd(comptime T: type, a: T, b: T, c: T) T {
    return if (fused_is_an_instruction) @mulAdd(T, a, b, c) else a * b + c;
}
