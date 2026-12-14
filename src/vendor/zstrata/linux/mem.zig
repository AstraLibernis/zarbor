// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The Linux half of `mem.zig`: memory on a 2 MiB boundary, advised to use (or not use) 2 MiB
//! pages. Called only through `mem.zig`.

const std = @import("std");
const linux = std.os.linux;
const page = std.heap.page_size_min;
const huge_page = 2 << 20;

/// `bytes` (rounded up to a page) of fresh memory starting on a 2 MiB boundary, advised for
/// huge pages when `huge`, against them otherwise. Free with `unmap(ptr, bytes)`.
pub fn mapHuge(bytes: usize, huge: bool) error{OutOfMemory}![*]align(page) u8 {
    const len = std.mem.alignForward(usize, bytes, page);
    // Over-map by one huge page, then give back what lies before the first 2 MiB boundary and
    // after the end, so `freeBig` can unmap exactly [ptr, ptr + len).
    const span = len + huge_page;
    const r = linux.mmap(null, span, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (linux.errno(r) != .SUCCESS) return error.OutOfMemory;
    const base = std.mem.alignForward(usize, r, huge_page);
    if (base > r) _ = linux.munmap(@ptrFromInt(r), base - r);
    if (base + len < r + span) _ = linux.munmap(@ptrFromInt(base + len), r + span - (base + len));
    const ptr: [*]align(page) u8 = @ptrFromInt(base);
    // Advice only: if the kernel refuses, the memory still works, on its default pages.
    _ = linux.madvise(ptr, len, if (huge) linux.MADV.HUGEPAGE else linux.MADV.NOHUGEPAGE);
    return ptr;
}

pub fn unmap(ptr: [*]align(page) u8, bytes: usize) void {
    _ = linux.munmap(ptr, std.mem.alignForward(usize, bytes, page));
}
