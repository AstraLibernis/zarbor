// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The Windows half of `host.zig`: QueryPerformanceCounter, SetThreadAffinityMask, Sleep,
//! GetLogicalProcessorInformationEx. Called only through `host.zig`, which documents each function.

const std = @import("std");
const log = @import("../log.zig");
const windows = std.os.windows;

/// QueryPerformanceCounter, whose tick is reported by QueryPerformanceFrequency (so its
/// resolution can be coarser than 1 ns).
pub fn nowNs() u64 {
    var ticks: i64 = 0;
    _ = windows.ntdll.RtlQueryPerformanceCounter(&ticks);
    // QPC is documented never to go negative; clamp rather than trust a cast.
    return cpuDomainNs(@intCast(@max(ticks, 0)));
}

/// QPC ticks to ns: ticks * 1e9 / freq; u128 so the product cannot overflow, and the result
/// fits u64 for ~584 years of uptime.
pub fn cpuDomainNs(raw: u64) u64 {
    const t: u128 = raw;
    return @truncate(t * std.time.ns_per_s / qpcFrequency());
}

/// QueryThreadCycleTime (cycles the thread actually ran, counted at the TSC rate) converted with
/// a rate calibrated once against QPC. GetThreadTimes would be simpler but is charged in whole
/// scheduler ticks (15.6 ms), far too coarse for a 50 us poll.
pub fn threadCpuNs() u64 {
    var cycles: u64 = 0;
    if (win.QueryThreadCycleTime(windows.GetCurrentThread(), &cycles) == 0) return 0;
    return @trunc(@as(f64, @floatFromInt(cycles)) * nsPerCycle());
}

/// ns per cycle of QueryThreadCycleTime: spin ~10 ms of QPC time and count this thread's cycles
/// (a busy thread runs all of it). Read once; the TSC rate is fixed.
var ns_per_cycle = std.atomic.Value(u64).init(0); // f64 bits; 0 = not yet measured
fn nsPerCycle() f64 {
    const cached = ns_per_cycle.load(.monotonic);
    if (cached != 0) return @bitCast(cached);
    const h = windows.GetCurrentThread();
    var c0: u64 = 0;
    var c1: u64 = 0;
    _ = win.QueryThreadCycleTime(h, &c0);
    const t0 = nowNs();
    while (nowNs() - t0 < 10 * std.time.ns_per_ms) std.atomic.spinLoopHint();
    const t1 = nowNs();
    _ = win.QueryThreadCycleTime(h, &c1);
    // A preempted spin counts fewer cycles and slightly overstates ns/cycle; 10 ms on an idle
    // core keeps that small. Guard the divide: no cycles counted means no usable rate.
    const r: f64 = if (c1 > c0) @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(c1 - c0)) else 0;
    if (r > 0) ns_per_cycle.store(@bitCast(r), .monotonic);
    return r;
}

/// QueryPerformanceFrequency, read once; it is fixed at boot.
var qpc_freq = std.atomic.Value(u64).init(0);
fn qpcFrequency() u64 {
    const cached = qpc_freq.load(.monotonic);
    if (cached != 0) return cached;
    var f: i64 = 0;
    _ = windows.ntdll.RtlQueryPerformanceFrequency(&f);
    const freq: u64 = if (f > 0) @intCast(f) else std.time.ns_per_s; // documented never to fail since XP
    qpc_freq.store(freq, .monotonic);
    return freq;
}

pub fn pin(cpu: u32) void {
    if (cpu >= @bitSizeOf(usize)) return log.note("could not pin to cpu {d}: past one processor group\n", .{cpu});
    const mask = @as(usize, 1) << @intCast(cpu);
    if (win.SetThreadAffinityMask(windows.GetCurrentThread(), mask) == 0)
        log.note("could not pin to cpu {d}: SetThreadAffinityMask failed\n", .{cpu});
}

pub fn pinQuiet(cpu: u32) usize {
    if (cpu >= @bitSizeOf(usize)) return 0;
    return win.SetThreadAffinityMask(windows.GetCurrentThread(), @as(usize, 1) << @intCast(cpu));
}

pub fn unpin(old: usize) void {
    if (old != 0) _ = win.SetThreadAffinityMask(windows.GetCurrentThread(), old);
}

/// Rounds up to the timer tick (often 15.6 ms).
pub fn sleepMs(ms: u32) void {
    win.Sleep(ms);
}

/// One `RelationProcessorCore` record per core from GetLogicalProcessorInformationEx; its
/// group-0 affinity mask lists the core's logical CPUs (lowest first, then its SMT partners).
pub fn topology(io: std.Io, firsts: *[64]u32, nf: *u32, seconds: *[64]u32, ns: *u32) bool {
    _ = io;
    var buf: [16 * 1024]u8 align(8) = undefined;
    var len: u32 = buf.len;
    if (win.GetLogicalProcessorInformationEx(win.relation_processor_core, &buf, &len) == 0) return false;
    // Record: Relationship u32, Size u32, then PROCESSOR_RELATIONSHIP { Flags u8,
    // EfficiencyClass u8, Reserved [20]u8, GroupCount u16, GroupMask [GroupCount]GROUP_AFFINITY }
    // where GROUP_AFFINITY is { Mask KAFFINITY, Group u16, Reserved [3]u16 } at 8-byte alignment.
    var off: usize = 0;
    while (off + 48 <= len) {
        const size = std.mem.readInt(u32, buf[off + 4 ..][0..4], .little);
        if (size < 48 or off + size > len) return false;
        const rel = std.mem.readInt(u32, buf[off..][0..4], .little);
        const group_count = std.mem.readInt(u16, buf[off + 30 ..][0..2], .little);
        if (rel == win.relation_processor_core and group_count >= 1) {
            const mask = std.mem.readInt(u64, buf[off + 32 ..][0..8], .little);
            const group = std.mem.readInt(u16, buf[off + 40 ..][0..2], .little);
            if (group == 0) {
                var m = mask;
                var first = true;
                while (m != 0) : (m &= m - 1) {
                    const c: u32 = @ctz(m);
                    if (first) {
                        firsts[nf.*] = c;
                        nf.* += 1;
                    } else {
                        seconds[ns.*] = c;
                        ns.* += 1;
                    }
                    first = false;
                }
            }
        }
        off += size;
    }
    return nf.* != 0;
}

/// Opt out of execution-speed throttling (EcoQoS) and of timer requests being ignored, the
/// "HighQoS" setting of SetProcessInformation. Needs no privilege.
pub fn noThrottling() bool {
    var state: win.PowerThrottlingState = .{
        .version = win.power_throttling_current_version,
        .control_mask = win.power_throttling_execution_speed | win.power_throttling_ignore_timer_resolution,
        .state_mask = 0, // 0 = off for every mechanism named in control_mask
    };
    return win.SetProcessInformation(windows.GetCurrentProcess(), win.process_power_throttling, &state, @sizeOf(win.PowerThrottlingState)) != 0;
}

/// PageFaultCount from K32GetProcessMemoryInfo.
pub fn pageFaults() ?u64 {
    var c: win.ProcessMemoryCounters = undefined;
    c.cb = @sizeOf(win.ProcessMemoryCounters);
    if (win.K32GetProcessMemoryInfo(windows.GetCurrentProcess(), &c, c.cb) == 0) return null;
    return c.page_fault_count;
}

const win = struct {
    const ProcessMemoryCounters = extern struct {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged_pool: usize,
        quota_paged_pool: usize,
        quota_peak_non_paged_pool: usize,
        quota_non_paged_pool: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    };
    extern "kernel32" fn K32GetProcessMemoryInfo(process: windows.HANDLE, counters: *ProcessMemoryCounters, size: u32) callconv(.winapi) c_int;
    const relation_processor_core: u32 = 0;
    const process_power_throttling: c_int = 4; // PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
    const power_throttling_current_version: u32 = 1;
    const power_throttling_execution_speed: u32 = 0x1;
    const power_throttling_ignore_timer_resolution: u32 = 0x4;
    const PowerThrottlingState = extern struct { version: u32, control_mask: u32, state_mask: u32 };
    extern "kernel32" fn SetProcessInformation(process: windows.HANDLE, class: c_int, info: *anyopaque, size: u32) callconv(.winapi) c_int;
    extern "kernel32" fn SetThreadAffinityMask(thread: windows.HANDLE, mask: usize) callconv(.winapi) usize;
    extern "kernel32" fn Sleep(ms: u32) callconv(.winapi) void;
    extern "kernel32" fn QueryThreadCycleTime(thread: windows.HANDLE, cycles: *u64) callconv(.winapi) c_int;
    extern "kernel32" fn GetLogicalProcessorInformationEx(relationship: u32, buffer: ?*anyopaque, length: *u32) callconv(.winapi) c_int;
};
