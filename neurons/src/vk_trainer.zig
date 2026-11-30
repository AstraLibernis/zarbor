// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The Vulkan backend: training that stays on the card. Parameters, Adam
//! moments, the data, activations and gradients all live in video memory; a
//! training call records many steps into one command buffer and submits it,
//! so the host is not involved between steps (zstrata playbook rules 1 and
//! 4). Each step is: forward per layer, loss and output deltas, then per
//! layer from the top the weight gradient and the deltas below, then Adam.
//! Every sum runs in a fixed order, so results repeat exactly run to run.
//!
//! Submits are sized by measured time (about 50 ms each), far below the
//! ~2 s at which the driver resets the device.
//!
//! Dense layers use nn_forward / nn_grad_w / nn_delta; conv layers
//! ("blocks") nn_conv_forward / nn_conv_grad_w + nn_conv_grad_sum (a tiled
//! product in shared memory, its sum over the batch cut into slices that
//! are added in a fixed order, see `GradTiling`) / nn_conv_delta, with each
//! layer's geometry in the `convs` buffer; flat boards and volumes, any
//! window and mask, and hubs (nn_conv_hub_mean before the layer's forward,
//! nn_conv_hub_grad before its deltas; the hub's average and gradient sit in
//! extra slots at the end of each acts / deltas row, `cardWidth`). Only
//! locally connected blocks stay off the card. `evalLoss` scores the `setEvalData` rows
//! with forward and loss only, in a batch of its own, so only one loss per
//! row comes back.

const std = @import("std");
const Allocator = std.mem.Allocator;
const vulkan = @import("vulkan.zig");
const gpu = vulkan.gpu;
const vk = gpu.vk;
const spec_mod = @import("spec.zig");
const Spec = spec_mod.Spec;

const spv = struct {
    const forward align(4) = @embedFile("nn_forward.spv").*;
    const loss align(4) = @embedFile("nn_loss.spv").*;
    const grad_w align(4) = @embedFile("nn_grad_w.spv").*;
    const delta align(4) = @embedFile("nn_delta.spv").*;
    const adam align(4) = @embedFile("nn_adam.spv").*;
    const conv_forward align(4) = @embedFile("nn_conv_forward.spv").*;
    const conv_grad_w align(4) = @embedFile("nn_conv_grad_w.spv").*;
    const conv_grad_sum align(4) = @embedFile("nn_conv_grad_sum.spv").*;
    const conv_delta align(4) = @embedFile("nn_conv_delta.spv").*;
    const conv_forward_narrow align(4) = @embedFile("nn_conv_forward_narrow.spv").*;
    const conv_delta_narrow align(4) = @embedFile("nn_conv_delta_narrow.spv").*;
    const conv_hub_mean align(4) = @embedFile("nn_conv_hub_mean.spv").*;
    const conv_hub_grad align(4) = @embedFile("nn_conv_hub_grad.spv").*;
};

/// Mirrors `Push` in shaders/nn_common.glsl.
const Push = extern struct {
    P: u32,
    PC: u32,
    B: u32,
    N: u32,
    INPUTS: u32,
    OUTPUTS: u32,
    TW: u32,
    row0: u32 = 0,
    w_off: u32 = 0,
    b_off: u32 = 0,
    n_in: u32 = 0,
    width: u32 = 0,
    act: u32 = 0,
    in_off: u32 = no_in,
    out_off: u32 = 0,
    below_act: u32 = 0,
    loss_kind: u32,
    n_groups: u32,
    c1: f32 = 0,
    c2: f32 = 0,
    beta1: f32,
    beta2: f32,
    eps: f32,
    inv_b: f32 = 0,
    method: u32,
    momentum: f32,
    weight_decay: f32,
    drop_below: u32 = 0,
    drop_scale: f32 = 1,
    drop_seed: u32 = 0,
    drop_step: u32 = 0,
    /// The layer's index: conv kernels read its geometry from `convs`.
    layer: u32 = 0,
};
const no_in: u32 = 0xFFFF_FFFF;

comptime {
    // The smallest push-constant space Vulkan guarantees.
    std.debug.assert(@sizeOf(Push) <= 128);
}

/// The binding of each buffer is its index. `part`: the conv gradient's
/// partial sums per slice (nn_conv_grad_w).
const Buf = enum(u8) { params, m, v, grad, x, y, acts, deltas, loss, lr, groups, convs, part };

/// u32 values per layer in the `convs` buffer (shaders/nn_common.glsl ConvInfo).
const conv_info_len = 16;

/// An acts / deltas row on the card: every layer's units, then one slot
/// per input channel of each hub layer (its average in acts, its gradient
/// in deltas; shaders/nn_common.glsl).
fn cardWidth(s: Spec) usize {
    return s.totalWidth() + hubSlots(s, s.layers.len);
}

/// Hub slots of the layers before `l`.
fn hubSlots(s: Spec, l: usize) usize {
    var n: usize = 0;
    for (s.layers[0..l], 0..) |layer, k| if (layer.conv) |cv| if (cv.hub) {
        n += s.gridIn(k).c;
    };
    return n;
}

/// Conv layers with at least this many out channels run forward in tiles,
/// and with at least this many input channels the deltas below in tiles
/// (nn_conv_forward, nn_conv_delta); narrower ones one output per invocation
/// (*_narrow), as a 32-wide channel tile would sit mostly idle.
/// The gradient is tiled for every layer (it won on narrow ones too).
/// Measured with `blockspeed profile` (docs/PLAN.md).
const wide_channels = 16;

/// How the conv gradient is cut into tiles and slices: `gradTiling` in
/// shaders/nn_common.glsl, which computes the same from the layer's
/// geometry and the batch (the push block has no room left).
const GradTiling = struct {
    /// Columns: a weight row per channel (Conv.row), plus the bias.
    cols: u32,
    tiles_m: u32,
    tiles_n: u32,
    /// Slices of the sum over (row, cell), each kept apart, then added in order.
    slices: u32,

    const tile = 32; // GT
    const step_q = 32; // GQ
    const target = 1024; // G_TARGET
    const min_steps = 2; // G_MIN_STEPS
    const part_max = 524288; // G_PART_MAX

    fn of(cells: u32, row: u32, cout: u32, batch: u32) GradTiling {
        const cols = row + 1;
        const tiles_m = (cout + tile - 1) / tile;
        const tiles_n = (cols + tile - 1) / tile;
        const chunks = (batch * cells + step_q - 1) / step_q;
        var s = @min((target + tiles_m * tiles_n - 1) / (tiles_m * tiles_n), (chunks + min_steps - 1) / min_steps);
        s = @min(s, @max(1, part_max / (cout * cols)));
        s = @max(s, 1);
        const per = (chunks + s - 1) / s;
        return .{ .cols = cols, .tiles_m = tiles_m, .tiles_n = tiles_n, .slices = (chunks + per - 1) / per };
    }

    fn ofLayer(s: Spec, l: usize, batch: u32) ?GradTiling {
        const cv = s.layers[l].conv orelse return null;
        const g = s.gridIn(l);
        return of(g.cells(), cv.row(g.c), cv.channels, batch);
    }

    /// Floats of partial sums per network.
    fn partLen(t: GradTiling, cout: u32) usize {
        return @as(usize, t.slices) * cout * t.cols;
    }
};

/// Conv geometry of every layer, `conv_info_len` per layer (zeros for dense
/// ones). Caller frees.
fn convTable(gpa: Allocator, s: Spec) ![]u32 {
    const table = try gpa.alloc(u32, s.layers.len * conv_info_len);
    @memset(table, 0);
    for (s.layers, 0..) |layer, l| {
        const cv = layer.conv orelse continue;
        const g = s.gridIn(l);
        const m = cv.mask orelse 0;
        const hub_off: u32 = @intCast(s.totalWidth() + hubSlots(s, l));
        table[l * conv_info_len ..][0..conv_info_len].* = .{
            g.h,                         g.w,                   g.c,                   cv.channels, cv.k, @truncate(m), @truncate(m >> 32), @intFromBool(cv.mask != null),
            g.d,                         cv.kd,                 @truncate(m >> 64),    @truncate(m >> 96), @intFromBool(cv.hub), hub_off, 0, 0,
        };
    }
    return table;
}
const n_bufs = std.enums.values(Buf).len;

/// Target time per submit.
const submit_ns: u64 = 50 * std.time.ns_per_ms;

/// Scoring chunks (forward + loss of one batch) per submit in `evalLoss`.
const eval_chunks_per_submit = 256;

/// Activation memory for one scoring chunk (acts and deltas each).
const eval_bytes: usize = 64 << 20;

pub const Trainer = struct {
    gpa: Allocator,
    io: std.Io,
    dev: *vulkan.Device,
    spec: Spec,
    pop: usize,
    pc: usize,
    adam_cfg: spec_mod.Adam,
    seed: u64,
    t: u32 = 0,
    rows: usize = 0,
    batch: usize = 0,
    bufs: [n_bufs]gpu.Buffer,
    pipes: [n_pipes]gpu.ComputePipeline,
    /// Steps per submit, adjusted after every submit toward `submit_ns`.
    steps_per_submit: usize = 4,
    /// Host-visible copy of the last step's per-row losses, filled by the
    /// last submit of every `train` call. Kept across calls: allocating it
    /// and reading it back in a submit of its own cost every call a fixed
    /// overhead that dominated short calls (found by zneuro place, N4).
    loss_stage: ?gpu.Buffer = null,
    /// What `evalLoss` uses: the rows it scores (x, y, from `setEvalData`)
    /// and its own acts, deltas and loss for `eval_batch` rows.
    eval_bufs: [5]?gpu.Buffer = @splat(null),
    eval_rows: usize = 0,
    eval_batch: usize = 0,
    /// Upper bound on `eval_batch` (tests lower it to make chunks wrap).
    eval_batch_max: usize = 1 << 20,

    /// While `profileStep` records: a GPU timestamp before and after every
    /// dispatch, and which kernel ran.
    prof: ?struct { ts: gpu.Timestamps, kinds: []P, n: u32 = 0 } = null,

    const P = enum(u8) { forward, loss, grad_w, delta, adam, conv_forward, conv_grad_w, conv_grad_sum, conv_delta, conv_forward_narrow, conv_delta_narrow, conv_hub_mean, conv_hub_grad };
    const n_pipes = std.enums.values(P).len;
    /// The kernels `profileStep` times, by index.
    pub const Kernel = P;
    pub const kernel_count = n_pipes;

    /// Whether the card can train `s`: not unshared (locally connected)
    /// conv layers, which only the reference and the CPU have. Volumes,
    /// solid windows, any mask and hubs run here (docs/PLAN.md D3).
    pub fn supports(s: Spec) bool {
        for (s.layers) |l| if (l.conv) |cv| if (!cv.shared) return false;
        return true;
    }

    /// Network p starts from `spec.initParams(seed + p)` and learns at
    /// `lr[p]`. `dev` is borrowed and must outlive the trainer.
    pub fn init(gpa: Allocator, io: std.Io, dev: *vulkan.Device, s: Spec, lr: []const f32, seed: u64, cfg: spec_mod.Adam) !Trainer {
        try s.validate();
        if (!supports(s)) return error.NotOnCard;
        try cfg.check();
        const ctx = &dev.ctx;
        const pc = s.paramCount();
        const pop = lr.len;
        var t: Trainer = .{ .gpa = gpa, .io = io, .dev = dev, .spec = s, .pop = pop, .pc = pc, .adam_cfg = cfg, .seed = seed, .bufs = undefined, .pipes = undefined };

        var made: usize = 0;
        errdefer for (t.bufs[0..made]) |*b| b.deinit(ctx);
        const groups_len = switch (s.loss) {
            .mse => 1,
            .softmax_groups => |g| 2 * g.len,
        };
        for (0..n_bufs) |i| {
            const bytes: usize = switch (@as(Buf, @fromBackingInt(@as(u8, @intCast(i))))) {
                .params, .m, .v, .grad => pop * pc * 4,
                .lr => pop * 4,
                .groups => groups_len * 4,
                .convs => s.layers.len * conv_info_len * 4,
                // Sized when data and batch arrive.
                .x, .y, .acts, .deltas, .loss, .part => 4,
            };
            t.bufs[i] = try gpu.Buffer.init(ctx, bytes, vulkan.storage, vulkan.device_local, .{});
            made += 1;
        }

        var piped: usize = 0;
        errdefer for (t.pipes[0..piped]) |*p| p.deinit(ctx);
        const codes = [n_pipes][]align(4) const u8{ &spv.forward, &spv.loss, &spv.grad_w, &spv.delta, &spv.adam, &spv.conv_forward, &spv.conv_grad_w, &spv.conv_grad_sum, &spv.conv_delta, &spv.conv_forward_narrow, &spv.conv_delta_narrow, &spv.conv_hub_mean, &spv.conv_hub_grad };
        for (codes, 0..) |code, i| {
            t.pipes[i] = try gpu.ComputePipeline.init(ctx, code, n_bufs, @sizeOf(Push));
            piped += 1;
        }
        t.bindAll();

        // Starting parameters (zero moments), learning rates, softmax groups.
        const host = try gpa.alloc(f32, pop * pc);
        defer gpa.free(host);
        for (0..pop) |p| spec_mod.initParams(s, seed + p, host[p * pc ..][0..pc]);
        try t.upload(.params, std.mem.sliceAsBytes(host));
        @memset(host, 0);
        try t.upload(.m, std.mem.sliceAsBytes(host));
        try t.upload(.v, std.mem.sliceAsBytes(host));
        try t.upload(.lr, std.mem.sliceAsBytes(lr));
        const table = try convTable(gpa, s);
        defer gpa.free(table);
        try t.upload(.convs, std.mem.sliceAsBytes(table));
        switch (s.loss) {
            .mse => {},
            .softmax_groups => |groups| {
                const g = try gpa.alloc(u32, 2 * groups.len);
                defer gpa.free(g);
                for (groups, 0..) |grp, i| {
                    g[2 * i] = grp.start;
                    g[2 * i + 1] = grp.len;
                }
                try t.upload(.groups, std.mem.sliceAsBytes(g));
            },
        }
        return t;
    }

    pub fn deinit(t: *Trainer) void {
        const ctx = &t.dev.ctx;
        for (&t.pipes) |*p| p.deinit(ctx);
        for (&t.bufs) |*b| b.deinit(ctx);
        if (t.loss_stage) |*b| b.deinit(ctx);
        for (&t.eval_bufs) |*slot| if (slot.*) |*b| b.deinit(ctx);
        t.* = undefined;
    }

    fn bindAll(t: *Trainer) void {
        var handles: [n_bufs]vk.Buffer = undefined;
        for (t.bufs, &handles) |b, *h| h.* = b.handle;
        for (&t.pipes) |*p| p.bindBuffers(&t.dev.ctx, &handles);
    }

    fn upload(t: *Trainer, which: Buf, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        try gpu.uploadOnce(&t.dev.ctx, &t.dev.cmds, t.bufs[@backingInt(which)].handle, bytes);
    }

    /// Replaces a buffer with one of `bytes` and rebinds every pipeline.
    fn resize(t: *Trainer, which: Buf, bytes: usize) !void {
        const ctx = &t.dev.ctx;
        const fresh = try gpu.Buffer.init(ctx, @max(bytes, 4), vulkan.storage, vulkan.device_local, .{});
        t.bufs[@backingInt(which)].deinit(ctx);
        t.bufs[@backingInt(which)] = fresh;
        t.bindAll();
    }

    /// Copies the data to the card, where it stays. The caller's slices are
    /// not kept.
    pub fn setData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        std.debug.assert(rows > 0 and x.len == rows * t.spec.inputs and y.len == rows * t.spec.outputs());
        // No rows until both uploads are done (a failed one leaves none).
        t.rows = 0;
        try t.resize(.x, x.len * 4);
        try t.resize(.y, y.len * 4);
        try t.upload(.x, std.mem.sliceAsBytes(x));
        try t.upload(.y, std.mem.sliceAsBytes(y));
        t.rows = rows;
    }

    /// The most rows one dispatch may cover: the batch is a dispatch's y
    /// (forward, delta), and the card caps workgroups in y (65,535 on RADV).
    fn maxRows(t: *const Trainer) usize {
        return t.dev.ctx.props.limits.max_compute_work_group_count[1];
    }

    fn sizeFor(t: *Trainer, batch: usize) !void {
        if (batch == t.batch) return;
        if (batch > t.maxRows()) return error.BatchTooLarge;
        // Not sized for any batch until every buffer below is: a failure
        // part way must not leave the old batch looking valid.
        t.batch = 0;
        const tw = cardWidth(t.spec);
        try t.resize(.acts, t.pop * batch * tw * 4);
        try t.resize(.deltas, t.pop * batch * tw * 4);
        try t.resize(.loss, t.pop * batch * 4);
        var part: usize = 0;
        for (t.spec.layers, 0..) |layer, l| {
            const g = GradTiling.ofLayer(t.spec, l, @intCast(batch)) orelse continue;
            part = @max(part, g.partLen(layer.conv.?.channels));
        }
        try t.resize(.part, t.pop * part * 4);
        const ctx = &t.dev.ctx;
        const stage = try gpu.Buffer.init(ctx, t.pop * batch * 4, .{ .transfer_dst = true }, vulkan.host_seq, .{ .host_cached = true });
        if (t.loss_stage) |*old| old.deinit(ctx);
        t.loss_stage = stage;
        t.batch = batch;
    }

    fn basePush(t: *const Trainer) Push {
        const s = t.spec;
        return .{
            .P = @intCast(t.pop),
            .PC = @intCast(t.pc),
            .B = @intCast(t.batch),
            .N = @intCast(t.rows),
            .INPUTS = s.inputs,
            .OUTPUTS = s.outputs(),
            .TW = @intCast(cardWidth(s)),
            .loss_kind = if (s.loss == .mse) 0 else 1,
            .n_groups = switch (s.loss) {
                .mse => 0,
                .softmax_groups => |g| @intCast(g.len),
            },
            .beta1 = t.adam_cfg.beta1,
            .beta2 = t.adam_cfg.beta2,
            .eps = t.adam_cfg.eps,
            .method = @backingInt(t.adam_cfg.method),
            .momentum = t.adam_cfg.momentum,
            .weight_decay = t.adam_cfg.weight_decay,
            .inv_b = 1 / @as(f32, @floatFromInt(t.batch)),
        };
    }

    fn dispatch(t: *Trainer, which: P, push: *const Push, groups: [3]u32) void {
        const ctx = &t.dev.ctx;
        const cmd = t.dev.cmds.cmd;
        if (t.prof) |*pr| {
            std.debug.assert(pr.n < pr.kinds.len);
            pr.kinds[pr.n] = which;
            pr.ts.write(ctx, cmd, 2 * pr.n);
            t.pipes[@backingInt(which)].dispatch(ctx, cmd, push, groups);
            pr.ts.write(ctx, cmd, 2 * pr.n + 1);
            pr.n += 1;
            return;
        }
        t.pipes[@backingInt(which)].dispatch(ctx, cmd, push, groups);
    }

    /// GPU time per step of each kernel (ns, indexed by `Kernel`), the mean
    /// over `steps` training steps of `batch` rows recorded in one submit.
    /// The steps are real: parameters move as in `train`.
    pub fn profileStep(t: *Trainer, steps: usize, batch: usize) ![n_pipes]f64 {
        std.debug.assert(t.rows > 0 and steps > 0 and t.prof == null);
        try t.sizeFor(batch);
        const ctx = &t.dev.ctx;
        // Forward, delta and grad (two for blocks) per layer, loss, Adam.
        // Two hub kernels as well, per layer.
        const per_step = 6 * t.spec.layers.len + 2; // at most
        const kinds = try t.gpa.alloc(P, per_step * steps);
        defer t.gpa.free(kinds);
        var ts = try gpu.Timestamps.init(ctx, @intCast(2 * kinds.len));
        defer ts.deinit(ctx);
        t.prof = .{ .ts = ts, .kinds = kinds };
        defer t.prof = null;
        try t.dev.cmds.begin(ctx);
        ts.reset(ctx, t.dev.cmds.cmd);
        for (0..steps) |_| t.recordStep();
        try t.dev.cmds.submitAndWait(ctx);
        var out: [n_pipes]f64 = @splat(0);
        const pr = &t.prof.?;
        for (pr.kinds[0..pr.n], 0..) |k, i| {
            out[@backingInt(k)] += try ts.elapsedNs(ctx, @intCast(2 * i), @intCast(2 * i + 1));
        }
        for (&out) |*o| o.* /= @floatFromInt(steps);
        return out;
    }

    fn barrier(t: *Trainer) void {
        gpu.barrier(&t.dev.ctx, t.dev.cmds.cmd, .{ .compute_shader = true }, .{ .shader_storage_write = true }, .{ .compute_shader = true }, .{ .shader_storage_read = true, .shader_storage_write = true });
    }

    /// Where layer l's output sits in an acts row.
    fn start(s: Spec, l: usize) u32 {
        var at: u32 = 0;
        for (s.layers[0..l]) |layer| at += layer.width;
        return at;
    }

    /// Forward through every layer, then the loss of each row (and the last
    /// layer's deltas) into `loss`. `drop_threshold` masks hidden layers
    /// (0: none). Leaves `push` describing the last layer.
    fn recordForwardLoss(t: *Trainer, push: *Push, drop_threshold: u32) void {
        const s = t.spec;
        const b: u32 = push.B;
        const p: u32 = @intCast(t.pop);
        for (s.layers, 0..) |layer, l| {
            push.w_off = @intCast(s.weightOffset(l));
            push.b_off = @intCast(s.biasOffset(l));
            push.n_in = s.fanIn(l);
            push.width = layer.width;
            push.act = @backingInt(layer.act);
            push.in_off = if (l == 0) no_in else start(s, l - 1);
            push.out_off = start(s, l);
            push.drop_below = if (l + 1 < s.layers.len) drop_threshold else 0;
            push.layer = @intCast(l);
            if (layer.conv) |cv| {
                if (cv.hub) {
                    // The average of every cell, into the row's hub slots.
                    t.dispatch(.conv_hub_mean, push, .{ ceil64(s.gridIn(l).c), b, p });
                    t.barrier();
                }
                if (cv.channels >= wide_channels) {
                    // Tiles of (row, cell) by channel (nn_conv_forward.comp).
                    const q = b * s.gridIn(l).cells();
                    t.dispatch(.conv_forward, push, .{ ceilTo(q, GradTiling.tile), ceilTo(cv.channels, GradTiling.tile), p });
                } else t.dispatch(.conv_forward_narrow, push, .{ ceil64(layer.width), b, p });
            } else t.dispatch(.forward, push, .{ ceil64(layer.width), b, p });
            t.barrier();
        }
        // One wave per row (nn_loss.comp).
        t.dispatch(.loss, push, .{ b, p, 1 });
        t.barrier();
    }

    /// Copies the rows that `evalLoss` scores to the card (kept until the
    /// next call). The caller's slices are not kept.
    pub fn setEvalData(t: *Trainer, x: []const f32, y: []const f32, rows: usize) !void {
        std.debug.assert(rows > 0 and x.len == rows * t.spec.inputs and y.len == rows * t.spec.outputs());
        const ctx = &t.dev.ctx;
        // Nothing to score until the uploads are done; the scoring buffers
        // are kept when the batch stays the same.
        const prev_batch = t.eval_batch;
        t.eval_rows = 0;
        t.eval_batch = 0;
        for ([_][]const f32{ x, y }, t.eval_bufs[0..2]) |src, *slot| {
            const fresh = try gpu.Buffer.init(ctx, src.len * 4, vulkan.storage, vulkan.device_local, .{});
            if (slot.*) |*old| old.deinit(ctx);
            slot.* = fresh;
            try gpu.uploadOnce(ctx, &t.dev.cmds, fresh.handle, std.mem.sliceAsBytes(src));
        }
        t.eval_rows = rows;
        // The scoring batch: as many rows as fit `eval_bytes` of
        // activations (scoring needs no gradients, so a far bigger batch
        // than training's; at batch 8 scoring took 2,250 tiny chunks).
        const per_row = t.pop * cardWidth(t.spec) * 4;
        // Also under the card's dispatch limit: past 65,535 rows a chunk's
        // rows went unscored and the loss came out wrong.
        const e = std.math.clamp(eval_bytes / per_row, 1, @min(rows, t.eval_batch_max, t.maxRows()));
        if (e != prev_batch or t.eval_bufs[2] == null) {
            const sizes = [_]usize{ e * per_row, e * per_row, t.pop * e * 4 };
            for (sizes, t.eval_bufs[2..]) |bytes, *slot| {
                const fresh = try gpu.Buffer.init(ctx, @max(bytes, 4), vulkan.storage, vulkan.device_local, .{});
                if (slot.*) |*old| old.deinit(ctx);
                slot.* = fresh;
            }
        }
        t.eval_batch = e;
    }

    /// Each network's mean loss over the rows of `setEvalData` (no dropout,
    /// parameters unchanged), into `out` (length P). Scores on the card in
    /// chunks of `eval_batch` rows, so nothing leaves the card but one loss
    /// per row.
    pub fn evalLoss(t: *Trainer, out: []f32) !void {
        std.debug.assert(out.len == t.pop and t.eval_rows > 0);
        const rows = t.eval_rows;
        const b = t.eval_batch;
        const chunks = (rows + b - 1) / b;
        const ctx = &t.dev.ctx;
        const per_chunk = t.pop * b;
        var stage = try gpu.Buffer.init(ctx, chunks * per_chunk * 4, .{ .transfer_dst = true }, vulkan.host_seq, .{ .host_cached = true });
        defer stage.deinit(ctx);

        // Point the kernels at the scoring rows and the scoring batch's
        // own activations while recording (training's stay as they are).
        const swapped = [_]Buf{ .x, .y, .acts, .deltas, .loss };
        for (swapped, &t.eval_bufs) |which, *slot| std.mem.swap(gpu.Buffer, &t.bufs[@backingInt(which)], &slot.*.?);
        t.bindAll();
        defer {
            for (swapped, &t.eval_bufs) |which, *slot| std.mem.swap(gpu.Buffer, &t.bufs[@backingInt(which)], &slot.*.?);
            t.bindAll();
        }
        var push = t.basePush();
        push.B = @intCast(b);
        push.N = @intCast(rows);
        const cmd = t.dev.cmds.cmd;
        // Submits of at most `eval_chunks_per_submit` chunks (well under the
        // driver's reset time).
        var c: usize = 0;
        while (c < chunks) {
            const end = @min(chunks, c + eval_chunks_per_submit);
            try t.dev.cmds.begin(ctx);
            while (c < end) : (c += 1) {
                push.row0 = @intCast(c * b);
                t.recordForwardLoss(&push, 0);
                gpu.barrier(ctx, cmd, .{ .compute_shader = true }, .{ .shader_storage_write = true }, .{ .copy = true }, .{ .transfer_read = true });
                ctx.vkd.cmdCopyBuffer(cmd, t.bufs[@backingInt(Buf.loss)].handle, stage.handle, &.{.{ .src_offset = 0, .dst_offset = c * per_chunk * 4, .size = per_chunk * 4 }});
                // The next chunk's loss kernel overwrites the loss buffer.
                gpu.barrier(ctx, cmd, .{ .copy = true }, .{ .transfer_read = true }, .{ .compute_shader = true }, .{ .shader_storage_write = true });
            }
            gpu.barrier(ctx, cmd, .{ .copy = true }, .{ .transfer_write = true }, .{ .host = true }, .{ .host_read = true });
            try t.dev.cmds.submitAndWait(ctx);
        }
        const losses = stage.slice(f32)[0 .. chunks * per_chunk];
        for (out, 0..) |*o, p| {
            var sum: f64 = 0;
            for (0..chunks) |ci| {
                // The last chunk wraps past the end: count only real rows.
                const n = @min(b, rows - ci * b);
                for (losses[ci * per_chunk + p * b ..][0..n]) |v| sum += v;
            }
            o.* = @floatCast(sum / @as(f64, @floatFromInt(rows)));
        }
    }

    fn recordStep(t: *Trainer) void {
        const s = t.spec;
        var push = t.basePush();
        push.row0 = @intCast((@as(u64, t.t) * t.batch) % t.rows);
        const b: u32 = @intCast(t.batch);
        const p: u32 = @intCast(t.pop);
        // Network 0's mask; the shaders add p to the seed (spec.Drop.of).
        const drop: spec_mod.Drop = .of(t.adam_cfg, t.seed, 0, t.t);
        push.drop_scale = drop.scale;
        push.drop_seed = drop.seed;
        push.drop_step = drop.step;
        t.recordForwardLoss(&push, drop.threshold);

        var l = s.layers.len;
        while (l > 0) {
            l -= 1;
            const layer = s.layers[l];
            push.w_off = @intCast(s.weightOffset(l));
            push.b_off = @intCast(s.biasOffset(l));
            push.n_in = s.fanIn(l);
            push.width = layer.width;
            push.act = @backingInt(layer.act);
            push.in_off = if (l == 0) no_in else start(s, l - 1);
            push.out_off = start(s, l);
            push.layer = @intCast(l);
            if (GradTiling.ofLayer(s, l, b)) |g| {
                // Partial sums per tile and slice, then the slices in order.
                t.dispatch(.conv_grad_w, &push, .{ g.tiles_n * g.slices, g.tiles_m, p });
                t.barrier();
                t.dispatch(.conv_grad_sum, &push, .{ g.cols, layer.conv.?.channels, p });
            } else t.dispatch(.grad_w, &push, .{ ceil64(push.n_in + 1), layer.width, p });
            if (l > 0) {
                // The two touch different rows of `deltas` (grad_w reads this
                // layer's, delta writes the one below), but synchronisation is
                // per buffer, so order them.
                t.barrier();
                push.below_act = @backingInt(s.layers[l - 1].act);
                // The layer below is hidden, so it was masked.
                push.drop_below = drop.threshold;
                if (layer.conv) |cv| {
                    const g = s.gridIn(l);
                    if (cv.hub) {
                        // The hub's gradient per row, into the deltas row's hub slots.
                        t.dispatch(.conv_hub_grad, &push, .{ ceil64(g.c), b, p });
                        t.barrier();
                    }
                    // Wide inputs, and enough columns (window x COUT) to fill a tile.
                    if (g.c >= wide_channels and cv.window() * cv.channels >= wide_channels) {
                        // Tiles of (row, cell) by input channel (nn_conv_delta.comp).
                        t.dispatch(.conv_delta, &push, .{ ceilTo(b * g.cells(), GradTiling.tile), ceilTo(g.c, GradTiling.tile), p });
                    } else t.dispatch(.conv_delta_narrow, &push, .{ ceil64(push.n_in), b, p });
                } else t.dispatch(.delta, &push, .{ ceil64(push.n_in), b, p });
            }
            t.barrier();
        }

        t.t += 1;
        const tf: f32 = @floatFromInt(t.t);
        push.c1 = 1 / (1 - std.math.pow(f32, t.adam_cfg.beta1, tf));
        push.c2 = 1 / (1 - std.math.pow(f32, t.adam_cfg.beta2, tf));
        const total = t.pop * t.pc;
        const groups = (total + 63) / 64;
        const gx: u32 = @intCast(@min(groups, 32768));
        const gy: u32 = @intCast((groups + gx - 1) / gx);
        t.dispatch(.adam, &push, .{ gx, gy, 1 });
        t.barrier();
    }

    /// Runs `steps` Adam steps on batches of `batch` rows; the last step's
    /// mean batch loss per network goes to `last_loss` (length P).
    pub fn train(t: *Trainer, steps: usize, batch: usize, last_loss: []f32) !void {
        std.debug.assert(t.rows > 0 and batch > 0 and last_loss.len == t.pop);
        try t.sizeFor(batch);
        const ctx = &t.dev.ctx;
        const stage = &t.loss_stage.?;
        const loss_bytes = t.pop * batch * 4;
        var done: usize = 0;
        while (done < steps) {
            const k = @min(t.steps_per_submit, steps - done);
            const last = done + k == steps;
            const t0 = std.Io.Clock.awake.now(t.io);
            try t.dev.cmds.begin(ctx);
            for (0..k) |_| t.recordStep();
            if (last) {
                // The losses come back with the last submit, not in one more.
                const cmd = t.dev.cmds.cmd;
                gpu.barrier(ctx, cmd, .{ .compute_shader = true }, .{ .shader_storage_write = true }, .{ .copy = true }, .{ .transfer_read = true });
                ctx.vkd.cmdCopyBuffer(cmd, t.bufs[@backingInt(Buf.loss)].handle, stage.handle, &.{.{ .src_offset = 0, .dst_offset = 0, .size = loss_bytes }});
                gpu.barrier(ctx, cmd, .{ .copy = true }, .{ .transfer_write = true }, .{ .host = true }, .{ .host_read = true });
            }
            try t.dev.cmds.submitAndWait(ctx);
            const ns: u64 = @intCast(@max(t0.durationTo(std.Io.Clock.awake.now(t.io)).nanoseconds, 1));
            done += k;
            // Aim the next submit at `submit_ns`, growing at most 4x at a time.
            const per_step = @max(ns / k, 1);
            t.steps_per_submit = std.math.clamp(submit_ns / per_step, 1, @min(4 * k, 4096));
        }
        if (steps == 0) {
            @memset(last_loss, 0);
            return;
        }
        const losses = stage.slice(f32)[0 .. t.pop * batch];
        const inv = 1 / @as(f32, @floatFromInt(batch));
        for (last_loss, 0..) |*l, p| {
            var s: f32 = 0;
            for (losses[p * batch ..][0..batch]) |x| s += x;
            l.* = s * inv;
        }
    }

    /// Copies a whole buffer back into `out`.
    fn download(t: *Trainer, which: Buf, out: []u8) !void {
        const ctx = &t.dev.ctx;
        var stage = try gpu.Buffer.init(ctx, out.len, .{ .transfer_dst = true }, vulkan.host_seq, .{ .host_cached = true });
        defer stage.deinit(ctx);
        const cmd = t.dev.cmds.cmd;
        try t.dev.cmds.begin(ctx);
        ctx.vkd.cmdCopyBuffer(cmd, t.bufs[@backingInt(which)].handle, stage.handle, &.{.{ .src_offset = 0, .dst_offset = 0, .size = out.len }});
        gpu.barrier(ctx, cmd, .{ .copy = true }, .{ .transfer_write = true }, .{ .host = true }, .{ .host_read = true });
        try t.dev.cmds.submitAndWait(ctx);
        @memcpy(out, stage.mapped.?[0..out.len]);
    }

    /// Every network starts from network 0's parameters (before training),
    /// so the members of a population differ only in their learning rates.
    pub fn sameStart(t: *Trainer) !void {
        std.debug.assert(t.t == 0);
        const all = try t.gpa.alloc(f32, t.pop * t.pc);
        defer t.gpa.free(all);
        try t.download(.params, std.mem.sliceAsBytes(all));
        for (1..t.pop) |p| @memcpy(all[p * t.pc ..][0..t.pc], all[0..t.pc]);
        try t.upload(.params, std.mem.sliceAsBytes(all));
    }

    /// Every network's parameters, P blocks back to back.
    pub fn readParams(t: *Trainer, out: []f32) !void {
        std.debug.assert(out.len == t.pop * t.pc);
        try t.download(.params, std.mem.sliceAsBytes(out));
    }

    /// New learning rates, one per network (takes effect from the next step).
    pub fn setLr(t: *Trainer, lr: []const f32) !void {
        std.debug.assert(lr.len == t.pop);
        try t.upload(.lr, std.mem.sliceAsBytes(lr));
    }

    /// Copies the learning state (parameters, Adam moments, step) out.
    pub fn saveState(t: *Trainer, params: []f32, m: []f32, v: []f32, step: *u32) !void {
        std.debug.assert(params.len == t.pop * t.pc and m.len == params.len and v.len == params.len);
        try t.download(.params, std.mem.sliceAsBytes(params));
        try t.download(.m, std.mem.sliceAsBytes(m));
        try t.download(.v, std.mem.sliceAsBytes(v));
        step.* = t.t;
    }

    /// Puts a saved learning state back on the card.
    pub fn restoreState(t: *Trainer, params: []const f32, m: []const f32, v: []const f32, step: u32) !void {
        std.debug.assert(params.len == t.pop * t.pc and m.len == params.len and v.len == params.len);
        try t.upload(.params, std.mem.sliceAsBytes(params));
        try t.upload(.m, std.mem.sliceAsBytes(m));
        try t.upload(.v, std.mem.sliceAsBytes(v));
        t.t = step;
    }

    /// The gradient of the last step, P blocks back to back. Adam hides the
    /// scale of a gradient, so tests check it directly.
    pub fn readGrad(t: *Trainer, out: []f32) !void {
        std.debug.assert(out.len == t.pop * t.pc);
        try t.download(.grad, std.mem.sliceAsBytes(out));
    }
};

fn ceil64(n: u32) u32 {
    return (n + 63) / 64;
}

/// Groups of `size` that cover n.
fn ceilTo(n: u32, size: u32) u32 {
    return (n + size - 1) / size;
}

// ---- tests ----------------------------------------------------------------------

const reference = @import("reference.zig");

fn openDevice(a: Allocator) !*vulkan.Device {
    return vulkan.Device.init(a) catch |err| {
        std.log.warn("no Vulkan device ({s}); skipping", .{@errorName(err)});
        return error.SkipZigTest;
    };
}

fn makeData(a: Allocator, s: Spec, rows: usize, seed: u64) !struct { x: []f32, y: []f32 } {
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const x = try a.alloc(f32, rows * s.inputs);
    const y = try a.alloc(f32, rows * s.outputs());
    for (x) |*v| v.* = r.float(f32) * 2 - 1;
    for (y) |*v| v.* = r.float(f32);
    return .{ .x = x, .y = y };
}

fn expectClose(want: []const f32, got: []const f32, rel: f32) !void {
    for (want, got, 0..) |w, g, i| {
        if (@abs(w - g) > rel * @max(@abs(w), 1e-2)) {
            std.debug.print("at {d}: want {d} got {d}\n", .{ i, w, g });
            return error.TestExpectedApproxEqRel;
        }
    }
}

test "scoring more rows than one dispatch may cover still matches the CPU" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    // A tiny net, so the scoring batch would be every row: past 65,535 rows
    // (RADV's limit on workgroups in y) the loss used to come out wrong.
    const s: Spec = .{ .inputs = 2, .layers = &.{ .{ .width = 8, .act = .relu }, .{ .width = 1, .act = .identity } }, .loss = .mse };
    const rows = 100_000;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const data = try makeData(arena.allocator(), s, rows, 3);
    const lrs = [_]f32{0.01};
    var card: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, .{});
    defer card.deinit();
    try card.setEvalData(data.x, data.y, rows);
    try std.testing.expect(card.eval_batch <= card.maxRows());
    var got: [1]f32 = undefined;
    try card.evalLoss(&got);
    const params = try a.alloc(f32, s.paramCount());
    defer a.free(params);
    try card.readParams(params);
    const want = try @import("eval.zig").loss(a, s, params, data.x, data.y, rows);
    try std.testing.expectApproxEqRel(want, got[0], 1e-4);
}

test "the card matches the reference: odd widths, two networks, both losses" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const before = gpu.validation_messages.load(.monotonic);
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 5 }, .{ .start = 5, .len = 9 } };
    // Outputs 0, 4 and 40-44 in no group (their deltas are zero); 33 groups:
    // more than one wave's invocations, so some take two.
    var gap: [33]spec_mod.Group = undefined;
    gap[0] = .{ .start = 1, .len = 3 };
    for (gap[1..], 0..) |*g, i| g.* = .{ .start = @intCast(5 + i), .len = 1 };
    gap[32] = .{ .start = 37, .len = 3 };
    const specs = [_]Spec{
        .{ .inputs = 13, .layers = &.{ .{ .width = 37, .act = .tanh }, .{ .width = 20, .act = .relu }, .{ .width = 3, .act = .identity } }, .loss = .mse },
        .{ .inputs = 64, .layers = &.{ .{ .width = 48, .act = .relu }, .{ .width = 14, .act = .identity } }, .loss = .{ .softmax_groups = &groups } },
        .{ .inputs = 10, .layers = &.{ .{ .width = 24, .act = .relu }, .{ .width = 45, .act = .identity } }, .loss = .{ .softmax_groups = &gap } },
    };
    for (specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const data = try makeData(arena.allocator(), s, 50, 11);
        const lrs = [_]f32{ 0.01, 0.003 };
        var ref: reference.Trainer = try .init(a, s, &lrs, 5, .{});
        defer ref.deinit();
        var card: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, .{});
        defer card.deinit();
        ref.setData(data.x, data.y, 50);
        try card.setData(data.x, data.y, 50);
        var l1: [2]f32 = undefined;
        var l2: [2]f32 = undefined;
        try ref.train(3, 21, &l1);
        try card.train(3, 21, &l2);
        const got = try arena.allocator().alloc(f32, ref.params.len);
        try card.readParams(got);
        try expectClose(ref.params, got, 1e-3);
        try expectClose(&l1, &l2, 1e-4);
    }
    try std.testing.expectEqual(before, gpu.validation_messages.load(.monotonic));
}

test "the card's gradient equals the reference's batch-mean gradient" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const groups = [_]spec_mod.Group{ .{ .start = 0, .len = 4 }, .{ .start = 4, .len = 3 } };
    const specs = [_]Spec{
        .{ .inputs = 9, .layers = &.{ .{ .width = 17, .act = .tanh }, .{ .width = 11, .act = .relu }, .{ .width = 5, .act = .identity } }, .loss = .mse },
        .{ .inputs = 6, .layers = &.{ .{ .width = 19, .act = .relu }, .{ .width = 7, .act = .identity } }, .loss = .{ .softmax_groups = &groups } },
        .{ .inputs = 7, .layers = &.{ .{ .width = 15, .act = .leaky_relu }, .{ .width = 13, .act = .sigmoid }, .{ .width = 12, .act = .softplus }, .{ .width = 10, .act = .elu }, .{ .width = 3, .act = .identity } }, .loss = .mse },
    };
    for (specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const rows = 30;
        const batch = 13;
        const data = try makeData(aa, s, rows, 21);
        var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 2, .{});
        defer card.deinit();
        try card.setData(data.x, data.y, rows);
        var l: [1]f32 = undefined;
        try card.train(1, batch, &l);
        const got = try aa.alloc(f32, s.paramCount());
        try card.readGrad(got);

        // The reference gradient at the starting parameters, on step 0's rows.
        const params = try aa.alloc(f32, s.paramCount());
        spec_mod.initParams(s, 2, params);
        const xb = try aa.alloc(f32, batch * s.inputs);
        const yb = try aa.alloc(f32, batch * s.outputs());
        reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
        const want = try aa.alloc(f32, s.paramCount());
        @memset(want, 0);
        const scratch = try aa.alloc(f32, 2 * s.totalWidth());
        _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
        try expectClose(want, got, 1e-3);
    }
}

/// Blocks on odd grids: square 3x3 and 1x1 into a wall; masked star and
/// lopsided patches with a block as the output (a softmax per cell); a 5x5
/// square past one 16-wide channel run.
const conv_g: spec_mod.Grid = .{ .h = 5, .w = 6, .c = 2 };
const conv_g1: spec_mod.Grid = .{ .h = 4, .w = 3, .c = 1 };
const cell_groups = blk: {
    var g: [30]spec_mod.Group = undefined;
    for (&g, 0..) |*x, i| x.* = .{ .start = 2 * i, .len = 2 };
    break :blk g;
};
const conv_specs = [_]Spec{
    .{ .inputs = conv_g.size(), .grid = conv_g, .layers = &.{ .convOn(conv_g, 4, 3, .tanh), .convOn(conv_g, 3, 1, .relu), .{ .width = 3, .act = .identity } }, .loss = .mse },
    .{ .inputs = conv_g.size(), .grid = conv_g, .layers = &.{
        .convWith(conv_g, spec_mod.Patch.star.conv(3, 2), .elu),
        .convWith(conv_g, spec_mod.Patch.above.conv(2, 1), .identity),
    }, .loss = .{ .softmax_groups = &cell_groups } },
    .{ .inputs = conv_g1.size(), .grid = conv_g1, .layers = &.{ .convOn(conv_g1, 17, 5, .sigmoid), .convOn(conv_g1, 1, 3, .identity) }, .loss = .mse },
    // Volumes (D3): a narrow 3x3x3 cube, then the 3D plus with a hub (the
    // narrow forward and delta kernels, hub kernels), then a wall.
    .{ .inputs = vol_g.size(), .grid = vol_g, .layers = &.{
        .convWith(vol_g, spec_mod.Solid.cube.conv(4, 1), .tanh),
        .convWith(vol_g, .{ .channels = 3, .k = 3, .kd = 3, .mask = spec_mod.Solid.faces.mask(1), .hub = true }, .relu),
        .{ .width = 3, .act = .identity },
    }, .loss = .mse },
    // Wide: a reach-2 ball (mask bits past 64) of 18, then a 1x1 of 17 with
    // a hub (the tiled forward, gradient and delta kernels), then a wall.
    .{ .inputs = vol_g.size(), .grid = vol_g, .layers = &.{
        .convWith(vol_g, spec_mod.Solid.ball.conv(18, 2), .elu),
        .convWith(vol_g, .{ .channels = 17, .k = 1, .hub = true }, .tanh),
        .{ .width = 2, .act = .identity },
    }, .loss = .mse },
    // A flat board with a hub.
    .{ .inputs = conv_g.size(), .grid = conv_g, .layers = &.{ .convWith(conv_g, .{ .channels = 4, .k = 3, .hub = true }, .relu), .convOn(conv_g, 2, 1, .identity) }, .loss = .{ .softmax_groups = &cell_groups } },
};
const vol_g: spec_mod.Grid = .{ .d = 3, .h = 4, .w = 3, .c = 2 };

test "blocks on the card: the gradient equals the reference's" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    for (conv_specs) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const rows = 30;
        const batch = 13;
        const data = try makeData(aa, s, rows, 21);
        var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 2, .{});
        defer card.deinit();
        try card.setData(data.x, data.y, rows);
        var l: [1]f32 = undefined;
        try card.train(1, batch, &l);
        const got = try aa.alloc(f32, s.paramCount());
        try card.readGrad(got);
        const params = try aa.alloc(f32, s.paramCount());
        spec_mod.initParams(s, 2, params);
        const xb = try aa.alloc(f32, batch * s.inputs);
        const yb = try aa.alloc(f32, batch * s.outputs());
        reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
        const want = try aa.alloc(f32, s.paramCount());
        @memset(want, 0);
        const scratch = try aa.alloc(f32, 2 * s.totalWidth());
        _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
        try expectClose(want, got, 1e-3);
        // Masked weights get exactly zero (any window; a hub's follow the window's).
        for (s.layers, 0..) |layer, li| {
            const cv = layer.conv orelse continue;
            if (cv.mask == null) continue;
            const cin = s.gridIn(li).c;
            const row = cv.row(cin);
            const w = got[s.weightOffset(li)..s.biasOffset(li)];
            for (0..cv.channels) |co| for (0..cv.window()) |pos| {
                if (!cv.seesAt(pos)) for (w[co * row + pos * cin ..][0..cin]) |v| try std.testing.expectEqual(0, v);
            };
        }
    }
}

test "blocks on the card train like the reference: two networks, with and without dropout" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const before = gpu.validation_messages.load(.monotonic);
    for (conv_specs) |s| for ([_]f32{ 0, 0.3 }) |rate| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const data = try makeData(arena.allocator(), s, 30, 11);
        const lrs = [_]f32{ 0.01, 0.003 };
        const cfg: spec_mod.Adam = .{ .dropout = rate };
        var ref: reference.Trainer = try .init(a, s, &lrs, 5, cfg);
        defer ref.deinit();
        var card: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, cfg);
        defer card.deinit();
        ref.setData(data.x, data.y, 30);
        try card.setData(data.x, data.y, 30);
        var l1: [2]f32 = undefined;
        var l2: [2]f32 = undefined;
        try ref.train(3, 17, &l1);
        try card.train(3, 17, &l2);
        const got = try arena.allocator().alloc(f32, ref.params.len);
        try card.readParams(got);
        try expectClose(ref.params, got, 1e-3);
        try expectClose(&l1, &l2, 1e-4);
    };
    try std.testing.expectEqual(before, gpu.validation_messages.load(.monotonic));
}

test "the card refuses locally connected (unshared) blocks" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const g: spec_mod.Grid = .{ .h = 3, .w = 3, .c = 1 };
    const s: Spec = .{ .inputs = g.size(), .grid = g, .layers = &.{ .convWith(g, .{ .channels = 2, .k = 3, .shared = false }, .relu), .convOn(g, 1, 1, .identity) }, .loss = .mse };
    try std.testing.expect(!Trainer.supports(s));
    try std.testing.expectError(error.NotOnCard, Trainer.init(a, std.testing.io, d, s, &.{0.01}, 1, .{}));
    try std.testing.expect(Trainer.supports(conv_specs[0]));
}

test "a masked block on the card ignores weights outside its mask, even nonzero ones" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    // A narrow spec (per-output kernels) and a wide one (tiled kernels).
    // And a volume: a ball with mask bits past 64, under a hub.
    for ([_]Spec{ conv_specs[1], wide_spec, conv_specs[4] }) |s| {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        const rows = 30;
        const batch = 17;
        const data = try makeData(aa, s, rows, 4);
        // Every weight nonzero, the masked ones included (training keeps them
        // at zero, so only loaded parameters can show this).
        const params = try aa.alloc(f32, s.paramCount());
        var prng: std.Random.DefaultPrng = .init(6);
        for (params) |*v| v.* = prng.random().float(f32) - 0.5;
        var ref: reference.Trainer = try .init(a, s, &.{0.01}, 1, .{});
        defer ref.deinit();
        @memcpy(ref.params, params);
        // The reference skips masked positions: zero them for its copy only.
        for (s.layers, 0..) |layer, li| {
            const cv = layer.conv orelse continue;
            const cin = s.gridIn(li).c;
            const row = cv.row(cin);
            const w = ref.params[s.weightOffset(li)..s.biasOffset(li)];
            for (0..cv.channels) |co| for (0..cv.window()) |pos| {
                if (!cv.seesAt(pos)) @memset(w[co * row + pos * cin ..][0..cin], 0);
            };
        }
        // The gradient at those parameters on step 0's rows (Adam's first
        // step keeps only a gradient's sign, so check the gradient itself).
        const xb = try aa.alloc(f32, batch * s.inputs);
        const yb = try aa.alloc(f32, batch * s.outputs());
        reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
        const want = try aa.alloc(f32, s.paramCount());
        @memset(want, 0);
        const scratch = try aa.alloc(f32, 2 * s.totalWidth());
        _ = reference.Math(f32).lossGrad(s, ref.params, xb, yb, batch, want, scratch);

        var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 1, .{});
        defer card.deinit();
        const zeros = try aa.alloc(f32, params.len);
        @memset(zeros, 0);
        try card.restoreState(params, zeros, zeros, 0);
        ref.setData(data.x, data.y, rows);
        try card.setData(data.x, data.y, rows);
        var l1: [1]f32 = undefined;
        var l2: [1]f32 = undefined;
        try ref.train(1, batch, &l1);
        try card.train(1, batch, &l2);
        try expectClose(&l1, &l2, 1e-4);
        const got = try aa.alloc(f32, s.paramCount());
        try card.readGrad(got);
        try expectClose(want, got, 1e-3);
    }
}

/// Wide blocks: every tiled path with partial tiles in both directions and
/// the gradient cut into many slices (33 channels: two channel tiles; a
/// reach-2 star mask: 25*33 + 1 columns; 9x11 cells x 37 rows: 3,663 q),
/// a wide layer on narrow input, and a narrow 1x1 output on wide input.
const wide_g: spec_mod.Grid = .{ .h = 9, .w = 11, .c = 3 };
const wide_spec: Spec = .{ .inputs = wide_g.size(), .grid = wide_g, .layers = &.{
    .convOn(wide_g, 33, 3, .relu),
    .convWith(wide_g, spec_mod.Patch.star.conv(18, 2), .tanh),
    .convOn(wide_g, 2, 1, .identity),
}, .loss = .mse };

test "wide blocks on the card: tiles and slices give the reference's gradient and training" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const s = wide_spec;
    try s.validate();
    // The sizes this test exists for.
    const g1 = GradTiling.ofLayer(s, 1, 37).?;
    try std.testing.expect(g1.tiles_m == 1 and g1.tiles_n > 1 and g1.slices > 1);
    try std.testing.expect(GradTiling.ofLayer(s, 0, 37).?.tiles_m == 2);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const rows = 50;
    const batch = 37;
    const data = try makeData(aa, s, rows, 8);

    var card: Trainer = try .init(a, std.testing.io, d, s, &.{0.01}, 2, .{});
    defer card.deinit();
    try card.setData(data.x, data.y, rows);
    var l: [1]f32 = undefined;
    try card.train(1, batch, &l);
    const got = try aa.alloc(f32, s.paramCount());
    try card.readGrad(got);
    const params = try aa.alloc(f32, s.paramCount());
    spec_mod.initParams(s, 2, params);
    const xb = try aa.alloc(f32, batch * s.inputs);
    const yb = try aa.alloc(f32, batch * s.outputs());
    reference.fillBatch(s, data.x, data.y, rows, 0, batch, xb, yb);
    const want = try aa.alloc(f32, s.paramCount());
    @memset(want, 0);
    const scratch = try aa.alloc(f32, 2 * s.totalWidth());
    _ = reference.Math(f32).lossGrad(s, params, xb, yb, batch, want, scratch);
    try expectClose(want, got, 1e-3);

    // Three steps with dropout, two networks.
    const lrs = [_]f32{ 0.01, 0.003 };
    const cfg: spec_mod.Adam = .{ .dropout = 0.2 };
    var ref: reference.Trainer = try .init(a, s, &lrs, 5, cfg);
    defer ref.deinit();
    var two: Trainer = try .init(a, std.testing.io, d, s, &lrs, 5, cfg);
    defer two.deinit();
    ref.setData(data.x, data.y, rows);
    try two.setData(data.x, data.y, rows);
    var l1: [2]f32 = undefined;
    var l2: [2]f32 = undefined;
    try ref.train(3, batch, &l1);
    try two.train(3, batch, &l2);
    const p2 = try aa.alloc(f32, ref.params.len);
    try two.readParams(p2);
    try expectClose(ref.params, p2, 1e-3);
    try expectClose(&l1, &l2, 1e-4);
}

test "on the card, a population of wide blocks trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const s = wide_spec;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const data = try makeData(aa, s, 40, 3);
    const lrs = [_]f32{ 0.02, 0.005, 0.01 };
    var all: Trainer = try .init(a, std.testing.io, d, s, &lrs, 7, .{});
    defer all.deinit();
    try all.setData(data.x, data.y, 40);
    var l3: [3]f32 = undefined;
    try all.train(4, 23, &l3);
    const got = try aa.alloc(f32, 3 * s.paramCount());
    try all.readParams(got);
    for (lrs, 0..) |lr, p| {
        var one: Trainer = try .init(a, std.testing.io, d, s, &.{lr}, 7 + p, .{});
        defer one.deinit();
        try one.setData(data.x, data.y, 40);
        var l1: [1]f32 = undefined;
        try one.train(4, 23, &l1);
        const want = try aa.alloc(f32, s.paramCount());
        try one.readParams(want);
        try std.testing.expectEqualSlices(f32, want, got[p * s.paramCount() ..][0..s.paramCount()]);
        try std.testing.expectEqual(l1[0], l3[p]);
    }
}

test "on the card, a population trains each network exactly as if it were alone" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const groups = [_]spec_mod.Group{.{ .start = 0, .len = 6 }};
    const s: Spec = .{ .inputs = 11, .layers = &.{ .{ .width = 23, .act = .tanh }, .{ .width = 6, .act = .identity } }, .loss = .{ .softmax_groups = &groups } };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const data = try makeData(aa, s, 60, 3);
    const lrs = [_]f32{ 0.02, 0.005, 0.01 };
    var all: Trainer = try .init(a, std.testing.io, d, s, &lrs, 7, .{});
    defer all.deinit();
    try all.setData(data.x, data.y, 60);
    var l3: [3]f32 = undefined;
    try all.train(6, 20, &l3);
    const got = try aa.alloc(f32, 3 * s.paramCount());
    try all.readParams(got);
    for (lrs, 0..) |lr, p| {
        var one: Trainer = try .init(a, std.testing.io, d, s, &.{lr}, 7 + p, .{});
        defer one.deinit();
        try one.setData(data.x, data.y, 60);
        var l1: [1]f32 = undefined;
        try one.train(6, 20, &l1);
        const want = try aa.alloc(f32, s.paramCount());
        try one.readParams(want);
        try std.testing.expectEqualSlices(f32, want, got[p * s.paramCount() ..][0..s.paramCount()]);
        try std.testing.expectEqual(l1[0], l3[p]);
    }
}

test "split into several submits, the card gives the same bits as one long run" {
    const a = std.testing.allocator;
    const d = try openDevice(a);
    defer d.deinit(a);
    const s: Spec = .{ .inputs = 20, .layers = &.{ .{ .width = 30, .act = .tanh }, .{ .width = 4, .act = .identity } }, .loss = .mse };
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const data = try makeData(arena.allocator(), s, 100, 3);
    const lrs = [_]f32{0.01};
    var one: Trainer = try .init(a, std.testing.io, d, s, &lrs, 1, .{});
    defer one.deinit();
    var many: Trainer = try .init(a, std.testing.io, d, s, &lrs, 1, .{});
    defer many.deinit();
    try one.setData(data.x, data.y, 100);
    try many.setData(data.x, data.y, 100);
    var l: [1]f32 = undefined;
    one.steps_per_submit = 40;
    try one.train(40, 32, &l);
    many.steps_per_submit = 3;
    for (0..4) |_| try many.train(10, 32, &l);
    const p1 = try arena.allocator().alloc(f32, s.paramCount());
    const p2 = try arena.allocator().alloc(f32, s.paramCount());
    try one.readParams(p1);
    try many.readParams(p2);
    try std.testing.expectEqualSlices(f32, p1, p2);
}
