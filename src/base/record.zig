// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Run records: every training leaves a folder `runs/<id>/` of small CSV files saying what was
//! trained, on what, how it scored and what it relied on, plus one line in `runs/index.csv`.
//! zarbor's `train` and `cv` write them, and so does zneuro, which imports this module: one
//! format, one writer. The format is in docs/runs.md; the files are long format (one line per
//! row x column x measure), so the records of a hundred runs, of either tool, concatenate into
//! one table without reshaping.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const csv = @import("csv");

/// The columns of `runs/index.csv`, in order. One line per run.
pub const index_header = "run_id,tool,started,data,data_sha256,label,model,metric,score,sample,rows,seconds,fingerprint";

/// Command-line keys that name where output goes, or how fast, not what is trained: left out of
/// the fingerprint so two runs that differ only in them are recognised as the same run.
pub const fingerprint_ignores = [_][]const u8{ "save", "out", "runs", "oof", "shap", "no-record", "record-shap", "n_threads", "threads", "progress", "quiet" };

pub const BeginOptions = struct {
    /// The folder that holds every run's folder and `index.csv`; made if missing.
    root: []const u8,
    /// Which program wrote the record: `zarbor-train`, `zneuro-tablecv`, ...
    tool: []const u8,
    /// The command line after the program name, as typed. Recorded verbatim, and every
    /// `--key=value` / `--key value` except `fingerprint_ignores` goes into the fingerprint.
    args: []const []const u8,
    /// The training data file: hashed (sha256) into the record and the fingerprint.
    data_path: []const u8,
    /// Version of the tool, and of its build (`git describe`, or "unknown").
    version: []const u8,
    commit: []const u8 = "unknown",
};

/// The record flags every tool takes (each prints them in its own flag style): `take` reads one
/// `key`/`value` pair, as `--key=value` or `--key value`.
pub const Flags = struct {
    runs: ?[]const u8 = null,
    off: bool = false,
    shap: bool = true,
    shap_rows: usize = 5000,
    /// Sampling SHAP (models without exact SHAP, such as networks): column orders per row,
    /// each used forwards and backwards, and training rows in the background.
    shap_samples: usize = 32,
    background: usize = 100,
    perm: usize = 5,
    weights: Weights = .first,
    id_col: ?[]const u8 = null,

    pub const Weights = enum { first, all, off };

    /// True when `key` is a record flag, now taken.
    pub fn take(f: *Flags, key: []const u8, val: []const u8) !bool {
        if (std.mem.eql(u8, key, "runs")) {
            f.runs = val;
        } else if (std.mem.eql(u8, key, "no-record")) {
            f.off = val.len == 0 or std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true");
        } else if (std.mem.eql(u8, key, "record-shap")) {
            if (std.mem.eql(u8, val, "out")) f.shap = true else if (std.mem.eql(u8, val, "off")) f.shap = false else return error.BadRecordShap;
        } else if (std.mem.eql(u8, key, "record-shap-rows")) {
            f.shap_rows = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "record-shap-samples")) {
            f.shap_samples = try std.fmt.parseInt(usize, val, 10);
            if (f.shap_samples == 0) return error.BadRecordShapSamples;
        } else if (std.mem.eql(u8, key, "record-background")) {
            f.background = try std.fmt.parseInt(usize, val, 10);
            if (f.background == 0) return error.BadRecordBackground;
        } else if (std.mem.eql(u8, key, "record-perm")) {
            f.perm = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, key, "record-weights")) {
            f.weights = std.meta.stringToEnum(Weights, val) orelse return error.BadRecordWeights;
        } else if (std.mem.eql(u8, key, "id-col")) {
            f.id_col = val;
        } else return false;
        return true;
    }

    /// Where records go: `--runs`, else `runs/` beside the saved model, else `./runs`.
    pub fn root(f: Flags, arena: Allocator, save_path: ?[]const u8) ![]const u8 {
        if (f.runs) |r| return r;
        const sp = save_path orelse return "runs";
        const dir = Io.Dir.path.dirname(sp) orelse return "runs";
        return Io.Dir.path.join(arena, &.{ dir, "runs" });
    }
};

/// One text per row of the data file, from `--id-col`; empty without one.
pub const Ids = struct {
    gpa: Allocator,
    vals: [][]u8 = &.{},

    pub fn from(gpa: Allocator, frame: *const csv.Frame, name: ?[]const u8) !Ids {
        const n = name orelse return .{ .gpa = gpa };
        const c = frame.columnIndex(n) orelse return error.IdColumnNotFound;
        const vals = try gpa.alloc([]u8, frame.n_rows);
        var made: usize = 0;
        errdefer {
            for (vals[0..made]) |v| gpa.free(v);
            gpa.free(vals);
        }
        for (vals, 0..) |*v, r| {
            const x = frame.values[c][r];
            v.* = if (std.math.isNan(x))
                try gpa.dupe(u8, "")
            else if (frame.kinds[c] == .categorical)
                try gpa.dupe(u8, frame.levels[c][@trunc(x)]) // zsnag:ok: a categorical value is its level's index
            else
                try gpa.print("{d}", .{x});
            made += 1;
        }
        return .{ .gpa = gpa, .vals = vals };
    }

    pub fn deinit(ids: *Ids) void {
        for (ids.vals) |v| ids.gpa.free(v);
        ids.gpa.free(ids.vals);
    }

    pub fn get(ids: *const Ids, row: usize) []const u8 {
        return if (row < ids.vals.len) ids.vals[row] else "";
    }
};

/// One run being recorded. `begin` makes its folder; tables are written as the run goes;
/// `finish` writes `run.csv` and appends the index line.
pub const Run = struct {
    gpa: Allocator,
    io: Io,
    root: []u8,
    /// `YYYYMMDD-HHMMSS-<tool>-<fingerprint>`, plus `-2`, `-3`... if that folder already exists.
    id: []u8,
    /// Where the files go: `root/id`.
    path: []u8,
    dir: Io.Dir,
    tool: []u8,
    started: [20]u8,
    data_path: []u8,
    data_sha256: [64]u8,
    fingerprint: [8]u8,
    t0: Io.Timestamp,
    /// `run.csv`, built as the run goes and written by `finish`.
    kv: std.ArrayList(u8) = .empty,
    finished: bool = false,

    pub fn begin(gpa: Allocator, io: Io, o: BeginOptions) !Run {
        const sha = try fileSha256(io, o.data_path);
        const fp = fingerprintOf(o.tool, o.args, &sha);
        const now = Io.Timestamp.now(io, .real);
        const t = utc(now.toSeconds());

        const cwd = Io.Dir.cwd();
        try cwd.createDirPath(io, o.root);
        var id_buf: [256]u8 = undefined;
        const base = try std.mem.print(&id_buf, "{d:0>4}{d:0>2}{d:0>2}-{d:0>2}{d:0>2}{d:0>2}-{s}-{s}", .{ t.year, t.month, t.day, t.hour, t.minute, t.second, o.tool, &fp });
        var id_len = base.len;
        var path: []u8 = undefined;
        var n: u32 = 1;
        while (true) : (n += 1) {
            if (n > 1) id_len = base.len + (try std.mem.print(id_buf[base.len..], "-{d}", .{n})).len;
            path = try Io.Dir.path.join(gpa, &.{ o.root, id_buf[0..id_len] });
            cwd.createDir(io, path, .default_dir) catch |err| switch (err) {
                error.PathAlreadyExists => {
                    gpa.free(path);
                    if (n == 1000) return err;
                    continue;
                },
                else => {
                    gpa.free(path);
                    return err;
                },
            };
            break;
        }
        errdefer gpa.free(path);
        var dir = try cwd.openDir(io, path, .{});
        errdefer dir.close(io);

        var r: Run = .{
            .gpa = gpa,
            .io = io,
            .root = try gpa.dupe(u8, o.root),
            .id = undefined,
            .path = path,
            .dir = dir,
            .tool = undefined,
            .started = undefined,
            .data_path = undefined,
            .data_sha256 = sha,
            .fingerprint = fp,
            .t0 = Io.Timestamp.now(io, .awake),
        };
        errdefer gpa.free(r.root);
        r.id = try gpa.dupe(u8, id_buf[0..id_len]);
        errdefer gpa.free(r.id);
        r.tool = try gpa.dupe(u8, o.tool);
        errdefer gpa.free(r.tool);
        r.data_path = try gpa.dupe(u8, o.data_path);
        errdefer gpa.free(r.data_path);
        _ = try std.mem.print(&r.started, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{ t.year, t.month, t.day, t.hour, t.minute, t.second });

        try r.kv.appendSlice(gpa, "run_id,key,value\n");
        try r.put("tool", o.tool);
        try r.put("version", o.version);
        try r.put("commit", o.commit);
        try r.put("started", &r.started);
        try r.put("data", o.data_path);
        try r.put("data_sha256", &sha);
        try r.put("fingerprint", &fp);
        // The command line, verbatim, then each flag as its own key.
        var cmd: std.ArrayList(u8) = .empty;
        defer cmd.deinit(gpa);
        for (o.args, 0..) |a, i| {
            if (i != 0) try cmd.append(gpa, ' ');
            try cmd.appendSlice(gpa, a);
        }
        try r.put("command", cmd.items);
        var it: ArgIterator = .{ .args = o.args };
        while (it.next()) |f| {
            var key_buf: [128]u8 = undefined;
            const key = std.mem.print(&key_buf, "arg.{s}", .{f.key}) catch f.key;
            try r.put(key, f.val);
        }
        return r;
    }

    /// A run that never reached `finish` (it failed) still leaves `run.csv` and an index line
    /// with sample `failed`: what was tried.
    pub fn deinit(r: *Run) void {
        if (!r.finished) {
            r.put("status", "failed") catch {}; // zsnag:ok: best effort on an error path; finish below reports its own failure
            r.finish(.{ .sample = "failed" }) catch |err| std.log.warn("run record {s}: {t}", .{ r.path, err });
        }
        r.dir.close(r.io);
        r.kv.deinit(r.gpa);
        r.gpa.free(r.root);
        r.gpa.free(r.id);
        r.gpa.free(r.path);
        r.gpa.free(r.tool);
        r.gpa.free(r.data_path);
    }

    /// One line of `run.csv`.
    pub fn put(r: *Run, key: []const u8, value: []const u8) !void {
        try appendCell(r.gpa, &r.kv, r.id);
        try r.kv.append(r.gpa, ',');
        try appendCell(r.gpa, &r.kv, key);
        try r.kv.append(r.gpa, ',');
        try appendCell(r.gpa, &r.kv, value);
        try r.kv.append(r.gpa, '\n');
    }

    pub fn putf(r: *Run, key: []const u8, comptime fmt: []const u8, args: anytype) !void {
        const v = try r.gpa.print(fmt, args);
        defer r.gpa.free(v);
        try r.put(key, v);
    }

    /// Every field of a settings struct (nested structs flattened with dots, `prefix.a.b`):
    /// the settings actually used, defaults included, not only the flags typed.
    pub fn putStruct(r: *Run, prefix: []const u8, value: anytype) !void {
        const T = @TypeOf(value);
        switch (@typeInfo(T)) {
            .@"struct" => |s| inline for (s.field_names) |name| {
                const key = try r.gpa.print("{s}.{s}", .{ prefix, name });
                defer r.gpa.free(key);
                try r.putStruct(key, @field(value, name));
            },
            .optional => if (value) |v| try r.putStruct(prefix, v) else try r.put(prefix, ""),
            .@"enum" => try r.put(prefix, @tagName(value)),
            .bool => try r.put(prefix, if (value) "true" else "false"),
            .int, .comptime_int => try r.putf(prefix, "{d}", .{value}),
            .float, .comptime_float => try r.putf(prefix, "{d}", .{value}),
            .pointer => |p| if (p.size == .slice and p.child == u8) try r.put(prefix, value) else {},
            else => {},
        }
    }

    /// A new CSV file in the run's folder, with its header line written.
    pub fn table(r: *Run, name: []const u8, first_line: []const u8) !Table {
        const file = try r.dir.createFile(r.io, name, .{});
        errdefer file.close(r.io);
        const buf = try r.gpa.alloc(u8, 64 * 1024);
        errdefer r.gpa.free(buf);
        var t: Table = .{ .gpa = r.gpa, .io = r.io, .file = file, .buf = buf, .fw = undefined, .run_id = r.id };
        t.fw = file.writerStreaming(r.io, buf);
        try t.fw.interface.writeAll(first_line);
        try t.fw.interface.writeAll("\n");
        return t;
    }

    pub const Summary = struct {
        label: []const u8 = "",
        model: []const u8 = "",
        metric: []const u8 = "",
        score: ?f64 = null,
        /// `out` (holdout or out of fold) or `in` (the training rows).
        sample: []const u8 = "out",
        rows: usize = 0,
    };

    /// Write `run.csv` and append this run's line to `index.csv`.
    pub fn finish(r: *Run, s: Summary) !void {
        r.finished = true;
        const now = Io.Timestamp.now(r.io, .awake);
        const secs = @as(f64, @floatFromInt(now.nanoseconds - r.t0.nanoseconds)) / 1e9;
        try r.putf("seconds", "{d:.3}", .{secs});
        try r.dir.writeFile(r.io, .{ .sub_path = "run.csv", .data = r.kv.items });

        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(r.gpa);
        const score_txt = if (s.score) |v| try r.gpa.print("{d}", .{v}) else try r.gpa.dupe(u8, "");
        defer r.gpa.free(score_txt);
        const rows_txt = try r.gpa.print("{d}", .{s.rows});
        defer r.gpa.free(rows_txt);
        const secs_txt = try r.gpa.print("{d:.3}", .{secs});
        defer r.gpa.free(secs_txt);
        const cells = [_][]const u8{ r.id, r.tool, &r.started, r.data_path, &r.data_sha256, s.label, s.model, s.metric, score_txt, s.sample, rows_txt, secs_txt, &r.fingerprint };
        for (cells, 0..) |c, i| {
            if (i != 0) try line.append(r.gpa, ',');
            try appendCell(r.gpa, &line, c);
        }
        try line.append(r.gpa, '\n');
        try appendIndex(r.gpa, r.io, r.root, line.items);
    }
};

/// One CSV file of a run. Every line starts with the run id; `cell`, `num` and `int` add the
/// rest, `end` closes the line.
pub const Table = struct {
    gpa: Allocator,
    io: Io,
    file: Io.File,
    buf: []u8,
    fw: Io.File.Writer,
    run_id: []const u8,
    /// The line is open, its run id written.
    open: bool = false,

    fn start(t: *Table) !void {
        if (t.open) {
            try t.fw.interface.writeByte(',');
            return;
        }
        try writeCell(&t.fw.interface, t.run_id);
        try t.fw.interface.writeByte(',');
        t.open = true;
    }

    pub fn cell(t: *Table, s: []const u8) !void {
        try t.start();
        try writeCell(&t.fw.interface, s);
    }

    /// A number; NaN is written as an empty cell.
    pub fn num(t: *Table, v: f64) !void {
        try t.start();
        if (!std.math.isNan(v)) try t.fw.interface.print("{d}", .{v});
    }

    pub fn int(t: *Table, v: anytype) !void {
        try t.start();
        try t.fw.interface.print("{d}", .{v});
    }

    pub fn end(t: *Table) !void {
        try t.fw.interface.writeByte('\n');
        t.open = false;
    }

    /// Close without flushing, on an error path: the file keeps what was already written.
    pub fn abandon(t: *Table) void {
        t.file.close(t.io);
        t.gpa.free(t.buf);
    }

    pub fn close(t: *Table) !void {
        defer {
            t.file.close(t.io);
            t.gpa.free(t.buf);
        }
        try t.fw.interface.flush();
    }
};

/// The headers of the record's files (docs/runs.md).
pub const headers = struct {
    pub const features = "run_id,column,input,measure,value,sd,sample";
    pub const shap = "run_id,row,id,fold,output,column,value";
    pub const predictions = "run_id,row,id,fold,sample,label,output,pred,raw";
    pub const weights = "run_id,fold,network,layer,input,column,neuron,value";
    /// `tune`: every trial, best first (`steps`: rounds kept under early stopping).
    pub const trials = "run_id,rank,score,folds,ms,steps,params";
};

// ------------------------------------------------------------------ helpers

fn appendIndex(gpa: Allocator, io: Io, root: []const u8, line: []const u8) !void {
    const path = try Io.Dir.path.join(gpa, &.{ root, "index.csv" });
    defer gpa.free(path);
    const cwd = Io.Dir.cwd();
    // Exclusive lock: two runs finishing together each append one whole line.
    const file = cwd.openFile(io, path, .{ .mode = .write_only, .lock = .exclusive }) catch |err| switch (err) {
        error.FileNotFound => blk: {
            const f = try cwd.createFile(io, path, .{ .exclusive = true, .lock = .exclusive });
            var b: [256]u8 = undefined;
            var w = f.writerStreaming(io, &b);
            try w.interface.writeAll(index_header ++ "\n");
            try w.interface.flush();
            break :blk f;
        },
        else => return err,
    };
    defer file.close(io);
    const len = try file.length(io);
    var b: [1024]u8 = undefined;
    var w = file.writer(io, &b);
    try w.seekTo(len);
    try w.interface.writeAll(line);
    try w.interface.flush();
}

/// A CSV field: quoted when it holds a comma, quote or line break.
fn writeCell(w: *Io.Writer, s: []const u8) !void {
    if (std.mem.findAny(u8, s, ",\"\n\r") == null) return w.writeAll(s);
    try w.writeByte('"');
    for (s) |c| {
        if (c == '"') try w.writeByte('"');
        try w.writeByte(c);
    }
    try w.writeByte('"');
}

fn appendCell(gpa: Allocator, list: *std.ArrayList(u8), s: []const u8) !void {
    if (std.mem.findAny(u8, s, ",\"\n\r") == null) return list.appendSlice(gpa, s);
    try list.append(gpa, '"');
    for (s) |c| {
        if (c == '"') try list.append(gpa, '"');
        try list.append(gpa, c);
    }
    try list.append(gpa, '"');
}

pub fn fileSha256(io: Io, path: []const u8) ![64]u8 {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var rd = file.reader(io, &buf);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var chunk: [32 * 1024]u8 = undefined;
    while (true) {
        const n = try rd.interface.readSliceShort(&chunk);
        if (n == 0) break;
        h.update(chunk[0..n]);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}

const Flag = struct { key: []const u8, val: []const u8 };

/// `--key=value`, `--key value` and bare `--key` (value ""); positionals are skipped.
const ArgIterator = struct {
    args: []const []const u8,
    i: usize = 0,

    fn next(it: *ArgIterator) ?Flag {
        while (it.i < it.args.len) {
            const a = it.args[it.i];
            it.i += 1;
            if (!std.mem.startsWith(u8, a, "--")) continue;
            const body = a[2..];
            if (std.mem.findScalar(u8, body, '=')) |eq| return .{ .key = body[0..eq], .val = body[eq + 1 ..] };
            if (it.i < it.args.len and !std.mem.startsWith(u8, it.args[it.i], "--")) {
                it.i += 1;
                return .{ .key = body, .val = it.args[it.i - 1] };
            }
            return .{ .key = body, .val = "" };
        }
        return null;
    }
};

/// 8 hex digits of a hash of the tool, the flags that change what is trained (sorted, so their
/// order does not matter), the positionals, and the data's sha256.
pub fn fingerprintOf(tool: []const u8, args: []const []const u8, data_sha256: []const u8) [8]u8 {
    var h = std.hash.Wyhash.init(0x7a617262);
    h.update(tool);
    h.update(&.{0});
    h.update(data_sha256);
    // Flags sorted by key: XOR of each flag's own hash is order-free, and a fixed fold of it
    // goes in after. Positionals in order, minus the data path (its hash is already in).
    var flags_mix: u64 = 0;
    var it: ArgIterator = .{ .args = args };
    while (it.next()) |f| {
        if (ignored(f.key)) continue;
        var fh = std.hash.Wyhash.init(1);
        fh.update(f.key);
        fh.update(&.{0});
        fh.update(f.val);
        flags_mix ^= fh.final();
    }
    h.update(std.mem.asBytes(&flags_mix));
    var d: [4]u8 = undefined;
    std.mem.writeInt(u32, &d, @truncate(h.final()), .big);
    return std.fmt.bytesToHex(d, .lower);
}

fn ignored(key: []const u8) bool {
    for (fingerprint_ignores) |k| if (std.mem.eql(u8, k, key)) return true;
    return false;
}

pub const Utc = struct { year: u16, month: u8, day: u8, hour: u8, minute: u8, second: u8 };

/// Calendar date and time of a Unix time (before 1970 reads as 1970).
pub fn utc(secs: i64) Utc {
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(secs, 0)) }; // zsnag:ok: clamped to >= 0, and i64 max fits u64
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    return .{
        .year = yd.year,
        .month = md.month.numeric(),
        .day = md.day_index + 1,
        .hour = ds.getHoursIntoDay(),
        .minute = ds.getMinutesIntoHour(),
        .second = ds.getSecondsIntoMinute(),
    };
}

// ---- Reading a record back (moved from neurons/src/errors_records.zig, unchanged) ----

/// The value of `key` in a record's run.csv (columns run_id, key, value).
pub fn field(f: *const csv.Frame, key: []const u8) ?[]const u8 {
    const ck = f.columnIndex("key") orelse return null;
    const cv = f.columnIndex("value") orelse return null;
    for (0..f.n_rows) |r| {
        const k = text(f, ck, r) orelse continue;
        if (std.mem.eql(u8, k, key)) return text(f, cv, r);
    }
    return null;
}

/// A categorical field's text, or null (missing, or a number column).
pub fn text(f: *const csv.Frame, c: usize, r: usize) ?[]const u8 {
    if (f.kinds[c] != .categorical) return null;
    const v = f.values[c][r];
    if (std.math.isNan(v)) return null;
    return f.levels[c][@as(usize, @trunc(v))];
}

/// A record's data path as written: absolute, or relative to where the run was started, which
/// is not recorded; tried here as given, then beside the record's runs folder.
pub fn resolveData(arena: Allocator, io: Io, dir: []const u8, path: []const u8) ![]const u8 {
    if (Io.Dir.path.isAbsolute(path) or exists(io, path)) return path;
    const runs = Io.Dir.path.dirname(std.mem.trimEnd(u8, dir, "/")) orelse ".";
    const base = Io.Dir.path.dirname(runs) orelse ".";
    const beside = try Io.Dir.path.join(arena, &.{ base, path });
    if (!exists(io, beside)) return error.DataFileNotFound;
    return beside;
}

fn exists(io: Io, path: []const u8) bool {
    const f = Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}
