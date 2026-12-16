// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Folding: how a project takes the library in (zstrata's plans/zstrata/archive/LIBRARY-PLAN.md, Q1 and L4). A project keeps a copy
//! of this folder with a STAMP beside it: the library's version, the zstrata commit it came from,
//! where that zstrata was, and a sha256 per file. The copy is never edited where it lands; a
//! change is made in zstrata and folded again.
//!
//!     stamp fold DEST     copy this folder (its committed files, zstrata's lib/ clean) to DEST
//!                         and write DEST/STAMP. DEST is new, empty, or an earlier unedited fold.
//!     stamp check DIR     read DIR/STAMP and say one of:
//!                           same as 0.3.0 (zstrata 437cb5f)     exit 0
//!                           behind: zstrata's lib/ has changed   exit 0 (a notice; the build goes on)
//!                           edited here: FILES                   exit 1
//!                         "behind" is looked at only when the zstrata the copy came from is still
//!                         at the same place beside the project; otherwise it says so.
//!
//! A project's build runs the check through `zstrata.addStampCheck` (build.zig in this folder).

const std = @import("std");
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const stamp_name = "STAMP";
/// Folders a build makes in a copy; never part of it.
const build_dirs = [_][]const u8{ ".zig-cache", "zig-out", "zig-pkg" };

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var out_buf: [4096]u8 = undefined;
    var out_w = Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &out_w.interface;

    if (args.len == 3 and std.mem.eql(u8, args[1], "fold")) {
        try fold(arena, io, out, args[2]);
        try out.flush();
    } else if (args.len == 3 and std.mem.eql(u8, args[1], "check")) {
        const verdict = try check(arena, io, out, args[2]);
        try out.flush();
        if (verdict == .edited) std.process.exit(1);
    } else {
        std.debug.print("usage: stamp fold DEST | stamp check DIR\n", .{});
        std.process.exit(2);
    }
}

/// One file of the library: its path inside the folder ('/' separated) and its sha256.
pub const File = struct {
    path: []const u8,
    sha: [Sha256.digest_length]u8,
};

/// What a STAMP says.
pub const Stamp = struct {
    version: []const u8,
    commit: []const u8,
    /// The library folder the copy came from, relative to the copy.
    from: []const u8,
    files: []File,
};

pub const Verdict = enum { same, behind, edited };

// ---------------------------------------------------------------- fold

fn fold(arena: std.mem.Allocator, io: Io, out: *Io.Writer, dest: []const u8) !void {
    const cwd = Io.Dir.cwd();
    const src_abs = try libDir(arena, io);
    const src = try sourceState(arena, io, src_abs);
    if (src.dirty.len != 0) fail("fold: refused. zstrata's lib/ has uncommitted changes:\n{s}Commit them first, so the stamp names the code it holds.", .{src.dirty});

    // DEST: new, empty, or an earlier fold that nobody edited (so nothing is lost).
    if (cwd.openDir(io, dest, .{ .iterate = true })) |d| {
        var dir = d;
        defer dir.close(io);
        if (dir.access(io, stamp_name, .{})) |_| {
            const old = try readStamp(arena, io, dir);
            const changes = try editedFiles(arena, io, dir, old);
            if (changes.len != 0) fail("fold: refused. {s} was edited since its fold:\n{s}Move those changes into zstrata first, or remove {s}.", .{ dest, changes, dest });
        } else |_| {
            var it = dir.iterate();
            if (try it.next(io) != null) fail("fold: refused. {s} is not empty and holds no {s}.", .{ dest, stamp_name });
        }
        try cwd.deleteTree(io, dest);
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
    try cwd.createDirPath(io, dest);
    var dst = try cwd.openDir(io, dest, .{});
    defer dst.close(io);
    var src_dir = try Io.Dir.openDirAbsolute(io, src_abs, .{});
    defer src_dir.close(io);

    for (src.files) |f| {
        const data = try src_dir.readFileAlloc(io, f.path, arena, .limited(64 << 20));
        if (std.Io.Dir.path.dirname(f.path)) |sub| try dst.createDirPath(io, sub);
        try dst.writeFile(io, .{ .sub_path = f.path, .data = data });
    }
    const dest_abs = try cwd.realPathFileAlloc(io, dest, arena);
    const from = try std.Io.Dir.path.relativeAlloc(arena, "/", null, dest_abs, src_abs);
    const stamp: Stamp = .{ .version = src.version, .commit = src.commit, .from = from, .files = src.files };
    try dst.writeFile(io, .{ .sub_path = stamp_name, .data = try formatStamp(arena, stamp) });
    try out.print("folded zstrata library {s} (zstrata {s}) into {s}: {d} files\n", .{ stamp.version, stamp.commit[0..7], dest, src.files.len });
}

/// This folder (the library): `fold` runs with zstrata's lib/ as its working directory
/// (`zig build fold -- DEST` sets it).
fn libDir(arena: std.mem.Allocator, io: Io) ![]const u8 {
    const cwd = Io.Dir.cwd();
    cwd.access(io, "stamp.zig", .{}) catch fail("fold: run it from zstrata's lib/ folder (zig build fold -- DEST).", .{});
    return cwd.realPathFileAlloc(io, ".", arena);
}

const Source = struct {
    version: []const u8,
    commit: []const u8,
    files: []File,
    /// `git status --porcelain` for lib/, empty when clean.
    dirty: []const u8,
};

/// The library as zstrata holds it at `lib_abs`: the files git tracks there, their hashes, the
/// version in build.zig.zon and the commit. Fails when git or the repository is not there.
fn sourceState(arena: std.mem.Allocator, io: Io, lib_abs: []const u8) !Source {
    const list = try git(arena, io, lib_abs, &.{ "ls-files", "-z", "--", "." });
    const commit = std.mem.trimEnd(u8, try git(arena, io, lib_abs, &.{ "rev-parse", "HEAD" }), "\n");
    const dirty = try git(arena, io, lib_abs, &.{ "status", "--porcelain", "--", "." });
    var dir = try Io.Dir.openDirAbsolute(io, lib_abs, .{});
    defer dir.close(io);
    var files: std.ArrayList(File) = .empty;
    var it = std.mem.splitScalar(u8, list, 0);
    while (it.next()) |p| {
        if (p.len == 0) continue;
        try files.append(arena, .{ .path = p, .sha = try hashFile(arena, io, dir, p) });
    }
    sortFiles(files.items);
    return .{ .version = try zonVersion(arena, io, dir), .commit = commit, .files = files.items, .dirty = dirty };
}

fn git(arena: std.mem.Allocator, io: Io, cwd: []const u8, args: []const []const u8) ![]const u8 {
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.append(arena, "git");
    try argv.appendSlice(arena, args);
    const r = try std.process.run(arena, io, .{ .argv = argv.items, .cwd = .{ .path = cwd } });
    if (!r.term.success()) return error.GitFailed;
    return r.stdout;
}

/// `.version = "x.y.z"` from build.zig.zon.
fn zonVersion(arena: std.mem.Allocator, io: Io, dir: Io.Dir) ![]const u8 {
    const zon = try dir.readFileAlloc(io, "build.zig.zon", arena, .limited(1 << 20));
    const key = ".version = \"";
    const at = std.mem.find(u8, zon, key) orelse return error.NoVersion;
    const rest = zon[at + key.len ..];
    return rest[0 .. std.mem.findScalar(u8, rest, '"') orelse return error.NoVersion];
}

// ---------------------------------------------------------------- check

pub fn check(arena: std.mem.Allocator, io: Io, out: *Io.Writer, dir_path: []const u8) !Verdict {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    dir.access(io, stamp_name, .{}) catch {
        try out.print("zstrata library: {s} has no {s}; not a folded copy (zstrata's own lib/ has none)\n", .{ dir_path, stamp_name });
        return .same;
    };
    const stamp = try readStamp(arena, io, dir);
    const changes = try editedFiles(arena, io, dir, stamp);
    if (changes.len != 0) {
        try out.print("zstrata library: edited here, against the fold of {s} (zstrata {s}):\n{s}" ++
            "Make the change in zstrata and fold again.\n", .{ stamp.version, stamp.commit[0..7], changes });
        return .edited;
    }
    // Behind: only when the zstrata it came from is still where the stamp says.
    const here = try dir.realPathFileAlloc(io, ".", arena);
    const src_abs = try std.Io.Dir.path.resolveAlloc(arena, &.{ here, stamp.from });
    const src = sourceState(arena, io, src_abs) catch {
        try out.print("zstrata library: same as {s} (zstrata {s}); newer not checked, no zstrata at {s}\n", .{ stamp.version, stamp.commit[0..7], stamp.from });
        return .same;
    };
    if (!sameFiles(stamp.files, src.files)) {
        try out.print("zstrata library: behind. Folded {s} (zstrata {s}); zstrata's lib/ now {s} at {s}{s}. Fold again to update.\n", .{
            stamp.version, stamp.commit[0..7], src.version, src.commit[0..7], if (src.dirty.len != 0) " plus uncommitted changes" else "",
        });
        return .behind;
    }
    try out.print("zstrata library: same as {s} (zstrata {s})\n", .{ stamp.version, stamp.commit[0..7] });
    return .same;
}

/// Lines naming every file of `dir` that differs from `stamp`: changed, missing or added (build
/// folders and the STAMP itself aside). Empty when the copy is as folded.
fn editedFiles(arena: std.mem.Allocator, io: Io, dir: Io.Dir, stamp: Stamp) ![]const u8 {
    var report: Io.Writer.Allocating = .init(arena);
    const w = &report.writer;
    for (stamp.files) |f| {
        const sha = hashFile(arena, io, dir, f.path) catch |err| switch (err) {
            error.FileNotFound => {
                try w.print("  missing  {s}\n", .{f.path});
                continue;
            },
            else => return err,
        };
        if (!std.mem.eql(u8, &sha, &f.sha)) try w.print("  changed  {s}\n", .{f.path});
    }
    var walker = try dir.walkSelectively(arena);
    defer walker.deinit();
    while (try walker.next(io)) |e| {
        const isBuildDir = for (build_dirs) |b| {
            if (std.mem.eql(u8, e.path, b)) break true;
        } else false;
        if (e.kind == .directory) {
            if (!isBuildDir) try walker.enter(io, e);
            continue;
        }
        const p = try slashed(arena, e.path);
        if (std.mem.eql(u8, p, stamp_name)) continue;
        const known = for (stamp.files) |f| {
            if (std.mem.eql(u8, f.path, p)) break true;
        } else false;
        if (!known) try w.print("  added    {s}\n", .{p});
    }
    return report.written();
}

fn sameFiles(a: []const File, b: []const File) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (!std.mem.eql(u8, x.path, y.path) or !std.mem.eql(u8, &x.sha, &y.sha)) return false;
    }
    return true;
}

// ---------------------------------------------------------------- the STAMP file

/// The STAMP's text: a comment, then `version`, `commit`, `from`, and one `file SHA PATH` line per
/// file, sorted by path.
pub fn formatStamp(arena: std.mem.Allocator, s: Stamp) ![]const u8 {
    var buf: Io.Writer.Allocating = .init(arena);
    const w = &buf.writer;
    try w.writeAll("# zstrata library, folded copy. Change it in zstrata and fold again; `stamp check` reports edits.\n");
    try w.print("version {s}\ncommit {s}\nfrom {s}\n", .{ s.version, s.commit, s.from });
    for (s.files) |f| try w.print("file {x} {s}\n", .{ &f.sha, f.path });
    return buf.written();
}

pub fn parseStamp(arena: std.mem.Allocator, text: []const u8) !Stamp {
    var s: Stamp = .{ .version = "", .commit = "", .from = "", .files = &.{} };
    var files: std.ArrayList(File) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        const sp = std.mem.findScalar(u8, line, ' ') orelse return error.BadStamp;
        const key = line[0..sp];
        const val = line[sp + 1 ..];
        if (std.mem.eql(u8, key, "version")) {
            s.version = val;
        } else if (std.mem.eql(u8, key, "commit")) {
            s.commit = val;
        } else if (std.mem.eql(u8, key, "from")) {
            s.from = val;
        } else if (std.mem.eql(u8, key, "file")) {
            const sp2 = std.mem.findScalar(u8, val, ' ') orelse return error.BadStamp;
            var f: File = .{ .path = val[sp2 + 1 ..], .sha = undefined };
            _ = std.fmt.hexToBytes(&f.sha, val[0..sp2]) catch return error.BadStamp;
            if (sp2 != 2 * f.sha.len) return error.BadStamp;
            try files.append(arena, f);
        } else return error.BadStamp;
    }
    if (s.version.len == 0 or s.commit.len < 7 or files.items.len == 0) return error.BadStamp;
    s.files = files.items;
    sortFiles(s.files);
    return s;
}

fn readStamp(arena: std.mem.Allocator, io: Io, dir: Io.Dir) !Stamp {
    return parseStamp(arena, try dir.readFileAlloc(io, stamp_name, arena, .limited(1 << 20)));
}

// ---------------------------------------------------------------- helpers

fn hashFile(arena: std.mem.Allocator, io: Io, dir: Io.Dir, path: []const u8) ![Sha256.digest_length]u8 {
    const data = try dir.readFileAlloc(io, path, arena, .limited(64 << 20));
    defer arena.free(data);
    var sha: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(data, &sha, .{});
    return sha;
}

fn sortFiles(files: []File) void {
    std.mem.sort(File, files, {}, struct {
        fn less(_: void, a: File, b: File) bool {
            return std.mem.lessThan(u8, a.path, b.path);
        }
    }.less);
}

/// A walker path with '/' separators, as git and the STAMP write them.
fn slashed(arena: std.mem.Allocator, p: []const u8) ![]const u8 {
    const c = try arena.dupe(u8, p);
    std.mem.replaceScalar(u8, c, '\\', '/');
    return c;
}

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print(fmt ++ "\n", args);
    std.process.exit(1);
}

test "stamp: a STAMP reads back as written, sorted by path" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var files = [_]File{
        .{ .path = "sort.zig", .sha = @splat(0xab) },
        .{ .path = "linux/host.zig", .sha = @splat(0x01) },
    };
    const s: Stamp = .{ .version = "0.3.0", .commit = "437cb5f0000000000000000000000000000000000", .from = "../../zstrata/lib", .files = &files };
    const text = try formatStamp(arena, s);
    const back = try parseStamp(arena, text);
    try std.testing.expectEqualStrings("0.3.0", back.version);
    try std.testing.expectEqualStrings(s.commit, back.commit);
    try std.testing.expectEqualStrings(s.from, back.from);
    try std.testing.expectEqual(2, back.files.len);
    try std.testing.expectEqualStrings("linux/host.zig", back.files[0].path);
    try std.testing.expectEqualSlices(u8, &files[0].sha, &back.files[1].sha);
    try std.testing.expectError(error.BadStamp, parseStamp(arena, "version 0.3.0\ncommit abc\n"));
    try std.testing.expectError(error.BadStamp, parseStamp(arena, "version 0.3.0\ncommit 437cb5f\nfile 12 x.zig\n"));
}
