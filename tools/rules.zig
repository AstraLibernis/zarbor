// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The family's four rules (docs/FAMILY-MAP.md "The router, one build, and no data in git"),
//! checked on every `zig build check`:
//!
//! 1. **Imports by name across parts.** A part (trees: everything outside `neurons/` and
//!    `audit/`; neurons; audit) may import its own files by path; another part's files only by
//!    module name, as router.zig lists them.
//! 2. **No secrets in the router.** router.zig holds no absolute home path, no email address,
//!    no password words, and no long key-shaped string (other than a declared `sha256`).
//! 3. **No data in git.** Every tracked file is code or a document: Zig, `build.zig.zon`,
//!    Markdown, shaders, HTML pages and templates, licence texts, ignore and hook files.
//! 4. **No import cycles.** No file of a part in `cycle_free_parts` reaches itself through path
//!    imports (`@import("x.zig")`); each cycle is printed file by file. A folded copy (a folder
//!    with a STAMP) is not ours and is left out. Trees and audit still have cycles older than
//!    the rule (docs/PLAN.md LATER-CYCLES); they join the list when theirs are gone.
//!
//! Run from the repository root (the build sets the working directory). Prints every break and
//! exits 1 if there is any.
//!
//!   zig build rules        (also part of zig build check)

const std = @import("std");
const Allocator = std.mem.Allocator;

/// The parts that live in their own folder; everything else is trees (the root part).
const part_dirs = [_][]const u8{ "neurons", "audit", "compare" };

/// The parts rule 4 holds for (PLAN.md F4 N1; trees and audit: LATER-CYCLES).
const cycle_free_parts = [_][]const u8{ "neurons", "compare" };

/// What a tracked file may be (rule 3): by extension, or by exact name.
const code_or_document_ext = [_][]const u8{ ".zig", ".zon", ".md", ".comp", ".glsl", ".html" };
const code_or_document_name = [_][]const u8{ "COPYING", "COPYING.LESSER", ".gitignore" };

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const io = init.io;
    var out_buf: [8192]u8 = undefined;
    var fw = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const out = &fw.interface;

    const tracked = try gitLsFiles(gpa, io);
    var breaks: usize = 0;

    // Rule 3: only code and documents are tracked; a folded copy (a folder with a STAMP, such as
    // src/vendor/zstrata) holds what its STAMP lists, which the build checks byte for byte.
    const folded = try foldedFiles(gpa, io, tracked);
    for (tracked) |f| if (!isCodeOrDocument(f) and !contains(folded, f)) {
        try out.print("rule 3 (no data in git): {s} is tracked; data belongs in the data folder (router.zig `locations`)\n", .{f});
        breaks += 1;
    };

    // Rule 1: a path import never leaves its own part.
    for (tracked) |f| if (std.mem.endsWith(u8, f, ".zig")) {
        const text = std.Io.Dir.cwd().readFileAlloc(io, f, gpa, .limited(16 << 20)) catch continue;
        var it = ImportIter{ .text = text };
        while (it.next()) |imp| {
            if (!std.mem.endsWith(u8, imp.target, ".zig")) continue; // a module name: allowed
            const resolved = try resolve(gpa, f, imp.target);
            if (!std.mem.eql(u8, partOf(f), partOf(resolved))) {
                try out.print("rule 1 (imports by name across parts): {s}:{d} imports \"{s}\", a file of part {s}; import its module by name instead (router.zig `modules`)\n", .{ f, imp.line, imp.target, partOf(resolved) });
                breaks += 1;
            }
        }
    };

    // Rule 4: no file reaches itself through path imports.
    breaks += try cycles(gpa, io, out, tracked, folded);

    // Rule 2: the router holds no secrets.
    const router = try std.Io.Dir.cwd().readFileAlloc(io, "router.zig", gpa, .limited(1 << 20));
    breaks += try secrets(out, router);

    if (breaks == 0) {
        try out.print("rules: {d} tracked files: imports by name across parts, no import cycles, router free of secrets, no data in git\n", .{tracked.len});
        try out.flush();
        return;
    }
    try out.print("rules: {d} break{s}\n", .{ breaks, if (breaks == 1) "" else "s" });
    try out.flush();
    std.process.exit(1);
}

fn gitLsFiles(gpa: Allocator, io: std.Io) ![]const []const u8 {
    const res = try std.process.run(gpa, io, .{ .argv = &.{ "git", "ls-files" } });
    switch (res.term) {
        .exited => |code| if (code != 0) return error.GitLsFilesFailed,
        else => return error.GitLsFilesFailed,
    }
    var list: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.tokenizeScalar(u8, res.stdout, '\n');
    while (lines.next()) |l| try list.append(gpa, l);
    return list.items;
}

/// Every file a tracked STAMP lists (its `file SHA PATH` lines, PATH below the STAMP's folder),
/// and the STAMP itself. The stamp check of the build fails on any of them edited.
fn foldedFiles(gpa: Allocator, io: std.Io, tracked: []const []const u8) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    for (tracked) |f| {
        if (!std.mem.eql(u8, std.Io.Dir.path.basename(f), "STAMP")) continue;
        try list.append(gpa, f);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, f, gpa, .limited(1 << 20));
        try stampPaths(gpa, &list, std.Io.Dir.path.dirname(f) orelse "", text);
    }
    return list.items;
}

/// The paths a STAMP's text lists, each joined to the STAMP's folder `dir`.
fn stampPaths(gpa: Allocator, list: *std.ArrayList([]const u8), dir: []const u8, text: []const u8) !void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "file ")) continue;
        const rest = line["file ".len..];
        const sp = std.mem.findScalar(u8, rest, ' ') orelse continue;
        try list.append(gpa, if (dir.len == 0) rest[sp + 1 ..] else try std.Io.Dir.path.join(gpa, &.{ dir, rest[sp + 1 ..] }));
    }
}

fn contains(list: []const []const u8, item: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, item)) return true;
    return false;
}

fn isCodeOrDocument(path: []const u8) bool {
    const base = std.Io.Dir.path.basename(path);
    for (code_or_document_name) |n| if (std.mem.eql(u8, base, n)) return true;
    if (std.mem.startsWith(u8, path, ".githooks/") or std.mem.find(u8, path, "/.githooks/") != null) return true;
    for (code_or_document_ext) |e| if (std.mem.endsWith(u8, path, e)) return true;
    return false;
}

/// The part a repository path belongs to: its first folder if that is a part's, else trees.
fn partOf(path: []const u8) []const u8 {
    const first = path[0 .. std.mem.findScalar(u8, path, '/') orelse return "trees"];
    for (part_dirs) |d| if (std.mem.eql(u8, first, d)) return d;
    return "trees";
}

/// `target` imported from `from`, as a normalised repository path ("a/b/../c" -> "a/c").
fn resolve(gpa: Allocator, from: []const u8, target: []const u8) ![]const u8 {
    const dir = std.Io.Dir.path.dirname(from) orelse "";
    const joined = try std.Io.Dir.path.join(gpa, &.{ dir, target });
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, joined, '/');
    while (it.next()) |p| {
        if (std.mem.eql(u8, p, ".")) continue;
        if (std.mem.eql(u8, p, "..")) {
            if (parts.items.len == 0) return "outside the repository";
            _ = parts.pop();
        } else try parts.append(gpa, p);
    }
    return std.mem.join(gpa, "/", parts.items);
}

/// The `@import("...")` calls of a source text, with their line numbers.
const ImportIter = struct {
    text: []const u8,
    at: usize = 0,

    const Import = struct { target: []const u8, line: usize };

    fn next(it: *ImportIter) ?Import {
        const key = "@import(\"";
        while (std.mem.findPos(u8, it.text, it.at, key)) |start| {
            const s = start + key.len;
            const end = std.mem.findScalarPos(u8, it.text, s, '"') orelse return null;
            it.at = end + 1;
            // Skip ones inside comments: the line holds `//` before the import.
            const line_start = if (std.mem.findScalarLast(u8, it.text[0..start], '\n')) |p| p + 1 else 0;
            if (std.mem.find(u8, it.text[line_start..start], "//") != null) continue;
            return .{ .target = it.text[s..end], .line = std.mem.countScalar(u8, it.text[0..start], '\n') + 1 };
        }
        return null;
    }
};

/// Rule 4: reads every tracked Zig file of the cycle-free parts outside folded copies, follows its path imports and
/// prints each cycle found; returns how many.
fn cycles(gpa: Allocator, io: std.Io, out: *std.Io.Writer, tracked: []const []const u8, folded: []const []const u8) !usize {
    var files: std.ArrayList([]const u8) = .empty;
    for (tracked) |f| if (std.mem.endsWith(u8, f, ".zig") and !contains(folded, f) and contains(&cycle_free_parts, partOf(f))) try files.append(gpa, f);
    const edges = try gpa.alloc([]const usize, files.items.len);
    for (files.items, edges) |f, *e| {
        var to: std.ArrayList(usize) = .empty;
        const text = std.Io.Dir.cwd().readFileAlloc(io, f, gpa, .limited(16 << 20)) catch {
            e.* = &.{};
            continue;
        };
        var it = ImportIter{ .text = text };
        while (it.next()) |imp| {
            if (!std.mem.endsWith(u8, imp.target, ".zig")) continue;
            const resolved = try resolve(gpa, f, imp.target);
            for (files.items, 0..) |g, j| if (std.mem.eql(u8, g, resolved)) try to.append(gpa, j);
        }
        e.* = to.items;
    }
    const found = try findCycles(gpa, edges);
    for (found) |cyc| {
        try out.print("rule 4 (no import cycles): ", .{});
        for (cyc) |i| try out.print("{s} -> ", .{files.items[i]});
        try out.print("{s}\n", .{files.items[cyc[0]]});
    }
    return found.len;
}

/// The cycles of a graph given as edge lists: one per edge that closes a loop in a depth-first
/// walk (every graph with a cycle has at least one), each as the nodes in import order.
fn findCycles(gpa: Allocator, edges: []const []const usize) ![]const []const usize {
    const State = enum { new, open, done };
    const state = try gpa.alloc(State, edges.len);
    defer gpa.free(state);
    @memset(state, .new);
    var path: std.ArrayList(usize) = .empty;
    defer path.deinit(gpa);
    var found: std.ArrayList([]const usize) = .empty;
    const Walk = struct {
        fn go(a: Allocator, es: []const []const usize, st: []State, p: *std.ArrayList(usize), fo: *std.ArrayList([]const usize), n: usize) !void {
            st[n] = .open;
            try p.append(a, n);
            for (es[n]) |m| switch (st[m]) {
                .new => try go(a, es, st, p, fo, m),
                .open => {
                    const at = std.mem.findScalar(usize, p.items, m).?;
                    try fo.append(a, try a.dupe(usize, p.items[at..]));
                },
                .done => {},
            };
            _ = p.pop();
            st[n] = .done;
        }
    };
    for (0..edges.len) |n| if (state[n] == .new) try Walk.go(gpa, edges, state, &path, &found, n);
    return found.items;
}

/// Rule 2 on the router's text: returns how many breaks it printed.
fn secrets(out: *std.Io.Writer, text: []const u8) !usize {
    var breaks: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var n: usize = 0;
    while (lines.next()) |line| {
        n += 1;
        // Words are checked in code only (the router's comments may name the rule itself); home
        // paths, emails and key shapes anywhere.
        const code = line[0 .. std.mem.find(u8, line, "//") orelse line.len];
        const lower_buf_len = @min(code.len, 512);
        var lower: [512]u8 = undefined;
        for (code[0..lower_buf_len], lower[0..lower_buf_len]) |c, *l| l.* = std.ascii.toLower(c);
        const low = lower[0..lower_buf_len];
        const said: ?[]const u8 = if (std.mem.find(u8, line, "/home/") != null or std.mem.find(u8, line, "C:\\Users") != null)
            "an absolute home path"
        else if (hasEmail(line))
            "an email address"
        else if (std.mem.find(u8, low, "password") != null or std.mem.find(u8, low, "passwd") != null or std.mem.find(u8, low, "api_key") != null or std.mem.find(u8, low, "secret_key") != null)
            "a password or key word"
        else if (keyShaped(line))
            "a long key-shaped string"
        else
            null;
        if (said) |what| {
            try out.print("rule 2 (no secrets in the router): router.zig:{d} holds {s}\n", .{ n, what });
            breaks += 1;
        }
    }
    return breaks;
}

fn hasEmail(line: []const u8) bool {
    var i: usize = 0;
    while (std.mem.findScalarPos(u8, line, i, '@')) |at| : (i = at + 1) {
        if (at == 0 or at + 1 >= line.len) continue;
        const before = line[at - 1];
        if (!(std.ascii.isAlphanumeric(before) or before == '.' or before == '_' or before == '-')) continue;
        const rest = line[at + 1 ..];
        const dot = std.mem.findScalar(u8, rest, '.') orelse continue;
        if (dot > 0 and dot + 1 < rest.len and std.ascii.isAlphabetic(rest[dot + 1])) return true;
    }
    return false;
}

/// A quoted string of 24 or more letters, digits, `-`, `_`, `+`, `/` or `=` (the shape of an API
/// key or token), except on a line that declares a `sha256` or a commit (`#` in a URL).
fn keyShaped(line: []const u8) bool {
    if (std.mem.find(u8, line, "sha256") != null) return false;
    var i: usize = 0;
    while (std.mem.findScalarPos(u8, line, i, '"')) |q| {
        const end = std.mem.findScalarPos(u8, line, q + 1, '"') orelse return false;
        const s = line[q + 1 .. end];
        i = end + 1;
        if (s.len < 24) continue;
        var all = true;
        for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '+' or c == '/' or c == '=')) {
            all = false;
            break;
        };
        if (all) return true;
    }
    return false;
}

test "partOf and resolve: a path import that leaves its part is seen" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const g = arena.allocator();
    try std.testing.expectEqualStrings("neurons", partOf("neurons/src/x.zig"));
    try std.testing.expectEqualStrings("trees", partOf("src/root.zig"));
    try std.testing.expectEqualStrings("trees", partOf("build.zig"));
    try std.testing.expectEqualStrings("src/csv.zig", try resolve(g, "neurons/src/table.zig", "../../src/csv.zig"));
    try std.testing.expectEqualStrings("neurons/src/spec.zig", try resolve(g, "neurons/src/conv.zig", "spec.zig"));
}

test "secrets: home paths, emails, key words and key-shaped strings are caught; ordinary lines pass" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "pub const x = \"/home/someone/data\";"));
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "// ask me at someone@example.com"));
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "const password = \"x\";"));
    try std.testing.expectEqual(@as(usize, 1), try secrets(&w, "const k = \"ghp_abcdefghijklmnopqrstuvwxyz0123\";"));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, ".sha256 = \"db6df9666818c69a753cd85d743e01502c8518b00579b6aada0d4fc5a66ccb9d\","));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, ".{ .name = \"kaggle token\", .env = \"ZKAGGLE_TOKEN_FILE\" },"));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, "pub const data_root = \"~/workspace/zarbor-data\";"));
    try std.testing.expectEqual(@as(usize, 0), try secrets(&w, "//! Never in this file: passwords, tokens, keys."));
}

test "findCycles: loops are found with their members, a graph without one passes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 0 -> 1 -> 2 -> 0, and 3 -> 1 (into the loop, not part of it); 4 imports itself.
    const looped = [_][]const usize{ &.{1}, &.{2}, &.{0}, &.{1}, &.{4} };
    const found = try findCycles(a, &looped);
    try std.testing.expectEqual(@as(usize, 2), found.len);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, found[0]);
    try std.testing.expectEqualSlices(usize, &.{4}, found[1]);
    // A diamond (two ways to one file) is no cycle.
    const diamond = [_][]const usize{ &.{ 1, 2 }, &.{3}, &.{3}, &.{} };
    try std.testing.expectEqual(@as(usize, 0), (try findCycles(a, &diamond)).len);
}

test "stampPaths: a folded copy's listed files, below the STAMP's folder" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var list: std.ArrayList([]const u8) = .empty;
    const text = "# folded copy\nversion 0.3.0\ncommit abc1234\nfile 00ff vulkan/vk.xml\nfile 11ee pool.zig\n";
    try stampPaths(arena.allocator(), &list, "src/vendor/zstrata", text);
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
    try std.testing.expectEqualStrings("src/vendor/zstrata/vulkan/vk.xml", list.items[0]);
    try std.testing.expect(!contains(list.items, "src/vendor/zstrata/extra.csv"));
}

test "isCodeOrDocument: code and documents pass, data does not" {
    try std.testing.expect(isCodeOrDocument("src/root.zig"));
    try std.testing.expect(isCodeOrDocument("neurons/shaders/nn_loss.comp"));
    try std.testing.expect(isCodeOrDocument("COPYING.LESSER"));
    try std.testing.expect(!isCodeOrDocument("test/golden/titanic3.csv"));
    try std.testing.expect(!isCodeOrDocument("neurons/docs/view/patches.json"));
    try std.testing.expect(!isCodeOrDocument("bench/arena/fig_light.png"));
}
