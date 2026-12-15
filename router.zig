// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The router: where everything in the model-training family lives (docs/FAMILY-MAP.md). The
//! one file to change when something moves. `build.zig` reads it to make every module, and code
//! may import it as `router` to find data.
//!
//! Four sections: our modules, third-party code, files in the repository that are code but not
//! Zig, and locations of data outside the repository.
//!
//! Never in this file: passwords, tokens, keys, email addresses, user names or absolute home
//! paths. A secret is named only by the environment variable that points to it.
//! `zig build check` enforces this.
//!
//! Plain data only (no `std.Build`), so the build script and the programs read the same table.

const std = @import("std");

/// One of our modules: its import name, its root file (relative to the repository root), and the
/// modules of ours and of third parties it may import. The family has one version, in
/// build.zig.zon (base module `version`).
pub const Module = struct {
    name: []const u8,
    root: []const u8,
    /// Our modules it imports by name.
    uses: []const []const u8 = &.{},
    /// Third-party modules it imports by name (see `third_party`).
    third_party: []const []const u8 = &.{},
    /// Links libc (the GPU loader needs it).
    libc: bool = false,
    what: []const u8,
};

/// The base: model-agnostic modules every part may import by name (docs/FAMILY-MAP.md "Base
/// modules"). Each imports only `std` and the base modules in its `uses`, listed earlier here.
/// F2 fills it one module at a time.
pub const base = [_]Module{
    .{ .name = "zstrata", .root = "src/vendor/zstrata/lib.zig", .what = "the zstrata library (folded copy, third_party below): the thread pool, the radix sorts and f32Key, SIMD, host; one copy for every part" },
    .{ .name = "inspect", .root = "src/base/inspect.zig", .what = "permutation importance and sampling SHAP for any model, asked only through its predictions" },
    .{ .name = "zsift", .root = "src/vendor/zsift/csv.zig", .what = "the vendored CSV parser (third_party below), one copy for every part" },
    .{ .name = "csv", .root = "src/base/csv.zig", .uses = &.{ "zstrata", "zsift" }, .what = "reading a CSV into typed columns (numeric, categorical, missing), in parallel on zsift" },
    .{ .name = "metric", .root = "src/base/metric.zig", .uses = &.{"zstrata"}, .what = "scoring predictions against answers for any model (D4): AUC, log loss, accuracy, RMSE and the rest, weighted or not" },
    .{ .name = "profile", .root = "src/base/profile.zig", .uses = &.{ "zstrata", "csv" }, .what = "what is in a loaded table: per-column counts, quartiles and far values, and the report `zarbor profile` prints (one rule with audit's statistics: LATER-PROFILE)" },
    .{ .name = "bins", .root = "src/base/bins.zig", .what = "equal-count bins that keep tied values together (cut points); one rule for neurons' encoding and the error map" },
    .{ .name = "errors", .root = "src/base/errors.zig", .uses = &.{"bins"}, .what = "where a model is wrong: out-of-fold mistakes grouped by column, pair or key, each measured against chance (bunching, moving together)" },
    .{ .name = "folds", .root = "src/base/folds.zig", .what = "dealing rows into folds: stratified, plain, or by group; one dealer, so every engine gets the same folds" },
    .{ .name = "record", .root = "src/base/record.zig", .uses = &.{"csv"}, .what = "run records: the format, the writer, the index, and reading a record back (docs/runs.md)" },
    .{ .name = "args", .root = "src/base/args.zig", .what = "the family's one argument syntax (F5): positionals and `--key=value`, a flag is `--key`; every program parses with it" },
    .{ .name = "version", .root = "src/base/version.zig", .what = "the family's one version (D8, build.zig.zon) and build commit: every program's `--version`, every run record's version" },
    .{ .name = "errmap", .root = "src/base/errmap.zig", .uses = &.{ "zstrata", "csv", "errors", "record" }, .what = "the error map from run records: the report, errors.csv and the heatmap page (errors_page.html beside it)" },
};

/// The parts of the family (docs/FAMILY-MAP.md "The family"). Base modules join in F2.
pub const modules = [_]Module{
    .{
        .name = "zarbor",
        .root = "src/root.zig",
        .what = "trees: gradient-boosted trees, random forest, linear; for now also the shared parts (csv, folds, records, inspection) until F2 moves them to base",
    },
    .{
        .name = "neurons",
        .root = "neurons/src/root.zig",
        .uses = &.{"zarbor"},
        .third_party = &.{"gpu"},
        .libc = true,
        .what = "neural networks on the CPU and the card; raw tables, hubs, the error map (moves to base in F2)",
    },
    .{
        .name = "audit",
        .root = "audit/src/main.zig",
        .uses = &.{"zarbor"},
        .what = "audits a dataset's CSV files before modelling: well-formed, signal, leaks, drift",
    },
    .{
        .name = "compare",
        .root = "compare/src/main.zig",
        .what = "every engine on the same table and folds, side by side, through run records: scores with a noise floor (F3; base modules only, no engine linked)",
    },
};

/// A program built from a module: its binary name and root file.
pub const Program = struct {
    part: []const u8,
    binary: []const u8,
    root: []const u8,
};

/// The command-line programs (one per part, decision D2). Binary names stay as they were until
/// F5 settles them.
pub const programs = [_]Program{
    .{ .part = "zarbor", .binary = "zarbor", .root = "src/cli/main.zig" },
    .{ .part = "neurons", .binary = "zneuro", .root = "neurons/src/cli/main.zig" },
    .{ .part = "audit", .binary = "zscour", .root = "audit/src/main.zig" },
    .{ .part = "compare", .binary = "compare", .root = "compare/src/main.zig" },
};

/// Tools of the whole family (not of one part). `rules`: the family's three rules, run by
/// `zig build check` and `zig build rules`.
pub const family_tools = .{
    .rules = "tools/rules.zig",
    // Break one line, run a part's tests, restore (`mutate`, `neurons-mutate`, `audit-mutate`).
    .mutate = "tools/mutate.zig",
};

/// Code we did not write.
pub const ThirdParty = struct {
    name: []const u8,
    what: []const u8,
    licence: []const u8,
    /// How it gets here: "vendored" (copied in) or "folded" (copied in by its own fold
    /// command, with a STAMP the build checks).
    how: []const u8,
    /// Where the copy is and which commit it is (a folded copy: its STAMP says).
    where: []const u8,
    modules: []const []const u8 = &.{},
};

pub const third_party = [_]ThirdParty{
    .{
        .name = "zstrata",
        .what = "the thread pool, radix sorts, SIMD and host helpers (base module zstrata) and the Vulkan layer with its bindings (module gpu, neurons only)",
        .licence = "LGPL-3.0-or-later (the Vulkan bindings: MIT and Apache-2.0, src/vendor/zstrata/vulkan/README.md)",
        .how = "folded",
        .where = "src/vendor/zstrata, folded from zstrata's lib/ (`zig build fold` there); version and commit in its STAMP, checked by every build (an edited copy fails it). Change it in zstrata and fold again, never here",
        .modules = &.{ "zstrata", "gpu" },
    },
    .{
        .name = "zsift",
        .what = "the CSV parser",
        .licence = "LGPL-3.0-or-later",
        .how = "vendored",
        .where = "src/vendor/zsift (commit a0e581c, after zsift v0.4 M5), base module zsift; audit's identical copy deleted in F2 (FAMILY-MAP duplicate #1)",
    },
};

/// Files in the repository that are code but not Zig.
pub const RepoFiles = struct {
    /// Compute shaders, `<dir>/<name>.comp`, each importable by neurons as `<name>.spv`.
    shader_dir: []const u8,
    shaders: []const []const u8,
    /// Included by every shader: a change to it must rebuild them all.
    shader_include: []const u8,
    /// The error map's page template (base errmap, `errors_page.html`, embedded by its source).
    error_page: []const u8,
    /// compare's page template (`compare/src/page.zig`, embedded by its source).
    compare_page: []const u8,
};

pub const repo_files: RepoFiles = .{
    .shader_dir = "neurons/shaders",
    .shaders = &.{ "axpy", "nn_forward", "nn_loss", "nn_grad_w", "nn_delta", "nn_adam", "nn_conv_forward", "nn_conv_grad_w", "nn_conv_grad_sum", "nn_conv_delta", "nn_conv_forward_narrow", "nn_conv_delta_narrow", "nn_conv_hub_mean", "nn_conv_hub_grad" },
    .shader_include = "neurons/shaders/nn_common.glsl",
    .error_page = "src/base/errors_page.html",
    .compare_page = "compare/src/compare_page.html",
};

/// A place for data outside the repository: a path below the data root, and the environment
/// variable that may point it elsewhere.
pub const Location = struct {
    name: []const u8,
    /// Below the data root (`data_root`).
    path: []const u8,
    env: []const u8,
    what: []const u8,
};

/// The data root: `~/` means the home directory of whoever runs the program. Overridden by
/// `data_root_env`. Never a git repository (zkaggle refuses to download into one).
pub const data_root = "~/workspace/zarbor-data";
pub const data_root_env = "ZARBOR_DATA";

pub const locations = [_]Location{
    .{ .name = "competitions", .path = "competitions", .env = "ZARBOR_COMPETITIONS", .what = "competitions as Kaggle gives them, never edited (zkaggle competitions pull)" },
    .{ .name = "work", .path = "work", .env = "ZARBOR_WORK", .what = "prepared tables, models and submissions, one folder per competition" },
    .{ .name = "runs", .path = "runs", .env = "ZARBOR_RUNS", .what = "run records (docs/runs.md)" },
    .{ .name = "results", .path = "results", .env = "ZARBOR_RESULTS", .what = "measurement histories, bench results, the data behind the result pages" },
    .{ .name = "fixtures", .path = "fixtures", .env = "ZARBOR_FIXTURES", .what = "test data and expected outputs the tests read (the golden test's)" },
    .{ .name = "archive", .path = "archive", .env = "ZARBOR_ARCHIVE", .what = "packed old work" },
};

/// Secrets are named, never stored: the environment variable that points to each.
pub const secrets = [_]struct { name: []const u8, env: []const u8, what: []const u8 }{
    .{ .name = "kaggle token", .env = "ZKAGGLE_TOKEN_FILE", .what = "a file holding the Kaggle API token (zkaggle reads it; nothing here does)" },
};

/// The folder of location `name` (one of `locations`): its own environment variable if set,
/// else the data root (`data_root_env`, else `data_root` with `~` as the home directory) joined
/// with its path. `env` is anything with `get(name) ?[]const u8` (the build's environment map, or
/// a program's). Caller frees.
pub fn locate(gpa: std.mem.Allocator, env: anytype, name: []const u8) ![]u8 {
    const loc = for (locations) |l| {
        if (eql(l.name, name)) break l;
    } else return error.UnknownLocation;
    if (env.get(loc.env)) |p| if (p.len > 0) return gpa.dupe(u8, p);
    const root = try dataRoot(gpa, env);
    defer gpa.free(root);
    return std.Io.Dir.path.join(gpa, &.{ root, loc.path });
}

/// The data root: `data_root_env` if set, else `data_root` with `~` expanded. Caller frees.
pub fn dataRoot(gpa: std.mem.Allocator, env: anytype) ![]u8 {
    if (env.get(data_root_env)) |p| if (p.len > 0) return gpa.dupe(u8, p);
    if (data_root.len >= 2 and data_root[0] == '~' and data_root[1] == '/') {
        const home = env.get("HOME") orelse env.get("USERPROFILE") orelse return error.NoHomeDirectory;
        return std.Io.Dir.path.join(gpa, &.{ home, data_root[2..] });
    }
    return gpa.dupe(u8, data_root);
}

/// The golden test's data, checked before every run (the fixtures are not in git).
pub const golden_fixture = .{
    .folder = "golden",
    .data_file = "titanic3.csv",
    .sha256 = "db6df9666818c69a753cd85d743e01502c8518b00579b6aada0d4fc5a66ccb9d",
};

/// The module with this name, or null.
pub fn module(name: []const u8) ?Module {
    for (modules) |m| if (eql(m.name, name)) return m;
    return null;
}

fn eql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x != y) return false;
    return true;
}
