// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The one build of the model-training family (docs/FAMILY-MAP.md). Every path comes from
//! router.zig. Trees are always built; neurons, audit and compare only when this repository is
//! built itself. Nothing is fetched: zstrata is a folded copy (src/vendor/zstrata), its STAMP
//! checked by `zig build` and `zig build check`.

const std = @import("std");
const router = @import("router.zig");

/// Set by `-Dtest-list`: every test build uses test/list_runner.zig, which prints the test
/// names and runs nothing (W3: a move must keep every test name).
var list_runner: ?std.Build.Step.Compile.TestRunner = null;

/// b.addTest, with the name-listing runner when `-Dtest-list` is given.
fn addTest(b: *std.Build, options: std.Build.TestOptions) *std.Build.Step.Compile {
    var o = options;
    if (list_runner) |r| o.test_runner = r;
    return b.addTest(o);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    if (b.option(bool, "test-list", "Test steps print every test's name and run nothing (W3 name check)") orelse false)
        list_runner = .{ .path = b.path("test/list_runner.zig"), .mode = .simple };

    // The library; the CLI, the bench tools and the widecat/sz benches import it as `zarbor`.
    // The golden runner drives the CLI binary instead, and the microbenchmarks import at most src/pool.zig.
    const lib = b.addModule("zarbor", .{
        .root_source_file = b.path(part("zarbor").root),
        .target = target,
        .optimize = optimize,
    });
    withBase(b, lib, target, optimize, false);

    const mod = b.createModule(.{
        .root_source_file = b.path(program("zarbor").root),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zarbor", .module = lib }},
    });
    withBase(b, mod, target, optimize, false); // args, version: the family's syntax and number

    const exe = b.addExecutable(.{ .name = program("zarbor").binary, .root_module = mod });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run the zarbor CLI: train (GBDT, forest, linear), predict, blend, cv, tune, info").dependOn(&run.step);

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("test/trees/all.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zarbor", .module = lib }},
    });
    withBase(b, tests_mod, target, optimize, false);
    const tests = addTest(b, .{ .root_module = tests_mod });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run the trees' and the base modules' unit tests (test-all: every part's)");
    test_step.dependOn(&run_tests.step);
    // The base modules' tests (test/base/), reaching each module by name.
    const base_tests_mod = b.createModule(.{ .root_source_file = b.path("test/base/all.zig"), .target = target, .optimize = optimize });
    withBase(b, base_tests_mod, target, optimize, false);
    test_step.dependOn(&b.addRunArtifact(addTest(b, .{ .name = "base", .root_module = base_tests_mod })).step);
    // The folded copies (src/vendor/) keep their own inline tests: a test block is compiled only
    // from its own module, so each runs in a test build rooted at that module.
    for (router.base, baseSet(b, target, optimize, false).mods) |m, bm| {
        if (!std.mem.startsWith(u8, m.root, "src/vendor/")) continue;
        const base_test = addTest(b, .{ .name = b.fmt("base-{s}", .{m.name}), .root_module = bm });
        test_step.dependOn(&b.addRunArtifact(base_test).step);
    }
    // Limits: about six times how long the part's tests take after a one-line change (measured
    // 2026-12-02: trees 10.4 s, neurons 25.5 s, audit 1.4 s; audit keeps its original 30 s).
    b.step("mutate", "Mutation check: zig build mutate -- <file> <old> <new> <label> (paths from the root)").dependOn(mutateRun(b, target, optimize, "test", 60, "."));

    // KNOWN ISSUE (2026-12-17), patch in progress upstream: ThreadSanitizer can report false races
    // on large buffers that grow. Zig 0.17.1's bundled libtsan (LLVM 22) does not intercept mremap.
    // LLVM fixed it (llvm/llvm-project#230705, PR #230707, merged 2026-12-03); we wait for a Zig
    // release that ships it, then rerun provenance lab/tsan. Details: provenance finding F47.
    // The unit tests under ThreadSanitizer, which reports data races at run time. Needs LLVM (the
    // self-hosted x86 backend does not instrument), libc, and an explicit linux-gnu target: the
    // native one compiles libtsan against /usr/include, which lacks the kernel headers here, while
    // an explicit target uses the copies bundled with Zig. Run before committing threaded changes.
    const tsan_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const tsan_lib = b.createModule(.{
        .root_source_file = b.path(part("zarbor").root),
        .target = tsan_target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    withBase(b, tsan_lib, tsan_target, optimize, true);
    const tsan_mod = b.createModule(.{
        .root_source_file = b.path("test/trees/all.zig"),
        .target = tsan_target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{.{ .name = "zarbor", .module = tsan_lib }},
    });
    withBase(b, tsan_mod, tsan_target, optimize, true);
    const tsan_tests = addTest(b, .{ .root_module = tsan_mod, .use_llvm = true });
    b.step("test-tsan", "Run unit tests under ThreadSanitizer (data races)").dependOn(&b.addRunArtifact(tsan_tests).step);

    // The router as a module, so programs find data locations when they run (an environment
    // variable then takes effect at once: the build's configuration is cached by content and
    // would not see it change).
    const router_mod = b.createModule(.{ .root_source_file = b.path("router.zig"), .target = target, .optimize = optimize });

    // End-to-end regression fence: the CLI on real data vs its expected outputs. Both live in the
    // data folder's fixtures (router.zig: not in git); the data file's sha256 is checked first.
    const golden = b.addExecutable(.{ .name = "golden", .root_module = b.createModule(.{
        .root_source_file = b.path("test/golden/golden.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "router", .module = router_mod }},
    }) });
    const run_golden = b.addRunArtifact(golden);
    run_golden.addArtifactArg(exe);
    _ = run_golden.addOutputDirectoryArg("scratch");
    run_golden.has_side_effects = true;
    run_golden.addPassthruArgs();
    b.step("golden", "Compare CLI output with the fixtures' expected outputs (-- --update to re-baseline)")
        .dependOn(&run_golden.step);

    // Compile everything without running it, so no file escapes the compiler; and check the
    // family's five rules (tools/rules.zig: imports by name across parts, no secrets in
    // router.zig, no data in git, tests only in test/).
    const check = b.step("check", "Compile every artifact, test and benchmark; check the family's rules");
    const rules_mod = b.createModule(.{ .root_source_file = b.path(router.family_tools.rules), .target = b.graph.host, .optimize = .Debug });
    const run_rules = b.addRunArtifact(b.addExecutable(.{ .name = "rules", .root_module = rules_mod }));
    run_rules.setCwd(b.path("."));
    run_rules.has_side_effects = true;
    b.step("rules", "Check the family's rules: imports by name across parts, router free of secrets, no data in git, tests in test/").dependOn(&run_rules.step);
    check.dependOn(&run_rules.step);
    // The rules' tests (test/tools/) reach tools/rules.zig as the module `rules`.
    const rules_tests_mod = b.createModule(.{ .root_source_file = b.path("test/tools/all.zig"), .target = b.graph.host, .optimize = .Debug, .imports = &.{.{ .name = "rules", .module = rules_mod }} });
    check.dependOn(&b.addRunArtifact(addTest(b, .{ .root_module = rules_tests_mod })).step);
    check.dependOn(&exe.step);
    check.dependOn(&tests.step);
    check.dependOn(&golden.step);

    // Cost prototype for widening the bin type; see docs/archive/wide-categoricals.md.
    const wc = b.addExecutable(.{ .name = "widecat", .root_module = b.createModule(.{
        .root_source_file = b.path("bench/widecat.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zarbor", .module = lib }},
    }) });
    const sz = b.addExecutable(.{ .name = "sz", .root_module = b.createModule(.{
        .root_source_file = b.path("bench/sz.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zarbor", .module = lib }},
    }) });
    b.step("bench-sz", "Print hot struct sizes").dependOn(&b.addRunArtifact(sz).step);
    check.dependOn(&sz.step);
    check.dependOn(&wc.step);

    b.step("bench-widecat", "Measure what a wide categorical column costs")
        .dependOn(&b.addRunArtifact(wc).step);

    // Benchmark glue in Zig (bench/tools.zig; replaces the non-baseline Python/shell).
    const tools_paths = b.addOptions();
    tools_paths.addOption([]const u8, "root", b.root.toString(b.allocator) catch @panic("OOM"));
    const tools_mod = b.createModule(.{
        .root_source_file = b.path("bench/tools.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "zarbor", .module = lib }, .{ .name = "router", .module = router_mod } },
    });
    tools_mod.addOptions("tools_paths", tools_paths);
    withBase(b, tools_mod, target, optimize, false); // version
    const tools = b.addExecutable(.{ .name = "tools", .root_module = tools_mod });
    check.dependOn(&tools.step);
    b.installArtifact(tools);
    const run_tools = b.addRunArtifact(tools);
    run_tools.addPassthruArgs();
    b.step("tools", "Benchmark glue: `zig build tools -- summarise|figure|grid|controls|solver-stress ...`").dependOn(&run_tools.step);

    // Seeded tables for training and timing, pure or from a real table (bench/gentable.zig).
    const gen_mod = b.createModule(.{
        .root_source_file = b.path("bench/gentable.zig"),
        .target = target,
        .optimize = optimize,
    });
    withBase(b, gen_mod, target, optimize, false);
    const gen = b.addExecutable(.{ .name = "bench-gentable", .root_module = gen_mod });
    check.dependOn(&gen.step);
    b.installArtifact(gen);
    const run_gen = b.addRunArtifact(gen);
    run_gen.addPassthruArgs();
    b.step("bench-gentable", "Write a seeded table to stdout: -- [--rows=N] [--seed=N] [--from=TABLE --label=COLUMN [--drop=COLUMN]... [--swap=F] [--mix=F]]").dependOn(&run_gen.step);

    // Standalone microbenchmarks, each answering one recorded question (see its header).
    const zstrata_mod = baseModule(b, "zstrata", target, optimize);
    const micro = [_]struct { step: []const u8, file: []const u8, desc: []const u8, libc: bool = false, pool: bool = false }{
        .{ .step = "bench-barrier", .file = "bench/barrier.zig", .desc = "What one parallel region costs", .pool = true },
        .{ .step = "bench-binshape", .file = "bench/binshape.zig", .desc = "Histogram bin shape at real feature widths" },
        .{ .step = "bench-exp", .file = "bench/expbench.zig", .desc = "sigmoid: @exp vs glibc expf vs vector 2^x", .libc = true },
        .{ .step = "bench-hist", .file = "bench/histbench.zig", .desc = "Histogram accumulation kernel variants" },
        .{ .step = "bench-layout", .file = "bench/layoutbench.zig", .desc = "Uniform stride vs packed per-feature offsets" },
    };
    for (micro) |m| {
        const micro_mod = b.createModule(.{ .root_source_file = b.path(m.file), .target = target, .optimize = optimize, .link_libc = m.libc });
        if (m.pool) micro_mod.addImport("zstrata", zstrata_mod);
        const exe_m = b.addExecutable(.{ .name = m.step, .root_module = micro_mod });
        check.dependOn(&exe_m.step);
        b.step(m.step, m.desc).dependOn(&b.addRunArtifact(exe_m).step);
    }

    // The folded zstrata copy is as zstrata made it (src/vendor/zstrata/stamp.zig): an edited
    // copy fails the build; a copy behind zstrata's lib/ gets a notice.
    const stamp = @import("zstrata").addStampCheckDir(b, b.path(zstrataDir()));
    b.getInstallStep().dependOn(stamp);
    check.dependOn(stamp);

    // The other parts, only when this repository is built itself.
    if (b.isRoot()) {
        const test_all = b.step("test-all", "Run every part's unit tests (trees, neurons, audit)");
        test_all.dependOn(test_step);
        neurons(b, target, optimize, check, test_all, router_mod);
        audit(b, target, optimize, check, test_all);
        compare(b, target, optimize, check, test_all, router_mod);

        // Every fence in one step (D8): every part's tests, the golden cases, the capability gate
        // and the family's rules. test-tsan stays separate (its old false alarms).
        const check_all = b.step("check-all", "Every fence: test-all, golden, neurons-capability, rules");
        check_all.dependOn(test_all);
        check_all.dependOn(&run_golden.step);
        check_all.dependOn(&run_rules.step);
        const cap = b.top_level_steps.get("neurons-capability") orelse @panic("build.zig: neurons-capability is missing");
        check_all.dependOn(&cap.step);
    }
}

/// The module, program of a part, from the router; a missing name is a mistake in this file.
fn part(name: []const u8) router.Module {
    return router.module(name) orelse @panic("router.zig has no module of that name");
}

fn program(name: []const u8) router.Program {
    for (router.programs) |p| if (std.mem.eql(u8, p.part, name)) return p;
    @panic("router.zig has no program for that part");
}

/// The trees' module at another optimize mode or target (neurons' experiments and capability are
/// always ReleaseFast; audit's thread-sanitizer tests instrument it).
fn zarborModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, tsan: bool) *std.Build.Module {
    const m = b.createModule(.{
        .root_source_file = b.path(part("zarbor").root),
        .target = target,
        .optimize = optimize,
        .link_libc = if (tsan) true else null,
        .sanitize_thread = if (tsan) true else null,
    });
    withBase(b, m, target, optimize, tsan);
    return m;
}

/// The base modules (router.zig `base`) for one target, optimize mode and sanitizer setting,
/// made once and shared: a file may belong to only one module in a compilation, so every module
/// of a compilation must import the same instance of each base module.
const BaseSet = struct {
    arch: std.Target.Cpu.Arch,
    os: std.Target.Os.Tag,
    abi: std.Target.Abi,
    optimize: std.lang.Optimize,
    tsan: bool,
    mods: [router.base.len]*std.Build.Module,
};
var base_sets: std.ArrayList(BaseSet) = .empty;

fn baseSet(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, tsan: bool) BaseSet {
    const t = target.result;
    for (base_sets.items) |s| {
        if (s.arch == t.cpu.arch and s.os == t.os.tag and s.abi == t.abi and s.optimize == optimize and s.tsan == tsan) return s;
    }
    var s: BaseSet = .{ .arch = t.cpu.arch, .os = t.os.tag, .abi = t.abi, .optimize = optimize, .tsan = tsan, .mods = undefined };
    for (router.base, 0..) |m, i| {
        const mod = b.createModule(.{
            .root_source_file = b.path(m.root),
            .target = target,
            .optimize = optimize,
            .link_libc = if (tsan) true else null,
            .sanitize_thread = if (tsan) true else null,
        });
        // The base module `version` reads the number and commit the build fills in (D8).
        if (std.mem.eql(u8, m.name, "version")) mod.addImport("build_info", buildInfo(b));
        // A base module uses only base modules listed before it.
        for (m.uses) |u| {
            const j = for (router.base[0..i], 0..) |e, k| {
                if (std.mem.eql(u8, e.name, u)) break k;
            } else std.debug.panic("router.zig: base module {s} uses {s}, which is not listed before it", .{ m.name, u });
            mod.addImport(u, s.mods[j]);
        }
        s.mods[i] = mod;
    }
    base_sets.append(b.allocator, s) catch @panic("OOM");
    return s;
}

/// The family's version (build.zig.zon) and the commit it was built from, for the base module
/// `version`; one options module for the whole build.
var build_info_mod: ?*std.Build.Module = null;
fn buildInfo(b: *std.Build) *std.Build.Module {
    if (build_info_mod) |m| return m;
    const o = b.addOptions();
    o.addOption([]const u8, "version", @import("build.zig.zon").version);
    o.addOption([]const u8, "commit", gitDescribe(b));
    build_info_mod = o.createModule();
    return build_info_mod.?;
}

/// One base module (router.zig `base`) by name, from the shared set (no sanitizer).
fn baseModule(b: *std.Build, name: []const u8, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Module {
    const s = baseSet(b, target, optimize, false);
    for (router.base, s.mods) |m, bm| {
        if (std.mem.eql(u8, m.name, name)) return bm;
    }
    std.debug.panic("router.zig has no base module {s}", .{name});
}

/// The folded zstrata copy's folder: where router.zig's base module `zstrata` has its root.
fn zstrataDir() []const u8 {
    for (router.base) |m| if (std.mem.eql(u8, m.name, "zstrata")) return std.Io.Dir.path.dirname(m.root).?;
    @panic("router.zig has no base module zstrata");
}

/// zstrata's Vulkan layer (`gpu`) from the folded copy, with its bindings, on the same `zstrata`
/// module instance as the rest of the compilation (a file may belong to one module only).
fn gpuModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Module {
    const vulkan = b.createModule(.{
        .root_source_file = b.path(b.fmt("{s}/vulkan/vk.zig", .{zstrataDir()})),
        .target = target,
        .optimize = optimize,
    });
    return b.createModule(.{
        .root_source_file = b.path(b.fmt("{s}/gpu.zig", .{zstrataDir()})),
        .target = target,
        .optimize = optimize,
        // libc so std.DynLib uses the system loader (dlopen) to open libvulkan.
        .link_libc = true,
        .imports = &.{ .{ .name = "vulkan", .module = vulkan }, .{ .name = "zstrata", .module = baseModule(b, "zstrata", target, optimize) } },
    });
}

/// Makes every base module importable by name from `mod`.
fn withBase(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, tsan: bool) void {
    const s = baseSet(b, target, optimize, tsan);
    for (router.base, s.mods) |m, bm| mod.addImport(m.name, bm);
}

/// A step of a part: `<part>-<name>` (`neurons-capability`, `audit-test`).
fn step(b: *std.Build, prefix: []const u8, name: []const u8, desc: []const u8) *std.Build.Step {
    return b.step(b.fmt("{s}-{s}", .{ prefix, name }), desc);
}

// ---- neurons ------------------------------------------------------------------------------

/// The measuring tools in neurons/experiments/, one executable each.
const experiments = [_]struct { name: []const u8, what: []const u8, args: []const u8 }{
    .{ .name = "allchallenges", .what = "every challenge through the runner", .args = "[--cpu]" },
    .{ .name = "gradients", .what = "each knob swept against every challenge; matrix; combined settings", .args = "[KNOB | matrix | combo [--dry]]" },
    .{ .name = "shapeproof", .what = "do patch shapes help?", .args = "[--dropout] [--dry]" },
    .{ .name = "hubgroups", .what = "a learned hub over chosen groups of rows (key=COLUMN[/STOP]): what does it find? Each record also says where it is wrong", .args = "TABLE.csv LABEL --runs=DIR [--key=COLUMN[/STOP]]... [--arch=...] [--fold_seed=N] [--drop=COLUMN]... [--dry]" },
    .{ .name = "shapes", .what = "network shapes on a raw table, each with a run record: does shape change what it relies on?", .args = "TABLE.csv LABEL --runs=DIR [--dry]" },
    .{ .name = "blocksweep", .what = "block size and batch sweeps", .args = "[size|batch] [--plain|--cpu]" },
    .{ .name = "blockspeed", .what = "time per step of blocks: one thread, the pool, the card; volumes", .args = "[fill | profile | volume]" },
    .{ .name = "selfplay", .what = "self-play rounds on tic-tac-toe, graded by the oracle", .args = "[--window=N] [--games=N] [--explore=F] [--lambda=F] [--seeds=N] [--ratchet] [--dry]" },
    .{ .name = "placecost", .what = "a learned cost model for placement", .args = "collect N | repeat N | fit" },
    .{ .name = "volshape", .what = "does the shape of a stack of boards matter? (3D Life)", .args = "[focus | transfer] [--dry]" },
    .{ .name = "volwindow", .what = "which 3D window learns which 3D rule", .args = "[--dry]" },
    .{ .name = "volhub", .what = "does a hub help? local cube, cube + hub, two blocks + hubs, a wall on rules that need the whole volume", .args = "[--dry]" },
    .{ .name = "timestack", .what = "time as the third axis: the next board from the last three, as depth or as channels", .args = "[--dry]" },
    .{ .name = "tablecv", .what = "a network on a raw table (text, empty fields), scored on the five parts zarbor's cv uses, with its own-rows score beside; each record also says where it is wrong", .args = "TABLE.csv LABEL [--fold_seed=N] [--drop=COLUMN]... [--bins=N] [--fourier=N] [--errors=off] [--dry]" },
    .{ .name = "goebel", .what = "the Goebel strip packing from scored parts", .args = "[OUT.csv | formula OUT.csv]" },
};

fn neurons(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, check: *std.Build.Step, test_all: *std.Build.Step, router_mod: *std.Build.Module) void {
    const dir = std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(part("neurons").root).?).?; // neurons/src/root.zig -> neurons
    // The library at the chosen mode, and at ReleaseFast for the experiments and the capability
    // gate (nothing is measured in Debug).
    const mod = neuronsModule(b, target, optimize, true);
    const fast = neuronsModule(b, target, .ReleaseFast, false);

    const prog = program("neurons");
    const exe_mod = b.createModule(.{
        .root_source_file = b.path(prog.root),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zneuro", .module = mod },
        },
    });
    withBase(b, exe_mod, target, optimize, false); // args: the family's one argument syntax
    const exe = b.addExecutable(.{ .name = prog.binary, .root_module = exe_mod });
    b.installArtifact(exe);
    check.dependOn(&exe.step);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    // A Debug build turns validation on: find the layer as the tests do.
    useLocalLayers(b, run);
    step(b, "neurons", "run", "Run zneuro").dependOn(&run.step);

    // Experiments: measurements recorded in neurons/docs/history and the archived plans. Always ReleaseFast. They find
    // neurons/docs/history through `build_options.repo_root`, wherever they are run from.
    const options = b.addOptions();
    const repo_root = b.root.root_dir.handle.realPathFileAlloc(b.graph.io, dir, b.graph.arena) catch @panic("neurons: cannot resolve its folder");
    options.addOption([]const u8, "repo_root", repo_root);
    // The router: histories and page data go to the data folder's results, found when a tool runs.
    const exp_imports: []const std.Build.Module.Import = &.{
        .{ .name = "zneuro", .module = fast },
        .{ .name = "build_options", .module = options.createModule() },
        .{ .name = "router", .module = router_mod },
    };
    // Every tool is installed, not run by the build: run zig-out/bin/NAME so its output streams.
    // `zig build neurons-NAME` builds one; `zig build neurons-experiments` all.
    const all_experiments = step(b, "neurons", "experiments", "Build every neurons experiment without running any (zig-out/bin)");
    for (experiments) |e| {
        const tool_mod = b.createModule(.{ .root_source_file = b.path(b.fmt("{s}/experiments/{s}.zig", .{ dir, e.name })), .target = target, .optimize = .ReleaseFast, .imports = exp_imports });
        withBase(b, tool_mod, target, .ReleaseFast, false); // args: the family's one argument syntax
        const tool = b.addExecutable(.{ .name = e.name, .root_module = tool_mod });
        const install = b.addInstallArtifact(tool, .{});
        step(b, "neurons", e.name, b.fmt("Build: {s} (run zig-out/bin/{s} {s})", .{ e.what, e.name, e.args })).dependOn(&install.step);
        all_experiments.dependOn(&install.step);
    }

    // The tests (test/neurons/) reach the library as `zneuro` and the experiments as one module,
    // `experiments` (experiments/experiments.zig).
    const exp_mod = b.createModule(.{ .root_source_file = b.path(b.fmt("{s}/experiments/experiments.zig", .{dir})), .target = target, .optimize = optimize, .imports = &.{
        .{ .name = "zneuro", .module = mod },
        .{ .name = "build_options", .module = options.createModule() },
        .{ .name = "router", .module = router_mod },
    } });
    withBase(b, exp_mod, target, optimize, false); // args, as the experiments use it
    const tests_mod = b.createModule(.{ .root_source_file = b.path("test/neurons/all.zig"), .target = target, .optimize = optimize, .imports = &.{
        .{ .name = "zneuro", .module = mod },
        .{ .name = "experiments", .module = exp_mod },
        .{ .name = "zarbor", .module = mod.import_table.get("zarbor").? },
    } });
    withBase(b, tests_mod, target, optimize, false);
    const neurons_tests = addTest(b, .{ .root_module = tests_mod });
    // GPU tests open the real card and skip when there is none. In Debug the validation layer is
    // used when it can be found.
    const tests = b.addRunArtifact(neurons_tests);
    useLocalLayers(b, tests);
    const test_step = step(b, "neurons", "test", "Run neurons' unit tests (library and experiments)");
    test_step.dependOn(&tests.step);
    test_all.dependOn(test_step);
    step(b, "neurons", "mutate", "Mutation check: zig build neurons-mutate -- <file> <old> <new> <label> (paths below neurons/)").dependOn(mutateRun(b, target, optimize, "neurons-test", 150, dir));
    check.dependOn(&neurons_tests.step);

    // The capability gate: what neurons is measured to do (test/neurons/capability.zig).
    const cap = addTest(b, .{ .root_module = b.createModule(.{
        .root_source_file = b.path("test/neurons/capability.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "zneuro", .module = fast }},
    }) });
    const run_cap = b.addRunArtifact(cap);
    run_cap.has_side_effects = true;
    step(b, "neurons", "capability", "The capability gate: train real problems, check measured abilities (ReleaseFast)").dependOn(&run_cap.step);
}

/// The neurons module (pool, Vulkan layer, compiled shaders) at one optimize mode; `public`
/// exports it as `zneuro`.
fn neuronsModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, public: bool) *std.Build.Module {
    const n = part("neurons");
    const opts: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path(n.root),
        .target = target,
        .optimize = optimize,
        .link_libc = n.libc,
        .imports = &.{
            .{ .name = "gpu", .module = gpuModule(b, target, optimize) },
            // zarbor reads tables (text, quotes, empty fields) and deals folds: neurons/src/table/table.zig.
            .{ .name = "zarbor", .module = zarborModule(b, target, optimize, false) },
        },
    };
    const mod = if (public) b.addModule("zneuro", opts) else b.createModule(opts);
    withBase(b, mod, target, optimize, false); // record (the run-record reader), and the rest of base
    for (router.repo_files.shaders) |name| {
        mod.addAnonymousImport(b.fmt("{s}.spv", .{name}), .{ .root_source_file = compileShader(b, name) });
    }
    return mod;
}

/// <shader_dir>/<name>.comp -> SPIR-V with glslc from `$VKPREFIX/bin` (default: the per-user
/// shaderc at `%USERPROFILE%\.local\shaderc` on Windows, `~/.local/vulkan/usr` elsewhere).
fn compileShader(b: *std.Build, name: []const u8) std.Build.LazyPath {
    const env = &b.graph.environ_map;
    const windows = b.graph.host.result.os.tag == .windows;
    const prefix = env.get("VKPREFIX") orelse if (windows)
        b.fmt("{s}/.local/shaderc", .{env.get("USERPROFILE") orelse @panic("set VKPREFIX to find glslc")})
    else
        b.fmt("{s}/.local/vulkan/usr", .{env.get("HOME") orelse @panic("set VKPREFIX to find glslc")});
    const glslc = b.addSystemCommand(&.{ b.fmt("{s}/bin/{s}", .{ prefix, if (windows) "glslc.exe" else "glslc" }), "--target-env=vulkan1.3", "-O", "-o" });
    const spv = glslc.addOutputFileArg(b.fmt("{s}.spv", .{name}));
    glslc.addFileArg(b.path(b.fmt("{s}/{s}.comp", .{ router.repo_files.shader_dir, name })));
    // The shared include: without this, editing it left stale shaders in
    // the cache (found when new activations failed only on the card).
    glslc.addFileInput(b.path(router.repo_files.shader_include));
    return spv;
}

/// Lets the tests find the validation layer in the per-user folder (`$VKLAYERS` overrides).
fn useLocalLayers(b: *std.Build, run: *std.Build.Step.Run) void {
    const env = &b.graph.environ_map;
    if (env.get("VKLAYERS")) |layers| {
        run.setEnvironmentVariable("VK_ADD_LAYER_PATH", layers);
    } else if (b.graph.host.result.os.tag == .windows) {
        if (env.get("USERPROFILE")) |home| run.setEnvironmentVariable("VK_ADD_LAYER_PATH", b.fmt("{s}/.local/vk-layers", .{home}));
    }
}

// ---- audit --------------------------------------------------------------------------------

fn audit(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, check: *std.Build.Step, test_all: *std.Build.Step) void {
    const a = part("audit");
    const dir = std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(a.root).?).?; // audit/src/main.zig -> audit
    // zarbor trains M5's train-vs-test classifier; zstrata (a base module) supplies the radix sorts.
    const mod = b.createModule(.{
        .root_source_file = b.path(a.root),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zarbor", .module = zarborModule(b, target, optimize, false) }},
    });
    withBase(b, mod, target, optimize, false); // zsift (audit's own copy is gone), zstrata
    const prog = program("audit");
    const exe = b.addExecutable(.{ .name = prog.binary, .root_module = mod });
    b.installArtifact(exe);
    check.dependOn(&exe.step);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    step(b, "audit", "run", "Audit (and optionally clean) a dataset's CSV files").dependOn(&run.step);

    // The tests (test/audit/) reach audit's files as one module, `audit` (audit/src/audit.zig).
    const tests = addTest(b, .{ .root_module = auditTests(b, dir, target, optimize, mod.import_table.get("zarbor").?, false) });
    check.dependOn(&tests.step);
    const test_step = step(b, "audit", "test", "Run audit's unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    test_all.dependOn(test_step);

    // The unit tests under ThreadSanitizer (M5 trains on zarbor's thread pool). Needs LLVM, libc
    // and an explicit linux-gnu target. zarbor is instrumented too.
    const tsan_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const tsan_zarbor = zarborModule(b, tsan_target, optimize, true);
    const tsan_tests = addTest(b, .{ .root_module = auditTests(b, dir, tsan_target, optimize, tsan_zarbor, true), .use_llvm = true });
    step(b, "audit", "test-tsan", "Run audit's unit tests under ThreadSanitizer (data races)").dependOn(&b.addRunArtifact(tsan_tests).step);

    step(b, "audit", "mutate", "Mutation check: zig build audit-mutate -- <file> <old> <new> <label> (paths below audit/)").dependOn(mutateRun(b, target, optimize, "audit-test", 30, dir));
}

/// audit's test build (test/audit/all.zig): its files as the module `audit`, zarbor, the base modules.
fn auditTests(b: *std.Build, dir: []const u8, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, zarbor: *std.Build.Module, tsan: bool) *std.Build.Module {
    const lib = b.createModule(.{
        .root_source_file = b.path(b.fmt("{s}/src/audit.zig", .{dir})),
        .target = target,
        .optimize = optimize,
        .link_libc = if (tsan) true else null,
        .sanitize_thread = if (tsan) true else null,
        .imports = &.{.{ .name = "zarbor", .module = zarbor }},
    });
    withBase(b, lib, target, optimize, tsan);
    const m = b.createModule(.{
        .root_source_file = b.path("test/audit/all.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = if (tsan) true else null,
        .sanitize_thread = if (tsan) true else null,
        .imports = &.{ .{ .name = "audit", .module = lib }, .{ .name = "zarbor", .module = zarbor } },
    });
    withBase(b, m, target, optimize, tsan);
    return m;
}

/// compare: reads run records through base modules only; no engine and no third-party code is
/// linked (plans/zarbor/PLAN.md section 8, F3).
fn compare(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, check: *std.Build.Step, test_all: *std.Build.Step, router_mod: *std.Build.Module) void {
    const c = part("compare");
    const dir = std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(c.root).?).?; // compare/src/main.zig -> compare
    // The router: where the family's runs folder is, found when the program runs.
    const mod = b.createModule(.{ .root_source_file = b.path(c.root), .target = target, .optimize = optimize, .imports = &.{.{ .name = "router", .module = router_mod }} });
    withBase(b, mod, target, optimize, false);
    const exe = b.addExecutable(.{ .name = program("compare").binary, .root_module = mod });
    b.installArtifact(exe);
    check.dependOn(&exe.step);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    step(b, "compare", "run", "Compare engines on the same table and folds, from run records").dependOn(&run.step);

    // The tests (test/compare/) reach compare's files as one module, `compare` (compare/src/compare.zig).
    const lib = b.createModule(.{ .root_source_file = b.path(b.fmt("{s}/src/compare.zig", .{dir})), .target = target, .optimize = optimize, .imports = &.{.{ .name = "router", .module = router_mod }} });
    withBase(b, lib, target, optimize, false);
    const tests_mod = b.createModule(.{ .root_source_file = b.path("test/compare/all.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "compare", .module = lib }} });
    withBase(b, tests_mod, target, optimize, false);
    const tests = addTest(b, .{ .root_module = tests_mod });
    check.dependOn(&tests.step);
    const test_step = step(b, "compare", "test", "Run compare's unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    test_all.dependOn(test_step);

    step(b, "compare", "mutate", "Mutation check: zig build compare-mutate -- <file> <old> <new> <label> (paths below compare/)").dependOn(mutateRun(b, target, optimize, "compare-test", 30, dir));
}

/// The mutation check (router.zig `family_tools.mutate`) for one part: break one line of a file
/// below `cwd`, run `test_step` for at most `limit_seconds`, restore the file.
fn mutateRun(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, test_step: []const u8, limit_seconds: u32, cwd: []const u8) *std.Build.Step {
    const exe = b.addExecutable(.{ .name = "mutate", .root_module = b.createModule(.{
        .root_source_file = b.path(router.family_tools.mutate),
        .target = target,
        .optimize = optimize,
    }) });
    const run = b.addRunArtifact(exe);
    run.setCwd(b.path(cwd));
    run.addArgs(&.{ test_step, b.fmt("{d}", .{limit_seconds}) });
    run.addPassthruArgs();
    return &run.step;
}

/// `git describe --always --dirty` of the source tree, or "unknown" (a fetched package has no
/// .git; git may be missing).
fn gitDescribe(b: *std.Build) []const u8 {
    var code: u8 = 0;
    const out = b.runAllowFail(&.{ "git", "-C", b.root.root_dir.path orelse ".", "describe", "--always", "--dirty" }, &code, .ignore) catch return "unknown";
    const trimmed = std.mem.trim(u8, out, " \r\n");
    return if (code == 0 and trimmed.len != 0) trimmed else "unknown";
}
