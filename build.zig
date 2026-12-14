// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The one build of the model-training family (docs/FAMILY-MAP.md). Every path comes from
//! router.zig. Trees are always built; neurons and audit only when this repository is built
//! itself, so a package depending on zarbor for its trees never fetches zstrata.

const std = @import("std");
const router = @import("router.zig");

/// Which pool the name `pool` means (decision D3, LATER-D3 P1): `default` is today's split
/// (trees, base, audit on base's; neurons on zstrata's); `base` and `zstrata` put every part on one.
const PoolChoice = enum { default, base, zstrata };
var pool_choice: PoolChoice = .default;

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    pool_choice = b.option(PoolChoice, "pool", "D3 only: which pool every part uses (default: trees base, neurons zstrata)") orelse .default;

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

    // Version and commit for run records (src/record.zig): which build trained a model.
    const build_info = b.addOptions();
    build_info.addOption([]const u8, "version", @import("build.zig.zon").version);
    build_info.addOption([]const u8, "commit", gitDescribe(b));
    mod.addOptions("build_info", build_info);

    const exe = b.addExecutable(.{ .name = program("zarbor").binary, .root_module = mod });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run the zarbor CLI: train (GBDT, forest, linear), predict, blend, cv, tune, info").dependOn(&run.step);

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    withBase(b, tests_mod, target, optimize, false);
    const tests = b.addTest(.{ .root_module = tests_mod });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run the trees' and the base modules' unit tests (test-all: every part's)");
    test_step.dependOn(&run_tests.step);
    // A test block is compiled only from its own module, so each base module's inline tests run
    // in a test build rooted at that module (router.zig `base`), one per module.
    for (router.base, baseSet(b, target, optimize, false).mods) |m, bm| {
        const base_test = b.addTest(.{ .name = b.fmt("base-{s}", .{m.name}), .root_module = bm });
        test_step.dependOn(&b.addRunArtifact(base_test).step);
    }
    // Limits: about six times how long the part's tests take after a one-line change (measured
    // 2026-12-02: trees 10.4 s, neurons 25.5 s, audit 1.4 s; audit keeps its original 30 s).
    b.step("mutate", "Mutation check: zig build mutate -- <file> <old> <new> <label> (paths from the root)").dependOn(mutateRun(b, target, optimize, "test", 60, "."));

    // The unit tests under ThreadSanitizer, which reports data races at run time. Needs LLVM (the
    // self-hosted x86 backend does not instrument), libc, and an explicit linux-gnu target: the
    // native one compiles libtsan against /usr/include, which lacks the kernel headers here, while
    // an explicit target uses the copies bundled with Zig. Run before committing threaded changes.
    const tsan_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const tsan_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = tsan_target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    withBase(b, tsan_mod, tsan_target, optimize, true);
    const tsan_tests = b.addTest(.{ .root_module = tsan_mod, .use_llvm = true });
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
    // family's three rules (tools/rules.zig: imports by name across parts, no secrets in
    // router.zig, no data in git).
    const check = b.step("check", "Compile every artifact, test and benchmark; check the family's rules");
    const rules_mod = b.createModule(.{ .root_source_file = b.path(router.family_tools.rules), .target = b.graph.host, .optimize = .Debug });
    const run_rules = b.addRunArtifact(b.addExecutable(.{ .name = "rules", .root_module = rules_mod }));
    run_rules.setCwd(b.path("."));
    run_rules.has_side_effects = true;
    b.step("rules", "Check the family's rules: imports by name across parts, router free of secrets, no data in git").dependOn(&run_rules.step);
    check.dependOn(&run_rules.step);
    check.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = rules_mod })).step);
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
    b.step("bench-gentable", "Write a seeded table to stdout: -- [rows=N] [seed=N] [from=TABLE label=COLUMN [drop=COLUMN]... [swap=F] [mix=F]]").dependOn(&run_gen.step);

    // Standalone microbenchmarks, each answering one recorded question (see its header).
    const pool_mod = baseModule(b, "pool", target, optimize);
    const micro = [_]struct { step: []const u8, file: []const u8, desc: []const u8, libc: bool = false, pool: bool = false }{
        .{ .step = "bench-barrier", .file = "bench/barrier.zig", .desc = "What one parallel region costs", .pool = true },
        .{ .step = "bench-binshape", .file = "bench/binshape.zig", .desc = "Histogram bin shape at real feature widths" },
        .{ .step = "bench-exp", .file = "bench/expbench.zig", .desc = "sigmoid: @exp vs glibc expf vs vector 2^x", .libc = true },
        .{ .step = "bench-hist", .file = "bench/histbench.zig", .desc = "Histogram accumulation kernel variants" },
        .{ .step = "bench-layout", .file = "bench/layoutbench.zig", .desc = "Uniform stride vs packed per-feature offsets" },
    };
    for (micro) |m| {
        const micro_mod = b.createModule(.{ .root_source_file = b.path(m.file), .target = target, .optimize = optimize, .link_libc = m.libc });
        if (m.pool) micro_mod.addImport("pool", pool_mod);
        const exe_m = b.addExecutable(.{ .name = m.step, .root_module = micro_mod });
        check.dependOn(&exe_m.step);
        b.step(m.step, m.desc).dependOn(&b.addRunArtifact(exe_m).step);
    }

    // The other parts, only when this repository is built itself: their third-party code
    // (zstrata) is a lazy dependency, requested only here.
    if (b.isRoot()) {
        const test_all = b.step("test-all", "Run every part's unit tests (trees, neurons, audit)");
        test_all.dependOn(test_step);
        neurons(b, target, optimize, check, test_all, router_mod);
        audit(b, target, optimize, check, test_all);
        compare(b, target, optimize, check, test_all, router_mod);
        measureD3(b, target, optimize, check, pool_mod);
    }
}

/// Decision D3's measurements (docs/PLAN.md section 8, LATER-D3): base's pool and sorts against
/// zstrata's on the same jobs. A bench may import both; base never imports zstrata.
fn measureD3(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, check: *std.Build.Step, pool_mod: *std.Build.Module) void {
    const zstrata = zstrataDep(b, target, optimize) orelse return;
    // One program per pool, run in turn, base twice (the noise): two pools in one program
    // measured where the second copy of the code sat, not the pools (bench/pools.zig).
    const pools_step = b.step("bench-pools","D3: base's pool against zstrata's on the same rounds (base, zstrata, base again)");
    var last: ?*std.Build.Step = null;
    for ([_][]const u8{ "base", "zstrata", "base2" }, [_]*std.Build.Module{ pool_mod, zstrata.module("zstrata"), pool_mod }) |name, contender| {
        const mod = b.createModule(.{
            .root_source_file = b.path("bench/pools.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "contender", .module = contender }},
        });
        const exe = b.addExecutable(.{ .name = b.fmt("bench-pools-{s}", .{name}), .root_module = mod });
        check.dependOn(&exe.step);
        const run = b.addRunArtifact(exe);
        run.addArg(name);
        if (last) |l| run.step.dependOn(l);
        last = &run.step;
    }
    pools_step.dependOn(last.?);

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
        if (pool_choice == .zstrata and !tsan and std.mem.eql(u8, m.name, "pool")) {
            if (zstrataPool(b, target, optimize)) |zp| {
                s.mods[i] = zp;
                continue;
            }
        }
        const mod = b.createModule(.{
            .root_source_file = b.path(m.root),
            .target = target,
            .optimize = optimize,
            .link_libc = if (tsan) true else null,
            .sanitize_thread = if (tsan) true else null,
        });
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

/// One base module (router.zig `base`) by name, from the shared set (no sanitizer).
fn baseModule(b: *std.Build, name: []const u8, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Module {
    const s = baseSet(b, target, optimize, false);
    for (router.base, s.mods) |m, bm| {
        if (std.mem.eql(u8, m.name, name)) return bm;
    }
    std.debug.panic("router.zig has no base module {s}", .{name});
}

/// zstrata, one instance for every part: a file may belong to one module only, so two instances
/// in one program (neurons' `gpu` imports `zstrata`) do not compile. Its program is not built;
/// the Vulkan bindings are made only for what imports `gpu`.
fn zstrataDep(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) ?*std.Build.Dependency {
    return b.lazyDependency("zstrata", .{ .target = target, .optimize = optimize, .program = false });
}

/// zstrata's pool under base `pool`'s names (bench/pool_zstrata.zig); null until fetched.
fn zstrataPool(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) ?*std.Build.Module {
    const zstrata = zstrataDep(b, target, optimize) orelse return null;
    return b.createModule(.{
        .root_source_file = b.path("bench/pool_zstrata.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zstrata", .module = zstrata.module("zstrata") }},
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
    .{ .name = "allchallenges", .what = "every challenge through the runner", .args = "[cpu]" },
    .{ .name = "gradients", .what = "each knob swept against every challenge; matrix; combined settings", .args = "[KNOB | matrix | combo [dry]]" },
    .{ .name = "shapeproof", .what = "do patch shapes help?", .args = "[dropout] [dry]" },
    .{ .name = "hubgroups", .what = "a learned hub over chosen groups of rows (key=COLUMN[/STOP]): what does it find? Each record also says where it is wrong", .args = "TABLE.csv LABEL runs=DIR [key=COLUMN[/STOP]]... [arch=...] [fold_seed=N] [drop=COLUMN]... [dry]" },
    .{ .name = "shapes", .what = "network shapes on a raw table, each with a run record: does shape change what it relies on?", .args = "TABLE.csv LABEL runs=DIR [dry]" },
    .{ .name = "blocksweep", .what = "block size and batch sweeps", .args = "[size|batch] [plain|cpu]" },
    .{ .name = "blockspeed", .what = "time per step of blocks: one thread, the pool, the card; volumes", .args = "[fill | profile | volume]" },
    .{ .name = "selfplay", .what = "self-play rounds on tic-tac-toe, graded by the oracle", .args = "[window N] [games N] [explore F] [lambda F] [seeds N] [ratchet] [dry]" },
    .{ .name = "placecost", .what = "a learned cost model for placement", .args = "collect N | repeat N | fit" },
    .{ .name = "volshape", .what = "does the shape of a stack of boards matter? (3D Life)", .args = "[focus | transfer] [dry]" },
    .{ .name = "volwindow", .what = "which 3D window learns which 3D rule; data for docs/view/volumes.html", .args = "[dry]" },
    .{ .name = "volhub", .what = "does a hub help? local cube, cube + hub, two blocks + hubs, a wall on rules that need the whole volume", .args = "[dry]" },
    .{ .name = "timestack", .what = "time as the third axis: the next board from the last three, as depth or as channels", .args = "[dry]" },
    .{ .name = "tablecv", .what = "a network on a raw table (text, empty fields), scored on the five parts zarbor's cv uses, with its own-rows score beside; each record also says where it is wrong", .args = "TABLE.csv LABEL [fold_seed=N] [drop=COLUMN]... [bins=N] [fourier=N] [errors=off] [dry]" },
    .{ .name = "lifewalk", .what = "data for the Life walkthrough page (docs/view/lifewalk.html)", .args = "[DETECTORS [DECAY [SEED]]]" },
    .{ .name = "patchview", .what = "data for the patch page (docs/view/patches.html)", .args = "[BOARDS] [dry]" },
    .{ .name = "goebel", .what = "the Goebel strip packing from scored parts", .args = "[OUT.csv | formula OUT.csv]" },
};

fn neurons(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, check: *std.Build.Step, test_all: *std.Build.Step, router_mod: *std.Build.Module) void {
    const n = part("neurons");
    const dir = std.Io.Dir.path.dirname(std.Io.Dir.path.dirname(n.root).?).?; // neurons/src/root.zig -> neurons
    // The library at the chosen mode, and at ReleaseFast for the experiments and the capability
    // gate (nothing is measured in Debug). Null until zstrata is fetched.
    const mod = neuronsModule(b, target, optimize, true) orelse return;
    const fast = neuronsModule(b, target, .ReleaseFast, false) orelse return;

    // Version and commit for run records (zneuro.runrec): which build trained a model.
    const build_info = b.addOptions();
    build_info.addOption([]const u8, "version", n.version);
    build_info.addOption([]const u8, "commit", gitDescribe(b));
    const prog = program("neurons");
    const exe = b.addExecutable(.{ .name = prog.binary, .root_module = b.createModule(.{
        .root_source_file = b.path(prog.root),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zneuro", .module = mod },
            .{ .name = "build_info", .module = build_info.createModule() },
        },
    }) });
    b.installArtifact(exe);
    check.dependOn(&exe.step);
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    // A Debug build turns validation on: find the layer as the tests do.
    useLocalLayers(b, run);
    step(b, "neurons", "run", "Run zneuro").dependOn(&run.step);

    // Experiments: measurements recorded in neurons/docs/PLAN.md. Always ReleaseFast. They find
    // neurons/docs/history through `build_options.repo_root`, wherever they are run from.
    const options = b.addOptions();
    const repo_root = b.root.root_dir.handle.realPathFileAlloc(b.graph.io, dir, b.graph.arena) catch @panic("neurons: cannot resolve its folder");
    options.addOption([]const u8, "repo_root", repo_root);
    options.addOption([]const u8, "version", n.version);
    options.addOption([]const u8, "commit", gitDescribe(b));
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
        const tool = b.addExecutable(.{ .name = e.name, .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("{s}/experiments/{s}.zig", .{ dir, e.name })), .target = target, .optimize = .ReleaseFast, .imports = exp_imports }) });
        const install = b.addInstallArtifact(tool, .{});
        step(b, "neurons", e.name, b.fmt("Build: {s} (run zig-out/bin/{s} {s})", .{ e.what, e.name, e.args })).dependOn(&install.step);
        all_experiments.dependOn(&install.step);
    }

    // GPU tests open the real card and skip when there is none. In Debug the validation layer is
    // used when it can be found. The experiments' own logic runs with them (experiments/tests.zig).
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    useLocalLayers(b, tests);
    const test_step = step(b, "neurons", "test", "Run neurons' unit tests (library and experiments)");
    test_step.dependOn(&tests.step);
    const exp_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("{s}/experiments/tests.zig", .{dir})), .target = target, .optimize = optimize, .imports = &.{
        .{ .name = "zneuro", .module = mod },
        .{ .name = "build_options", .module = options.createModule() },
        .{ .name = "router", .module = router_mod },
    } }) });
    test_step.dependOn(&b.addRunArtifact(exp_tests).step);
    test_all.dependOn(test_step);
    step(b, "neurons", "mutate", "Mutation check: zig build neurons-mutate -- <file> <old> <new> <label> (paths below neurons/)").dependOn(mutateRun(b, target, optimize, "neurons-test", 150, dir));
    check.dependOn(&b.addTest(.{ .root_module = mod }).step);

    // The capability gate: what neurons is measured to do (neurons/src/capability.zig).
    const cap = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path(b.fmt("{s}/src/capability.zig", .{dir})),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "zneuro", .module = fast }},
    }) });
    const run_cap = b.addRunArtifact(cap);
    run_cap.has_side_effects = true;
    step(b, "neurons", "capability", "The capability gate: train real problems, check measured abilities (ReleaseFast)").dependOn(&run_cap.step);
}

/// The neurons module (pool, Vulkan layer, compiled shaders) at one optimize mode; `public`
/// exports it as `zneuro`. Null until zstrata has been fetched (the build then runs again).
fn neuronsModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, public: bool) ?*std.Build.Module {
    const n = part("neurons");
    const zstrata = zstrataDep(b, target, optimize) orelse return null;
    const opts: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path(n.root),
        .target = target,
        .optimize = optimize,
        .link_libc = n.libc,
        .imports = &.{
            .{ .name = "gpu", .module = zstrata.module("gpu") },
            // zarbor reads tables (text, quotes, empty fields) and deals folds: src/table.zig.
            .{ .name = "zarbor", .module = zarborModule(b, target, optimize, false) },
        },
    };
    const mod = if (public) b.addModule("zneuro", opts) else b.createModule(opts);
    withBase(b, mod, target, optimize, false); // record (the run-record reader), and the rest of base
    // Neurons' pool (src/cpu.zig imports `pool`): zstrata's unless -Dpool names one for all.
    if (pool_choice == .default) mod.addImport("pool", zstrataPool(b, target, optimize) orelse return null);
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
    // zarbor trains M5's train-vs-test classifier; zstrata supplies the radix sorts.
    const zstrata = zstrataDep(b, target, optimize) orelse return;
    const mod = b.createModule(.{
        .root_source_file = b.path(a.root),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "zarbor", .module = zarborModule(b, target, optimize, false) }, .{ .name = "zstrata", .module = zstrata.module("zstrata") } },
    });
    withBase(b, mod, target, optimize, false); // zsift (audit's own copy is gone)
    const prog = program("audit");
    const exe = b.addExecutable(.{ .name = prog.binary, .root_module = mod });
    b.installArtifact(exe);
    check.dependOn(&exe.step);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    step(b, "audit", "run", "Audit (and optionally clean) a dataset's CSV files").dependOn(&run.step);

    const tests = b.addTest(.{ .root_module = mod });
    const test_step = step(b, "audit", "test", "Run audit's unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    test_all.dependOn(test_step);

    // The unit tests under ThreadSanitizer (M5 trains on zarbor's thread pool). Needs LLVM, libc
    // and an explicit linux-gnu target. zarbor is instrumented too.
    const tsan_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const tsan_zarbor = zarborModule(b, tsan_target, optimize, true);
    const tsan_zstrata = zstrataDep(b, tsan_target, optimize) orelse return;
    const tsan_mod = b.createModule(.{
        .root_source_file = b.path(a.root),
        .target = tsan_target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{ .{ .name = "zarbor", .module = tsan_zarbor }, .{ .name = "zstrata", .module = tsan_zstrata.module("zstrata") } },
    });
    withBase(b, tsan_mod, tsan_target, optimize, true);
    const tsan_tests = b.addTest(.{ .root_module = tsan_mod, .use_llvm = true });
    step(b, "audit", "test-tsan", "Run audit's unit tests under ThreadSanitizer (data races)").dependOn(&b.addRunArtifact(tsan_tests).step);

    step(b, "audit", "mutate", "Mutation check: zig build audit-mutate -- <file> <old> <new> <label> (paths below audit/)").dependOn(mutateRun(b, target, optimize, "audit-test", 30, dir));
}

/// compare: reads run records through base modules only; no engine and no third-party code is
/// linked (docs/PLAN.md section 8, F3).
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

    const tests = b.addTest(.{ .root_module = mod });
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
