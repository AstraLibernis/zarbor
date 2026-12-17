// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! The types every check shares: the analysis, its columns, the context each pass gets, and
//! each pass's result types. `analyze.zig` runs the passes; the passes import this file, never
//! `analyze.zig`, so no file reaches itself through imports (zarbor rule 4). `analyze.zig` and
//! each pass alias these names, so callers keep `analyze.Column`, `signal.Score` and so on.

const std = @import("std");
const tbl = @import("table.zig");
const Table = tbl.Table;
const Examples = tbl.Examples;
pub const Role = tbl.Role;

pub const Severity = enum { err, warn, info };

pub const Code = enum {
    // file
    bom,
    line_endings,
    nul,
    utf8,
    no_final_newline,
    blank_lines,
    ragged,
    parse_error,
    // header and schema
    header_duplicate,
    header_empty,
    header_padded,
    schema,
    column_order,
    // values
    missing,
    mixed_missing,
    marker_level,
    padded,
    junk,
    nonfinite,
    nonint,
    case_variants,
    mixed_type,
    empty_column,
    constant,
    high_cardinality,
    // across files
    unseen_levels,
    out_of_range,
    shift,
    // id and target
    id,
    target,
    // rows
    duplicate_rows,
    conflicting_labels,
    cross_duplicates,
    // submission
    submission,
    // milestone passes (plans/zarbor/archive/audit-PLAN-2026-12-15.md)
    pure_rate, // M1
    informative_missing, // M1
    signal, // M2
    leak, // M2
    spelling_variants, // M3
    punctuation_only, // M3
    discrete_numeric, // M4
    adversarial, // M5
    association, // M6
    skew, // M7
    imbalance, // M7
    order, // M7
    missing_together, // M8
};

pub const Kind = enum { numeric, categorical, empty };

pub const Use = enum { id, target, feature };

/// Level id of a missing categorical value.
pub const no_level = std.math.maxInt(u32);

pub const PerTable = struct {
    /// Column index in the table.
    src: usize,
    n: usize,
    /// Empty or whitespace only.
    empty: usize = 0,
    /// NA, NaN, null, … In a numeric column they are missing; in a
    /// categorical column they stay levels (`marker_level`).
    markers: usize = 0,
    /// The first few distinct marker spellings ("NA", "null", …).
    marker_spellings: [4][]const u8 = undefined,
    n_marker_spellings: usize = 0,
    padded: Examples = .{},
    /// Numeric column, field not a number. Treated as missing.
    junk: Examples = .{},
    junk_sample: [3][]const u8 = undefined,
    nonfinite: usize = 0,
    nonint: usize = 0,
    /// Numeric: value per row, NaN = missing. Categorical: empty.
    num: []f64 = &.{},
    /// Categorical: level id per row, `no_level` = missing. Numeric: empty.
    cat: []u32 = &.{},
    /// Numeric: the non-missing values, ascending.
    sorted: []f64 = &.{},
    /// Categorical: rows per level id.
    level_counts: []usize = &.{},

    pub fn noteMarker(p: *PerTable, s: []const u8) void {
        p.markers += 1;
        for (p.marker_spellings[0..@min(p.n_marker_spellings, p.marker_spellings.len)]) |m| if (std.mem.eql(u8, m, s)) return;
        if (p.n_marker_spellings < p.marker_spellings.len) p.marker_spellings[p.n_marker_spellings] = s;
        p.n_marker_spellings += 1;
    }

    pub fn missingCount(p: *const PerTable, kind: Kind) usize {
        return switch (kind) {
            .numeric => p.n - p.sorted.len,
            .categorical => p.empty,
            .empty => p.n,
        };
    }

    pub fn quantile(p: *const PerTable, q: f64) f64 {
        if (p.sorted.len == 0) return std.math.nan(f64);
        const last: f64 = @floatFromInt(p.sorted.len - 1);
        return p.sorted[@round(q * last)];
    }
};

pub const Column = struct {
    name: []const u8,
    use: Use,
    kind: Kind,
    /// Every finite value in every file is a whole number.
    integral: bool = false,
    /// Numeric with few distinct values; set by M4 (`discrete.zig`).
    discrete: ?discrete.Info = null,
    /// Categorical: canonical spelling per level id (the most frequent one).
    levels: []const []const u8 = &.{},
    /// Categorical: every trimmed spelling folded into each level.
    spellings: []const []const []const u8 = &.{},
    per: [4]?PerTable = .{ null, null, null, null },

    pub fn at(c: *const Column, r: Role) ?*const PerTable {
        if (c.per[@backingInt(r)]) |*p| return p;
        return null;
    }
};

pub const Options = struct {
    id: []const u8 = "id",
    /// Default: the one train column that test lacks, besides the id.
    target: ?[]const u8 = null,
    /// KS statistic (numeric) or total variation distance (categorical)
    /// between train and test above which a column is flagged as shifted.
    shift_warn: f64 = 0.02,
    /// Row hashes are ANDed with this. Tests set 0 so every row collides and
    /// row equality is decided by comparing values, never by the hash alone.
    row_hash_mask: u64 = std.math.maxInt(u64),
    /// Run M5's train-vs-test classifier (seconds on large files).
    adversarial: bool = true,
    /// What makes two spellings one level (M3).
    fold: strings.Fold = .case,
    /// Thread-safe allocator for zarbor (M5): it trains on a thread pool,
    /// and the analysis arena is not thread-safe.
    zarbor_gpa: std.mem.Allocator = std.heap.smp_allocator,
    /// Worker threads for zarbor; 0 = one per logical core.
    threads: u32 = 0,
};

pub const Analysis = struct {
    tables: []const Table,
    columns: []Column,
    id: ?usize = null,
    target: ?usize = null,
    /// Target levels spelled as booleans (true/false, yes/no): level id of
    /// the positive class, so `clean` can write 0/1.
    target_positive: ?u32 = null,
    findings: std.ArrayList(Finding) = .empty,

    // Filled by the milestone passes; empty until each is built.
    target_rates: []const target_rate.Feature = &.{},
    target_mode: target_rate.TargetMode = .none,
    /// Total sum of squares of the train target (1/0 for binary), from M1.
    target_ss: f64 = 0,
    spelling_groups: []const strings.Group = &.{},
    signal: []const signal.Score = &.{},
    signal_task: signal.Task = .binary,
    /// The target's lag-1 dependence in train's file order (M2).
    order: ?signal.Order = null,
    adversarial: []const adversarial.Result = &.{},
    associations: []const assoc.Pair = &.{},
    /// Categoricals left out of M6 (too many levels), and its sample size.
    assoc_skipped: []const usize = &.{},
    assoc_rows: usize = 0,
    column_stats: []const stats.Extra = &.{},
    missing_together: []const missingness.Pair = &.{},

    pub fn table(a: *const Analysis, r: Role) ?*const Table {
        for (a.tables) |*t| if (t.role == r) return t;
        return null;
    }

    pub fn count(a: *const Analysis, sev: Severity) usize {
        var n: usize = 0;
        for (a.findings.items) |f| n += @intFromBool(f.sev == sev);
        return n;
    }

    pub fn has(a: *const Analysis, code: Code) bool {
        for (a.findings.items) |f| if (f.code == code) return true;
        return false;
    }
};

pub const Finding = struct {
    sev: Severity,
    code: Code,
    table: ?Role = null,
    column: ?[]const u8 = null,
    msg: []const u8,
};

pub fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

/// What every check gets: the arena, the analysis it adds to, the options.
pub const Ctx = struct {
    arena: std.mem.Allocator,
    a: *Analysis,
    opts: Options,

    pub fn add(c: Ctx, sev: Severity, code: Code, t: ?Role, col: ?[]const u8, comptime fmt: []const u8, args: anytype) !void {
        const msg = try c.arena.print(fmt, args);
        try c.a.findings.append(c.arena, .{ .sev = sev, .code = code, .table = t, .column = col, .msg = msg });
    }
};

/// `target_rate.zig`'s result types (its own names alias these).
pub const target_rate = struct {
    pub const RowKind = enum { value, other, missing };

    /// One level, value or bin of one feature.
    pub const Row = struct {
        kind: RowKind,
        /// Level name, value, or bin range "[a, b)". Arena-owned.
        label: []const u8,
        train_count: usize,
        train_share: f64,
        /// Null when there is no test file.
        test_share: ?f64,
        /// Train target rate; null when the row has no labelled train rows or
        /// the target is multiclass.
        rate: ?f64,
        /// The same rate in the extra file, when it has a target.
        extra_rate: ?f64,
        /// Train rows with a target, behind `rate`.
        labelled: usize = 0,
        /// The numeric value a per-value row stands for (not bins, other or
        /// missing rows).
        value: ?f64 = null,
    };

    pub const Feature = struct {
        column: usize,
        rows: []const Row,
        /// Bins instead of a row per level/value.
        binned: bool,
        /// Correlation ratio η² of the target over this feature's rows: the
        /// share of the target's train variance explained by the row means.
        /// The section is ranked by it. Null for a multiclass target.
        eta2: ?f64,
    };

    /// What "rate" means for this target.
    pub const TargetMode = union(enum) {
        /// Share of rows in the positive class, named by `label`.
        binary: struct { label: []const u8 },
        /// Mean of a numeric target.
        mean,
        /// Multiclass: shares are shown, no rate.
        none,
    };
};

/// `strings.zig`'s result types (its own names alias these).
pub const strings = struct {
    /// How values become one level.
    pub const Fold = enum {
        /// "Eco" = "eco" = "ECO". Safe; the default.
        case,
        /// Also "New-York" = "new york" = "NEW YORK!". Opt-in.
        spelling,
    };

    pub const Spelling = struct {
        text: []const u8,
        /// Rows per file: train, test, extra.
        rows: [3]usize,
        level: u32,
    };

    /// Spellings that share a base form but are separate levels.
    pub const Group = struct {
        column: usize,
        base: []const u8,
        spellings: []const Spelling,
    };
};

/// `signal.zig`'s result types (its own names alias these).
pub const signal = struct {
    pub const Subject = enum { feature, id, order };

    pub const Score = struct {
        subject: Subject,
        /// Column index; null for row position.
        column: ?usize,
        /// Out-of-fold predictive power in [0, 1].
        power: f64,
        /// Binary target: out-of-fold AUC, and its z against 0.5.
        auc: ?f64 = null,
        z: ?f64 = null,
    };

    pub const Task = enum { binary, regression, multiclass };

    /// The target's lag-1 dependence in file order.
    pub const Order = struct {
        /// Binary/numeric: lag-1 autocorrelation. Multiclass: share of
        /// consecutive rows with the same class minus its expectation.
        stat: f64,
        z: f64,
    };
};

/// `adversarial.zig`'s result types (its own names alias these).
pub const adversarial = struct {
    pub const Importance = struct { column: usize, drop: f64 };

    pub const Result = struct {
        /// The two files compared, e.g. train vs test.
        a: Role,
        b: Role,
        /// Rows sampled from each file.
        rows_per_side: usize,
        auc: f64,
        /// max(2·AUC − 1, 0): 0 = indistinguishable, 1 = fully separable.
        drift: f64,
        /// AUC's distance from 0.5 in standard errors.
        z: f64,
        /// Features the classifier leans on, strongest first (AUC lost when the
        /// feature is shuffled).
        top: []const Importance,
    };
};

/// `assoc.zig`'s result types (its own names alias these).
pub const assoc = struct {
    pub const Method = enum {
        spearman,
        cramers_v,
        correlation_ratio,

        pub fn symbol(m: Method) []const u8 {
            return switch (m) {
                .spearman => "ρ",
                .cramers_v => "V",
                .correlation_ratio => "η",
            };
        }
    };

    pub const Pair = struct {
        a: usize,
        b: usize,
        method: Method,
        /// Spearman keeps its sign; V and η are in [0, 1].
        value: f64,

        pub fn strength(p: Pair) f64 {
            return @abs(p.value);
        }
    };
};

/// `stats.zig`'s result types (its own names alias these).
pub const stats = struct {
    pub const Extra = struct {
        column: usize,
        n: usize = 0,
        mean: f64 = std.math.nan(f64),
        sd: f64 = std.math.nan(f64),
        skew: f64 = std.math.nan(f64),
        kurtosis: f64 = std.math.nan(f64),
        zeros: f64 = 0,
        negatives: f64 = 0,
        /// 1 − H(levels)/log2(k): 0 = balanced, 1 = one level.
        imbalance: f64 = std.math.nan(f64),
        /// +2/−2 strictly increasing/decreasing in file order, ±1 non-strict, 0 neither.
        monotonic: i8 = 0,
        /// Numeric: lag-1 autocorrelation in file order. Categorical: share of
        /// consecutive rows with the same level, minus its expectation.
        lag1: f64 = std.math.nan(f64),
        lag1_z: f64 = 0,
        /// Equal-width histogram over [min, max] (numeric), or per value for a
        /// discrete column.
        hist: []const usize = &.{},
    };
};

/// `missingness.zig`'s result types (its own names alias these).
pub const missingness = struct {
    pub const Pair = struct {
        a: usize,
        b: usize,
        /// φ: Pearson correlation of the two missing indicators.
        r: f64,
        /// Rows where both are missing.
        both: usize,
    };
};

/// `discrete.zig`'s result types (its own names alias these).
pub const discrete = struct {
    pub const Kind = enum {
        /// Two values.
        binary,
        /// Consecutive whole numbers: an ordered scale such as a 0–5 rating.
        scale,
        /// Whole numbers with gaps: probably codes for categories.
        codes,
        /// A few non-whole values.
        decimals,

        pub fn label(k: discrete.Kind) []const u8 {
            return switch (k) {
                .binary => "binary",
                .scale => "integer scale",
                .codes => "integer codes",
                .decimals => "few decimals",
            };
        }
    };

    pub const Info = struct {
        kind: discrete.Kind, // this namespace's Kind, not the column Kind above
        /// The distinct values over every file, ascending.
        values: []const f64,
    };
};
