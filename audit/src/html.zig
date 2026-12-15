// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! M1.5 — the HTML report: one self-contained file (inline CSS, inline SVG,
//! a few lines of script, nothing fetched), readable offline and on a phone.
//! It renders the same `Analysis` as the text report, so the two never
//! disagree. Each milestone adds a section here as it is built.
//!
//! Chart rules (docs/archive/PLAN-2026-12-15.md, M1.5): one axis per chart — the target rate is
//! its own panel sharing the rows, never a second y-axis over the
//! distribution; train/test/extra are fixed colour slots validated for colour
//! blindness in both themes; every chart has a table view.
//!
//! Every string that came from a data file (column names, levels, file
//! paths) goes through `esc`. The script only toggles classes and attributes;
//! it never inserts text into the page.

const std = @import("std");
const an = @import("analyze.zig");
const drift = @import("drift.zig");
const target_rate = @import("target_rate.zig");
const signal = @import("signal.zig");
const strings = @import("strings.zig");
const adversarial = @import("adversarial.zig");
const assoc = @import("assoc.zig");
const stats = @import("stats.zig");
const Analysis = an.Analysis;
const Column = an.Column;
const Role = an.Role;
const Writer = std.Io.Writer;

/// Escape for HTML text and attribute values. Characters a reader cannot
/// see (NBSP, zero-width, control) are written as <U+00A0>, so two values
/// that differ only there never look identical on the page.
fn esc(w: *Writer, s: []const u8) Writer.Error!void {
    try w.print("{f}", .{strings.visibleHtml(s)});
}

/// 1234567 → "1,234,567".
fn count(w: *Writer, n: usize) Writer.Error!void {
    var buf: [32]u8 = undefined;
    const digits = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable; // zsnag:ok a usize fits in 32 bytes
    for (digits, 0..) |d, i| {
        if (i > 0 and (digits.len - i) % 3 == 0) try w.writeByte(',');
        try w.writeByte(d);
    }
}

/// "extra (original/data.csv)": the role with the file it was given, for
/// titles where a bare role name has been misread.
fn roleTitle(w: *Writer, a: *const Analysis, r: Role) Writer.Error!void {
    try w.writeAll(roleName(r));
    if (a.table(r)) |t| {
        try w.writeAll(" <span class=\"sub\" style=\"font-weight:400\">(");
        try esc(w, t.path);
        try w.writeAll(")</span>");
    }
}

fn roleName(r: Role) []const u8 {
    return switch (r) {
        .train => "train",
        .@"test" => "test",
        .extra => "extra",
        .sub => "submission",
    };
}

/// Colour slot per file: the first three categorical slots of the reference
/// palette, the only three that validate all-pairs in both themes.
fn seriesVar(r: Role) []const u8 {
    return switch (r) {
        .train => "var(--s-train)",
        .@"test" => "var(--s-test)",
        .extra => "var(--s-extra)",
        .sub => "var(--ink-3)",
    };
}

const css =
    \\:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink-1:#0b0b0b;--ink-2:#52514e;--ink-3:#898781;
    \\--grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);--hover:rgba(11,11,11,.05);
    \\--s-train:#2a78d6;--s-test:#eb6834;--s-extra:#1baf7a;
    \\--critical:#d03b3b;--warning:#fab219;--info:#898781}
    \\@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
    \\--ink-1:#fff;--ink-2:#c3c2b7;--ink-3:#898781;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--hover:rgba(255,255,255,.06);
    \\--s-train:#3987e5;--s-test:#d95926;--s-extra:#199e70}}
    \\:root[data-theme="dark"]{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
    \\--ink-1:#fff;--ink-2:#c3c2b7;--ink-3:#898781;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--hover:rgba(255,255,255,.06);
    \\--s-train:#3987e5;--s-test:#d95926;--s-extra:#199e70}
    \\*{box-sizing:border-box}
    \\body{margin:0;background:var(--page);color:var(--ink-1);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
    \\main{max-width:1400px;margin:0 auto;padding:24px 16px 64px}
    \\header{display:flex;flex-wrap:wrap;gap:12px;align-items:baseline;justify-content:space-between}
    \\h1{font-size:22px;margin:0}h2{font-size:17px;margin:32px 0 12px}h3{font-size:15px;margin:0;overflow-wrap:anywhere}
    \\.sub{color:var(--ink-2);margin:4px 0 0;overflow-wrap:anywhere}
    \\button,input{font:inherit;color:inherit;background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:6px 10px}
    \\.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px;margin-top:20px}
    \\.tile,.card,.panel{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:14px 16px}
    \\.tile .l{color:var(--ink-2);font-size:13px}.tile .v{font-size:24px;font-weight:600}
    \\.legend{display:flex;flex-wrap:wrap;gap:16px;color:var(--ink-2);font-size:13px;margin:8px 0}
    \\.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
    \\.filters{display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin-bottom:12px}
    \\.findings{list-style:none;margin:0;padding:0}
    \\.findings li{display:flex;gap:10px;padding:7px 0;border-top:1px solid var(--grid)}
    \\.findings li:first-child{border-top:0}
    \\.sev{flex:none;min-width:84px;font-size:12px;font-weight:600;color:var(--ink-2)}
    \\.sev b{display:inline-block;width:16px;height:16px;border-radius:50%;color:#fff;text-align:center;line-height:16px;font-size:11px;margin-right:6px}
    \\.err .sev b{background:var(--critical)}.warn .sev b{background:var(--warning);color:#0b0b0b}.info .sev b{background:var(--info)}
    \\.msg{overflow-wrap:anywhere}.msg em{font-style:normal;color:var(--ink-2)}
    \\body.hide-err .panel li.err,body.hide-warn .panel li.warn,body.hide-info .panel li.info,.findings.hide-info li.info{display:none}
    \\.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,620px),1fr));gap:16px}
    \\.card[hidden]{display:none}
    \\.badges{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}
    \\.badge{font-size:12px;color:var(--ink-2);border:1px solid var(--ring);border-radius:999px;padding:1px 8px}
    \\.meta{color:var(--ink-2);font-size:13px;margin:4px 0 8px;overflow-wrap:anywhere}
    \\.card ul.findings{margin:6px 0 10px}.card .findings li{font-size:13px;padding:4px 0}
    \\.chart{overflow-x:auto;margin:0 -4px;padding:0 4px}
    \\svg{display:block;width:100%;min-width:540px;height:auto;overflow:visible}
    \\svg text{font:12px system-ui,-apple-system,"Segoe UI",sans-serif;fill:var(--ink-2)}
    \\svg .tick{fill:var(--ink-3);font-size:11px;font-variant-numeric:tabular-nums}
    \\svg .tick.flag{fill:var(--ink-1);font-weight:600}
    \\svg .grid{stroke:var(--grid);stroke-width:1}svg .base{stroke:var(--axis);stroke-width:1}
    \\svg .hit{fill:transparent}svg .row:hover .hit{fill:var(--hover)}
    \\details{margin-top:8px}summary{cursor:pointer;color:var(--ink-2);font-size:13px}
    \\table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums;margin-top:6px}
    \\th,td{text-align:right;padding:3px 6px;border-bottom:1px solid var(--grid)}th:first-child,td:first-child{text-align:left;overflow-wrap:anywhere}
    \\footer{color:var(--ink-3);font-size:12px;margin-top:40px}
;

const script =
    \\const root=document.documentElement;
    \\document.getElementById('theme').addEventListener('click',()=>{
    \\ const dark=root.dataset.theme?root.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
    \\ root.dataset.theme=dark?'light':'dark';});
    \\for(const cb of document.querySelectorAll('[data-sev]'))
    \\ cb.addEventListener('change',()=>{document.body.classList.toggle('hide-'+cb.dataset.sev,!cb.checked);
    \\  for(const l of document.querySelectorAll('.panel .findings'))l.classList.remove('hide-'+cb.dataset.sev);});
    \\const q=document.getElementById('q');
    \\q.addEventListener('input',()=>{const v=q.value.trim().toLowerCase();
    \\ for(const c of document.querySelectorAll('article.card'))c.hidden=v!==''&&!c.dataset.name.toLowerCase().includes(v);});
;

pub fn write(w: *Writer, a: *const Analysis, opts: an.Options) Writer.Error!void {
    try w.writeAll("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">" ++
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>zscour · ");
    // Name the tab after the data, so several reports can be told apart.
    try esc(w, if (a.tables.len > 0) a.tables[0].path else "report");
    try w.writeAll("</title><style>" ++ css ++ "</style></head><body><main>\n");

    try w.writeAll("<header><div><h1>zscour report</h1><p class=\"sub\">");
    for (a.tables, 0..) |t, i| {
        if (i > 0) try w.writeAll(" · ");
        try w.print("{s}: ", .{roleName(t.role)});
        try esc(w, t.path);
    }
    try w.writeAll("</p><p class=\"sub\">train = the data a model learns from (it has the target) · test = the data to predict" ++
        " · extra = more labelled data, such as the dataset a synthetic competition was generated from · submission = the sample submission</p>");
    try w.writeAll("</div><button id=\"theme\" type=\"button\">Light / dark</button></header>\n");

    try tiles(w, a);
    try findings(w, a);
    try signalSection(w, a);
    try adversarialSection(w, a);
    try assocSection(w, a);
    try missingSection(w, a);
    try driftSection(w, a, opts);
    try columns(w, a);

    try w.writeAll("<footer>Generated by zscour · charts after ideas from sweetviz and ydata-profiling " ++
        "(MIT; see docs/prior-art.md)</footer>\n</main><script>" ++ script ++ "</script></body></html>\n");
}

fn tiles(w: *Writer, a: *const Analysis) Writer.Error!void {
    try w.writeAll("<section class=\"tiles\">");
    for (a.tables) |t| {
        try w.print("<div class=\"tile\"><div class=\"l\">{s}</div><div class=\"v\">", .{roleName(t.role)});
        try count(w, t.n_rows);
        try w.print("</div><div class=\"l\">rows · {d} columns</div></div>", .{t.names.len});
    }
    for ([_]an.Severity{ .err, .warn, .info }, [_][]const u8{ "Errors", "Warnings", "Notes" }) |sev, label| {
        try w.print("<div class=\"tile\"><div class=\"l\">{s}</div><div class=\"v\">{d}</div></div>", .{ label, a.count(sev) });
    }
    try w.writeAll("</section>\n");
}

fn sevClass(s: an.Severity) []const u8 {
    return switch (s) {
        .err => "err",
        .warn => "warn",
        .info => "info",
    };
}

/// Severity is never colour alone: an icon and a word go with it.
fn sevMark(w: *Writer, s: an.Severity) Writer.Error!void {
    try w.writeAll(switch (s) {
        .err => "<span class=\"sev\"><b>✕</b>Error</span>",
        .warn => "<span class=\"sev\"><b>!</b>Warning</span>",
        .info => "<span class=\"sev\"><b>i</b>Note</span>",
    });
}

fn findingItem(w: *Writer, f: an.Finding, with_column: bool) Writer.Error!void {
    try w.print("<li class=\"{s}\">", .{sevClass(f.sev)});
    try sevMark(w, f.sev);
    try w.writeAll("<span class=\"msg\">");
    if (f.table) |r| try w.print("<em>[{s}]</em> ", .{roleName(r)});
    if (with_column) if (f.column) |c| {
        try w.writeAll("<strong>");
        try esc(w, c);
        try w.writeAll("</strong>: ");
    };
    try esc(w, f.msg);
    try w.writeAll("</span></li>\n");
}

const notes_open = 10;

fn findings(w: *Writer, a: *const Analysis) Writer.Error!void {
    try w.writeAll("<h2>Findings</h2><div class=\"panel\"><div class=\"filters\">");
    // Many notes would push every chart off screen: past `notes_open` they
    // start collapsed, one click away.
    const notes_hidden = a.count(.info) > notes_open;
    for ([_]an.Severity{ .err, .warn, .info }, [_][]const u8{ "Errors", "Warnings", "Notes" }) |sev, label|
        try w.print("<label><input type=\"checkbox\"{s} data-sev=\"{s}\"> {s} ({d})</label>", .{ if (sev == .info and notes_hidden) "" else " checked", sevClass(sev), label, a.count(sev) });
    try w.writeAll("</div>");
    if (a.findings.items.len == 0) {
        try w.writeAll("<p class=\"sub\">Nothing to report.</p></div>\n");
        return;
    }
    try w.print("<ul class=\"findings{s}\">", .{if (notes_hidden) " hide-info" else ""});
    for ([_]an.Severity{ .err, .warn, .info }) |sev| for (a.findings.items) |f| if (f.sev == sev) try findingItem(w, f, true);
    try w.writeAll("</ul></div>\n");
}

fn legend(w: *Writer, a: *const Analysis) Writer.Error!void {
    try w.writeAll("<div class=\"legend\">");
    for (a.tables) |t| {
        if (t.role == .sub) continue;
        try w.print("<span><i style=\"background:{s}\"></i>{s}</span>", .{ seriesVar(t.role), roleName(t.role) });
    }
    try w.writeAll("</div>");
}

// ------------------------------------------------------------------ geometry

const chart_w = 640.0;
const label_w = 150.0;
const pad_r = 16.0;
const top_pad = 22.0;
const bottom_pad = 24.0;
const bar_h = 8.0;
const bar_gap = 2.0;
const row_pad = 10.0;

/// A horizontal bar from `x0` with a 4px rounded data end and a square
/// baseline end.
fn hbar(w: *Writer, x0: f64, y: f64, len: f64, h: f64, fill: []const u8) Writer.Error!void {
    if (len <= 0) return;
    const r = @min(4.0, @min(h / 2, len));
    const x1 = x0 + len;
    try w.print("<path fill=\"{s}\" d=\"M{d:.1},{d:.1}H{d:.1}Q{d:.1},{d:.1} {d:.1},{d:.1}V{d:.1}Q{d:.1},{d:.1} {d:.1},{d:.1}H{d:.1}Z\"/>", .{
        fill, x0, y, x1 - r, x1, y, x1, y + r, y + h - r, x1, y + h, x1 - r, y + h, x0,
    });
}

/// Rounds `x` up to the next step of 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8 ×
/// 10^k: fine enough that an axis is never close to twice its data.
fn niceCeil(x: f64) f64 {
    if (x <= 0) return 1;
    const p = std.math.pow(f64, 10, @floor(std.math.log10(x)));
    for ([_]f64{ 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10 }) |m| if (m * p >= x - 1e-12) return m * p;
    return 10 * p;
}

/// A number short enough for a label: integers whole, others to four
/// decimals (or four significant digits when smaller) with trailing zeros
/// dropped.
fn numText(buf: []u8, x: f64) []const u8 {
    if (@floor(x) == x and @abs(x) < 1e15)
        return std.fmt.bufPrint(buf, "{d}", .{@as(i64, @intFromFloat(x))}) catch "?";
    const mag = @abs(x);
    const s = if (mag != 0 and mag < 0.001)
        std.fmt.bufPrint(buf, "{e:.3}", .{x}) catch "?"
    else
        std.fmt.bufPrint(buf, "{d:.4}", .{x}) catch "?";
    if (std.mem.findScalar(u8, s, 'e') != null) return s;
    return std.mem.trimEnd(u8, std.mem.trimEnd(u8, s, "0"), ".");
}

/// Tick anchors that keep a panel's end labels inside the panel, so two
/// panels side by side never print into each other.
fn anchor(q: f64) []const u8 {
    return if (q == 0) "start" else if (q == 1) "end" else "middle";
}

fn pctText(buf: []u8, x: f64) []const u8 {
    return std.fmt.bufPrint(buf, "{d:.1}%", .{100 * x}) catch "?";
}

fn truncLabel(w: *Writer, s: []const u8, max: usize) Writer.Error!void {
    if (s.len <= max) return esc(w, s);
    // Cut on a UTF-8 boundary.
    var cut = max - 1;
    while (cut > 0 and (s[cut] & 0xC0) == 0x80) cut -= 1;
    try esc(w, s[0..cut]);
    try w.writeAll("…");
}

// --------------------------------------------------------------------- drift

const drift_rows_max = 40;

fn driftSection(w: *Writer, a: *const Analysis, opts: an.Options) Writer.Error!void {
    const has_test = a.table(.@"test") != null;
    const has_extra = a.table(.extra) != null;
    if (a.table(.train) == null or (!has_test and !has_extra)) return;
    try w.writeAll("<h2>How far each file is from train</h2><div class=\"cards\">");
    for ([_]Role{ .@"test", .extra }) |role| {
        if (a.table(role) == null) continue;
        try driftChart(w, a, role, opts.shift_warn);
    }
    try w.writeAll("</div>\n");
}

fn driftChart(w: *Writer, a: *const Analysis, role: Role, threshold: f64) Writer.Error!void {
    const Item = struct { name: []const u8, value: f64, ks: bool };
    var items: [512]Item = undefined;
    var n: usize = 0;
    var total: usize = 0;
    for (a.columns) |*c| {
        if (c.use == .id) continue;
        const train = c.at(.train) orelse continue;
        const other = c.at(role) orelse continue;
        const v = switch (c.kind) {
            .numeric => drift.ks(train.sorted, other.sorted),
            .categorical => drift.tvd(train.level_counts, other.level_counts),
            .empty => continue,
        };
        total += 1;
        // Keep the largest `items.len`; ties keep file order.
        if (n < items.len) {
            items[n] = .{ .name = c.name, .value = v, .ks = c.kind == .numeric };
            n += 1;
        } else {
            var min_i: usize = 0;
            for (items[1..], 1..) |it, i| if (it.value < items[min_i].value) {
                min_i = i;
            };
            if (v > items[min_i].value) items[min_i] = .{ .name = c.name, .value = v, .ks = c.kind == .numeric };
        }
    }
    if (n == 0) return;
    const S = struct {
        fn more(_: void, x: Item, y: Item) bool {
            return x.value > y.value;
        }
    };
    std.mem.sort(Item, items[0..n], {}, S.more);
    const shown = @min(n, drift_rows_max);

    var top: f64 = threshold * 1.5;
    for (items[0..shown]) |it| top = @max(top, it.value);
    top = niceCeil(top);
    const row_h = 18.0;
    const plot_x = label_w + 8;
    const plot_w = chart_w - plot_x - pad_r - 40; // room for tip labels
    const h = top_pad + @as(f64, @floatFromInt(shown)) * row_h + bottom_pad;

    try w.writeAll("<div class=\"card\"><h3>");
    try roleTitle(w, a, role);
    try w.writeAll(" vs train</h3>");
    try w.writeAll("<p class=\"meta\">Kolmogorov–Smirnov statistic for numeric columns, total variation distance " ++
        "for categorical ones: 0 = same distribution, 1 = no overlap. ");
    try w.print("The line marks the flag threshold ({d}); values at or past it are bold.", .{threshold});
    if (shown < total) try w.print(" Largest {d} of {d} columns.", .{ shown, total });
    try w.print("</p><div class=\"chart\"><svg viewBox=\"0 0 {d} {d:.0}\" role=\"img\" aria-label=\"Distribution shift of each column, {s} vs train\">", .{ chart_w, h, roleName(role) });
    // Grid and ticks.
    for ([_]f64{ 0, 0.5, 1 }) |f| {
        const x = plot_x + f * plot_w;
        try w.print("<line class=\"grid\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ x, x, top_pad - 4, h - bottom_pad });
        try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{d}</text>", .{ x, h - 8, anchor(f), f * top });
    }
    for (items[0..shown], 0..) |it, i| {
        const y = top_pad + @as(f64, @floatFromInt(i)) * row_h;
        try w.writeAll("<g class=\"row\"><title>");
        try esc(w, it.name);
        try w.print(": {s} = {d:.4}</title>", .{ if (it.ks) "KS" else "total variation", it.value });
        try w.print("<rect class=\"hit\" x=\"0\" y=\"{d:.1}\" width=\"{d}\" height=\"{d}\"/>", .{ y, chart_w, row_h });
        try w.print("<text x=\"{d}\" y=\"{d:.1}\" text-anchor=\"end\">", .{ label_w, y + 13 });
        try truncLabel(w, it.name, 22);
        try w.writeAll("</text>");
        const len = it.value / top * plot_w;
        // One neutral colour: train/test/extra colours mean "which file",
        // so they cannot also mean "flagged". The flag is the bold value and the line.
        try hbar(w, plot_x, y + 4, len, 10, "var(--ink-3)");
        try w.print("<text class=\"tick{s}\" x=\"{d:.1}\" y=\"{d:.1}\">{d:.4}</text>", .{ if (it.value >= threshold) " flag" else "", plot_x + len + 6, y + 13, it.value });
        try w.writeAll("</g>");
    }
    const tx = plot_x + threshold / top * plot_w;
    try w.print("<line class=\"base\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ tx, tx, top_pad - 8, h - bottom_pad });
    try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d}\" text-anchor=\"middle\">flag ≥ {d}</text>", .{ tx, top_pad - 10, threshold });
    try w.writeAll("</svg></div></div>");
}

// -------------------------------------------------------------------- signal

const signal_rows_max = 40;

/// M2: features ranked by out-of-fold power, then the id and row-position
/// checks, then file-order autocorrelation.
fn signalSection(w: *Writer, a: *const Analysis) Writer.Error!void {
    if (a.signal.len == 0) return;
    var n_features: usize = 0;
    for (a.signal) |sc| n_features += @intFromBool(sc.subject == .feature);
    const shown_features = @min(n_features, signal_rows_max);
    const n_checks = a.signal.len - n_features;
    const rows = shown_features + n_checks;

    try w.writeAll("<h2>What predicts the target on its own</h2><div class=\"cards\"><div class=\"card\"><p class=\"meta\">");
    try w.print("Each column predicts the target alone, out of fold ({d} folds): every train row is predicted from the other folds' rows with the same level, value or bin. ", .{signal.folds});
    try w.writeAll(switch (a.signal_task) {
        .binary => "Power = 2·AUC − 1: 0 = no better than chance, 1 = perfect.",
        .regression => "Power = out-of-fold R²: the share of the target's variance predicted.",
        .multiclass => "Power = accuracy gained over always guessing the most common class, as a share of what was left to gain.",
    });
    try w.writeAll(" The id column and row position below should score 0; when they don't, the target leaks through the order of the file.");
    if (shown_features < n_features) try w.print(" Largest {d} of {d} features.", .{ shown_features, n_features });
    try w.writeAll("</p>");

    var top: f64 = 0;
    for (a.signal) |sc| top = @max(top, sc.power);
    top = @min(1.0, niceCeil(@max(top, 0.05)));
    const row_h = 18.0;
    const sep = 22.0;
    const plot_x = label_w + 8;
    const plot_w = chart_w - plot_x - pad_r - 70;
    const h = top_pad + @as(f64, @floatFromInt(rows)) * row_h + sep + bottom_pad;
    try w.print("<div class=\"chart\"><svg viewBox=\"0 0 {d} {d:.0}\" role=\"img\" aria-label=\"Predictive power of each column on its own\">", .{ chart_w, h });
    for ([_]f64{ 0, 0.5, 1 }) |f| {
        const x = plot_x + f * plot_w;
        try w.print("<line class=\"{s}\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ if (f == 0) "base" else "grid", x, x, top_pad - 4, h - bottom_pad });
        var buf: [16]u8 = undefined;
        try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{s}</text>", .{ x, h - 8, anchor(f), numText(&buf, f * top) });
    }
    // The leak checks sit below a gap, under their own label.
    const checks_y = top_pad + @as(f64, @floatFromInt(shown_features)) * row_h + sep;
    try w.print("<text class=\"tick\" x=\"{d}\" y=\"{d:.1}\" text-anchor=\"end\">leak checks · should be 0</text>", .{ label_w, checks_y - 2 });
    var i: usize = 0;
    var features_drawn: usize = 0;
    for (a.signal) |sc| {
        if (sc.subject == .feature) {
            if (features_drawn == shown_features) continue;
            features_drawn += 1;
        }
        const offset: f64 = if (sc.subject == .feature) 0 else sep;
        const y = top_pad + @as(f64, @floatFromInt(i)) * row_h + offset;
        i += 1;
        const name = if (sc.column) |ci| a.columns[ci].name else "row position";
        const leak = sc.subject != .feature and signal.isLeak(sc);
        try w.writeAll("<g class=\"row\"><title>");
        try esc(w, name);
        try w.print(": power {d:.4}", .{sc.power});
        if (sc.auc) |v| try w.print(", AUC {d:.4}, z {d:.1}", .{ v, sc.z.? });
        if (leak) try w.writeAll(" — leak");
        try w.print("</title><rect class=\"hit\" x=\"0\" y=\"{d:.1}\" width=\"{d}\" height=\"{d}\"/>", .{ y, chart_w, row_h });
        try w.print("<text x=\"{d}\" y=\"{d:.1}\" text-anchor=\"end\">", .{ label_w, y + 13 });
        try truncLabel(w, name, 22);
        try w.writeAll("</text>");
        const len = @min(sc.power, top) / top * plot_w;
        try hbar(w, plot_x, y + 4, len, 10, "var(--s-train)");
        try w.print("<text class=\"tick{s}\" x=\"{d:.1}\" y=\"{d:.1}\">{d:.4}{s}{s}</text>", .{ if (leak) " flag" else "", plot_x + len + 6, y + 13, sc.power, if (sc.subject == .id) " · id column" else "", if (leak) " · leak" else "" });
        try w.writeAll("</g>");
    }
    try w.writeAll("</svg></div>");
    if (a.order) |o| {
        const leak = @abs(o.stat) >= signal.leak_min and o.z >= signal.leak_z;
        try w.print("<p class=\"meta\">File order: lag-1 {s} of the target {d:.4} (z {d:.1}){s}.</p>", .{
            if (a.signal_task == .multiclass) "same-class excess" else "autocorrelation", o.stat, o.z,
            if (leak) " — <strong>neighbouring rows share their target more than chance</strong>" else ", consistent with no ordering",
        });
    }
    try w.writeAll("<details><summary>Table</summary><table><thead><tr><th>column</th><th>power</th>");
    if (a.signal_task == .binary) try w.writeAll("<th>AUC</th><th>z</th>");
    try w.writeAll("</tr></thead><tbody>");
    for (a.signal) |sc| {
        const name = if (sc.column) |ci| a.columns[ci].name else "row position";
        try w.writeAll("<tr><td>");
        try esc(w, name);
        if (sc.subject == .id) try w.writeAll(" (id column)");
        try w.print("</td><td>{d:.4}</td>", .{sc.power});
        if (a.signal_task == .binary) try w.print("<td>{d:.4}</td><td>{d:.1}</td>", .{ sc.auc orelse 0.5, sc.z orelse 0 });
        try w.writeAll("</tr>");
    }
    try w.writeAll("</tbody></table></details></div></div>\n");
}

// ---------------------------------------------------------------- adversarial

const importance_rows_max = 12;

/// M5: per comparison, the classifier's AUC and drift, then the features it
/// leans on (AUC lost when each is shuffled).
fn adversarialSection(w: *Writer, a: *const Analysis) Writer.Error!void {
    if (a.adversarial.len == 0) return;
    try w.writeAll("<h2>Can a model tell the files apart?</h2><div class=\"cards\">");
    for (a.adversarial) |r| {
        const drifted = adversarial.isDrift(r);
        try w.writeAll("<div class=\"card\"><h3>");
        try roleTitle(w, a, r.b);
        try w.writeAll(" vs train</h3><p class=\"meta\">");
        try w.print("Gradient-boosted trees learn to tell {d} {s} rows from {d} train rows and are scored on rows they did not see. ", .{ r.rows_per_side, roleName(r.b), r.rows_per_side });
        try w.writeAll("AUC 0.5 means the files cannot be told apart; drift = 2·AUC − 1 runs from 0 (same) to 1 (fully separable).</p>");
        try w.print("<div class=\"tiles\" style=\"margin-top:0\"><div class=\"tile\"><div class=\"l\">AUC</div><div class=\"v\">{d:.3}</div></div>" ++
            "<div class=\"tile\"><div class=\"l\">drift</div><div class=\"v\">{d:.3}</div></div>" ++
            "<div class=\"tile\"><div class=\"l\">z vs chance</div><div class=\"v\">{d:.1}</div></div></div>", .{ r.auc, r.drift, r.z });
        try w.print("<p class=\"meta\">{s}</p>", .{if (drifted)
            "<strong>The files differ: a model trained on train sees a different population in this file.</strong>"
        else if (r.z >= adversarial.z_min)
            "Slightly distinguishable, below the drift threshold."
        else
            "Consistent with one distribution."});

        // At chance there is nothing to attribute: importances are noise.
        const shown = if (r.z < adversarial.z_min) 0 else @min(r.top.len, importance_rows_max);
        if (shown == 0) {
            try w.writeAll("</div>");
            continue;
        }
        var top: f64 = 0.01;
        for (r.top[0..shown]) |imp| top = @max(top, imp.drop);
        top = niceCeil(top);
        const row_h = 18.0;
        const plot_x = label_w + 8;
        const plot_w = chart_w - plot_x - pad_r - 60;
        const h = top_pad + @as(f64, @floatFromInt(shown)) * row_h + bottom_pad;
        try w.print("<div class=\"chart\"><svg viewBox=\"0 0 {d} {d:.0}\" role=\"img\" aria-label=\"AUC lost when each feature is shuffled, {s} vs train\">", .{ chart_w, h, roleName(r.b) });
        try w.print("<text x=\"{d:.1}\" y=\"12\">AUC lost when the feature is shuffled</text>", .{plot_x});
        for ([_]f64{ 0, 0.5, 1 }) |q| {
            const x = plot_x + q * plot_w;
            var buf: [16]u8 = undefined;
            try w.print("<line class=\"{s}\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ if (q == 0) "base" else "grid", x, x, top_pad - 4, h - bottom_pad });
            try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{s}</text>", .{ x, h - 8, anchor(q), numText(&buf, q * top) });
        }
        for (r.top[0..shown], 0..) |imp, i| {
            const y = top_pad + @as(f64, @floatFromInt(i)) * row_h;
            const name = a.columns[imp.column].name;
            try w.writeAll("<g class=\"row\"><title>");
            try esc(w, name);
            try w.print(": AUC lost {d:.4}</title>", .{imp.drop});
            try w.print("<rect class=\"hit\" x=\"0\" y=\"{d:.1}\" width=\"{d}\" height=\"{d}\"/>", .{ y, chart_w, row_h });
            try w.print("<text x=\"{d}\" y=\"{d:.1}\" text-anchor=\"end\">", .{ label_w, y + 13 });
            try truncLabel(w, name, 22);
            try w.writeAll("</text>");
            const len = @max(0, imp.drop) / top * plot_w;
            try hbar(w, plot_x, y + 4, len, 10, seriesVar(r.b));
            try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\">{d:.4}</text>", .{ plot_x + len + 6, y + 13, imp.drop });
            try w.writeAll("</g>");
        }
        try w.writeAll("</svg></div><details><summary>Table</summary><table><thead><tr><th>feature</th><th>AUC lost when shuffled</th></tr></thead><tbody>");
        for (r.top) |imp| {
            try w.writeAll("<tr><td>");
            try esc(w, a.columns[imp.column].name);
            try w.print("</td><td>{d:.4}</td></tr>", .{imp.drop});
        }
        try w.writeAll("</tbody></table></details></div>");
    }
    try w.writeAll("</div>\n");
}

// -------------------------------------------------------------- associations

const heat_max = 40;
const heat_pairs_listed = 30;

/// M6: a heatmap of association strength between feature columns (file
/// order), then the strongest pairs as a table.
fn assocSection(w: *Writer, a: *const Analysis) Writer.Error!void {
    if (a.associations.len == 0) return;
    // Columns in the map: every feature with a pair; past `heat_max`, the
    // ones with the strongest pairs.
    var in_map: [heat_max]usize = undefined;
    var n: usize = 0;
    for (a.associations) |p| { // strongest first
        for ([_]usize{ p.a, p.b }) |ci| {
            if (n == heat_max) break;
            if (std.mem.findScalar(usize, in_map[0..n], ci) == null) {
                in_map[n] = ci;
                n += 1;
            }
        }
    }
    std.mem.sort(usize, in_map[0..n], {}, std.sort.asc(usize));
    var total: usize = 0;
    for (a.columns, 0..) |_, ci| {
        for (a.associations) |p| if (p.a == ci or p.b == ci) {
            total += 1;
            break;
        };
    }

    try w.writeAll("<h2>Which columns carry the same information</h2><div class=\"cards\"><div class=\"card\"><p class=\"meta\">");
    try w.print("Association between every pair of features on {d} train rows: Spearman's ρ for two numeric columns, Cramér's V for two categorical ones, the correlation ratio η for one of each. ", .{a.assoc_rows});
    try w.writeAll("Darker = stronger, from 0 (unrelated) to 1 (one determines the other); pairs at 0.9 or more are flagged as likely redundant. Missing values are left out pair by pair.");
    if (n < total) try w.print(" The {d} most associated of {d} columns.", .{ n, total });
    try w.writeAll("</p>");

    const label_space = 150.0;
    const top_space = 120.0;
    const cell = @min(22.0, (chart_w - label_space - pad_r) / @as(f64, @floatFromInt(n)));
    const grid = cell * @as(f64, @floatFromInt(n));
    const legend_h = 46.0;
    const h = top_space + grid + legend_h;
    try w.print("<div class=\"chart\"><svg viewBox=\"0 0 {d} {d:.0}\" role=\"img\" aria-label=\"Association strength between feature columns\">", .{ chart_w, h });
    try w.writeAll("<defs><linearGradient id=\"assoc-ramp\"><stop offset=\"0\" stop-color=\"var(--s-train)\" stop-opacity=\"0.04\"/><stop offset=\"1\" stop-color=\"var(--s-train)\" stop-opacity=\"1\"/></linearGradient></defs>");
    for (in_map[0..n], 0..) |ci, i| {
        const y = top_space + @as(f64, @floatFromInt(i)) * cell;
        const x = label_space + @as(f64, @floatFromInt(i)) * cell;
        try w.print("<text x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"end\" font-size=\"11\">", .{ label_space - 6, y + cell / 2 + 4 });
        try truncLabel(w, a.columns[ci].name, 22);
        try w.print("</text><text transform=\"translate({d:.1},{d:.1}) rotate(-55)\" font-size=\"11\">", .{ x + cell / 2 + 3, top_space - 6 });
        try truncLabel(w, a.columns[ci].name, 22);
        try w.writeAll("</text>");
    }
    for (in_map[0..n], 0..) |ri, i| for (in_map[0..n], 0..) |cj, j| {
        const x = label_space + @as(f64, @floatFromInt(j)) * cell;
        const y = top_space + @as(f64, @floatFromInt(i)) * cell;
        if (i == j) {
            try w.print("<rect x=\"{d:.1}\" y=\"{d:.1}\" width=\"{d:.1}\" height=\"{d:.1}\" fill=\"var(--grid)\"/>", .{ x + 1, y + 1, cell - 2, cell - 2 });
            continue;
        }
        const p = pairOf(a, ri, cj) orelse continue;
        try w.print("<rect x=\"{d:.1}\" y=\"{d:.1}\" width=\"{d:.1}\" height=\"{d:.1}\" fill=\"var(--s-train)\" fill-opacity=\"{d:.3}\"{s}><title>", .{
            x + 1,                                                                                   y + 1, cell - 2, cell - 2, 0.04 + 0.96 * p.strength(),
            if (p.strength() >= assoc.high) " stroke=\"var(--ink-1)\" stroke-width=\"1.5\"" else "",
        });
        try esc(w, a.columns[ri].name);
        try w.writeAll(" · ");
        try esc(w, a.columns[cj].name);
        try w.print(": {s} = {d:.3}</title></rect>", .{ p.method.symbol(), p.value });
    };
    // Legend: the ramp from 0 to 1, the flag threshold marked.
    const ly = top_space + grid + 18;
    const lw = 220.0;
    try w.print("<rect x=\"{d}\" y=\"{d:.1}\" width=\"{d}\" height=\"10\" fill=\"url(#assoc-ramp)\"/>", .{ label_space, ly, lw });
    for ([_]f64{ 0, 0.5, 1 }) |q| {
        var buf: [16]u8 = undefined;
        try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{s}</text>", .{ label_space + q * lw, ly + 24, anchor(q), numText(&buf, q) });
    }
    try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\">outlined: ≥ {d} (likely redundant)</text>", .{ label_space + lw + 14, ly + 9, assoc.high });
    try w.writeAll("</svg></div>");

    try w.writeAll("<details><summary>Strongest pairs</summary><table><thead><tr><th>pair</th><th>measure</th><th>value</th></tr></thead><tbody>");
    for (a.associations[0..@min(a.associations.len, heat_pairs_listed)]) |p| {
        try w.writeAll("<tr><td>");
        try esc(w, a.columns[p.a].name);
        try w.writeAll(" · ");
        try esc(w, a.columns[p.b].name);
        try w.print("</td><td>{s}</td><td>{d:.3}</td></tr>", .{ p.method.symbol(), p.value });
    }
    try w.writeAll("</tbody></table></details></div></div>\n");
}

/// M8: missing share per column and file (grouped bars), then the columns
/// that go missing together.
fn missingSection(w: *Writer, a: *const Analysis) Writer.Error!void {
    var cols: [64]usize = undefined;
    var n: usize = 0;
    var total: usize = 0;
    var top: f64 = 0;
    for (a.columns, 0..) |*c, ci| {
        if (c.use == .id) continue;
        var any = false;
        for ([_]Role{ .train, .@"test", .extra }) |r| if (c.at(r)) |p| {
            const m = p.missingCount(c.kind);
            any = any or m > 0;
            if (p.n > 0) top = @max(top, @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(p.n)));
        };
        if (!any) continue;
        total += 1;
        if (n < cols.len) {
            cols[n] = ci;
            n += 1;
        }
    }
    if (n == 0) return;
    const roles = [_]Role{ .train, .@"test", .extra };
    var present: [3]bool = .{ false, false, false };
    for (roles, 0..) |r, k| present[k] = a.table(r) != null;
    var n_series: usize = 0;
    for (present) |p| n_series += @intFromBool(p);

    try w.writeAll("<h2>Missing values</h2><div class=\"cards\"><div class=\"card\"><p class=\"meta\">Share of each file's rows missing a value, for every column with any. A column missing in test but never in train, or far more often, is flagged: a model learned nothing about it.");
    if (n < total) try w.print(" The first {d} of {d} columns.", .{ n, total });
    try w.writeAll("</p>");
    try legend(w, a);
    top = @min(1.0, niceCeil(@max(top, 0.001)));
    const band = @as(f64, @floatFromInt(n_series)) * (bar_h + bar_gap) + row_pad;
    const plot_x = label_w + 8;
    const plot_w = chart_w - plot_x - pad_r - 50;
    const h = top_pad + @as(f64, @floatFromInt(n)) * band + bottom_pad;
    try w.print("<div class=\"chart\"><svg viewBox=\"0 0 {d} {d:.0}\" role=\"img\" aria-label=\"Share of rows missing a value, per column and file\">", .{ chart_w, h });
    for ([_]f64{ 0, 0.5, 1 }) |q| {
        const x = plot_x + q * plot_w;
        var buf: [16]u8 = undefined;
        try w.print("<line class=\"{s}\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ if (q == 0) "base" else "grid", x, x, top_pad - 4, h - bottom_pad });
        try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{s}</text>", .{ x, h - 8, anchor(q), pctText(&buf, q * top) });
    }
    for (cols[0..n], 0..) |ci, i| {
        const c = &a.columns[ci];
        const y = top_pad + @as(f64, @floatFromInt(i)) * band;
        try w.writeAll("<g class=\"row\"><title>");
        try esc(w, c.name);
        for (roles) |r| if (c.at(r)) |p| {
            var buf: [16]u8 = undefined;
            try w.print(" · {s} {s} (", .{ roleName(r), pctText(&buf, if (p.n > 0) @as(f64, @floatFromInt(p.missingCount(c.kind))) / @as(f64, @floatFromInt(p.n)) else 0) });
            try count(w, p.missingCount(c.kind));
            try w.writeAll(")");
        };
        try w.print("</title><rect class=\"hit\" x=\"0\" y=\"{d:.1}\" width=\"{d}\" height=\"{d:.1}\"/>", .{ y, chart_w, band });
        try w.print("<text x=\"{d}\" y=\"{d:.1}\" text-anchor=\"end\">", .{ label_w, y + band / 2 + 4 - row_pad / 2 });
        try truncLabel(w, c.name, 22);
        try w.writeAll("</text>");
        var k: usize = 0;
        for (roles, present) |r, pr| {
            if (!pr) continue;
            defer k += 1;
            const p = c.at(r) orelse continue;
            const share = if (p.n > 0) @as(f64, @floatFromInt(p.missingCount(c.kind))) / @as(f64, @floatFromInt(p.n)) else 0;
            // Any nonzero share stays visible.
            const len = if (share > 0) @max(2.0, share / top * plot_w) else 0;
            try hbar(w, plot_x, y + @as(f64, @floatFromInt(k)) * (bar_h + bar_gap), len, bar_h, seriesVar(r));
        }
        try w.writeAll("</g>");
    }
    try w.writeAll("</svg></div>");
    if (a.missing_together.len > 0) {
        try w.writeAll("<details open><summary>Columns that go missing together (train)</summary><table><thead><tr><th>pair</th><th>φ</th><th>both missing</th></tr></thead><tbody>");
        for (a.missing_together) |p| {
            try w.writeAll("<tr><td>");
            try esc(w, a.columns[p.a].name);
            try w.writeAll(" · ");
            try esc(w, a.columns[p.b].name);
            try w.print("</td><td>{d:.3}</td><td>", .{p.r});
            try count(w, p.both);
            try w.writeAll("</td></tr>");
        }
        try w.writeAll("</tbody></table></details>");
    }
    try w.writeAll("</div></div>\n");
}

fn pairOf(a: *const Analysis, x: usize, y: usize) ?assoc.Pair {
    for (a.associations) |p| if ((p.a == x and p.b == y) or (p.a == y and p.b == x)) return p;
    return null;
}

// ------------------------------------------------------------------- columns

fn columns(w: *Writer, a: *const Analysis) Writer.Error!void {
    try w.writeAll("<h2>Columns</h2><div class=\"filters\"><input id=\"q\" type=\"search\" placeholder=\"Filter columns by name\" aria-label=\"Filter columns by name\">");
    try legend(w, a);
    try w.writeAll("</div>");
    switch (a.target_mode) {
        .binary => |b| {
            try w.writeAll("<p class=\"sub\">Left: share of each file's rows per level, value or bin. Right: share of train rows with ");
            try esc(w, a.columns[a.target.?].name);
            try w.writeAll(" = ");
            try esc(w, b.label);
            try w.writeAll(" (dots; the line is the overall rate). Features are in the order of the signal ranking above.</p>");
        },
        .mean => {
            try w.writeAll("<p class=\"sub\">Left: share of each file's rows per level, value or bin. Right: mean ");
            try esc(w, a.columns[a.target.?].name);
            try w.writeAll(" per row (dots; the line is the overall mean). Features are in the order of the signal ranking above.</p>");
        },
        .none => {},
    }
    try w.writeAll("<div class=\"cards\">");
    // Target first, then features in the M1 ranking, then everything else.
    if (a.target) |ti| try card(w, a, ti);
    for (a.target_rates) |f| if (a.columns[f.column].use == .feature) try card(w, a, f.column);
    for (a.columns, 0..) |c, i| {
        if (c.use == .target) continue;
        var ranked = false;
        for (a.target_rates) |f| ranked = ranked or (f.column == i and c.use == .feature);
        if (!ranked) try card(w, a, i);
    }
    try w.writeAll("</div>\n");
}

fn featureOf(a: *const Analysis, ci: usize) ?*const target_rate.Feature {
    for (a.target_rates) |*f| if (f.column == ci) return f;
    return null;
}

fn card(w: *Writer, a: *const Analysis, ci: usize) Writer.Error!void {
    const c = &a.columns[ci];
    try w.writeAll("<article class=\"card\" data-name=\"");
    try esc(w, c.name);
    try w.writeAll("\"><h3>");
    try esc(w, c.name);
    try w.writeAll("</h3><div class=\"badges\">");
    switch (c.use) {
        .id => try w.writeAll("<span class=\"badge\">id</span>"),
        .target => try w.writeAll("<span class=\"badge\">target</span>"),
        .feature => {},
    }
    switch (c.kind) {
        .numeric => if (c.discrete) |d| {
            var b0: [40]u8 = undefined;
            var b1: [40]u8 = undefined;
            try w.print("<span class=\"badge\">{s} · {d} values {s}–{s}</span>", .{ d.kind.label(), d.values.len, numText(&b0, d.values[0]), numText(&b1, d.values[d.values.len - 1]) });
        } else try w.print("<span class=\"badge\">{s}</span>", .{if (c.integral) "integer" else "decimal"}),
        .categorical => try w.print("<span class=\"badge\">categorical · {d} levels</span>", .{c.levels.len}),
        .empty => try w.writeAll("<span class=\"badge\">empty</span>"),
    }
    const f = featureOf(a, ci);
    for (a.signal) |sc| if (sc.column == ci) try w.print("<span class=\"badge\">power {d:.4}</span>", .{sc.power});
    if (f) |ft| if (ft.eta2) |e| try w.print("<span class=\"badge\">η² {d:.4}</span>", .{e});
    try w.writeAll("</div><div class=\"meta\">missing ");
    var first = true;
    for ([_]Role{ .train, .@"test", .extra }) |r| {
        const p = c.at(r) orelse continue;
        if (!first) try w.writeAll(" · ");
        first = false;
        try w.print("{s} ", .{roleName(r)});
        try count(w, p.missingCount(c.kind));
    }
    if (c.kind == .numeric) if (c.at(.train) orelse c.at(.@"test")) |p| if (p.sorted.len > 0) {
        var b0: [40]u8 = undefined;
        var b1: [40]u8 = undefined;
        var b2: [40]u8 = undefined;
        try w.print(" — min {s} · median {s} · max {s}", .{ numText(&b0, p.quantile(0)), numText(&b1, p.quantile(0.5)), numText(&b2, p.quantile(1)) });
    };
    // M7: the shape in numbers.
    if (stats.statsOf(a, ci)) |e| {
        var b0: [40]u8 = undefined;
        var b1: [40]u8 = undefined;
        if (!std.math.isNan(e.mean))
            try w.print("<br>mean {s} · sd {s} · skew {d:.2} · excess kurtosis {d:.1}", .{ numText(&b0, e.mean), numText(&b1, e.sd), e.skew, e.kurtosis });
        if (e.zeros > 0) try w.print(" · zeros {d:.1}%", .{100 * e.zeros});
        if (e.negatives > 0) try w.print(" · negative {d:.1}%", .{100 * e.negatives});
        if (!std.math.isNan(e.imbalance)) try w.print("<br>imbalance {d:.2} (0 = even, 1 = one level)", .{e.imbalance});
    }
    try w.writeAll("</div>");

    // This column's findings.
    var any = false;
    for (a.findings.items) |fd| {
        const col = fd.column orelse continue;
        if (!std.mem.eql(u8, col, c.name)) continue;
        if (!any) try w.writeAll("<ul class=\"findings\">");
        any = true;
        try findingItem(w, fd, false);
    }
    if (any) try w.writeAll("</ul>");

    if (f) |ft| {
        try rowChart(w, a, c, ft);
        try rowTable(w, a, ft);
    }
    try spellingTable(w, a, ci);
    try w.writeAll("</article>\n");
}

/// Two panels sharing one row axis: each file's share of rows (grouped
/// bars) and, for a feature of a dataset with a target, the target rate
/// (dots, joined for ordered bins/values).
fn rowChart(w: *Writer, a: *const Analysis, c: *const Column, f: *const target_rate.Feature) Writer.Error!void {
    if (f.rows.len == 0) return;
    const roles = [_]Role{ .train, .@"test" };
    var n_series: usize = 1;
    var has_test = false;
    for (f.rows) |r| has_test = has_test or r.test_share != null;
    if (has_test) n_series = 2;

    var has_rate = false;
    var has_extra_rate = false;
    for (f.rows) |r| {
        has_rate = has_rate or r.rate != null;
        has_extra_rate = has_extra_rate or r.extra_rate != null;
    }
    const band = @as(f64, @floatFromInt(n_series)) * bar_h + @as(f64, @floatFromInt(n_series - 1)) * bar_gap + row_pad;
    const n_rows: f64 = @floatFromInt(f.rows.len);
    const h = top_pad + n_rows * band + bottom_pad;
    const dist_x = label_w + 8;
    const rate_w: f64 = if (has_rate) 170 else 0;
    const gap: f64 = if (has_rate) 36 else 0;
    const dist_w = chart_w - dist_x - pad_r - rate_w - gap;
    const rate_x = dist_x + dist_w + gap;

    var top: f64 = 0;
    for (f.rows) |r| top = @max(top, @max(r.train_share, r.test_share orelse 0));
    top = @min(1.0, niceCeil(top));

    // Rate scale: 0–1 for a binary target; the rates' own range for a mean.
    var lo: f64 = 0;
    var hi: f64 = 1;
    if (has_rate and a.target_mode == .mean) {
        lo = std.math.inf(f64);
        hi = -std.math.inf(f64);
        for (f.rows) |r| for ([_]?f64{ r.rate, r.extra_rate }) |v| if (v) |x| {
            lo = @min(lo, x);
            hi = @max(hi, x);
        };
        const span = if (hi > lo) hi - lo else @max(@abs(hi), 1);
        lo -= span * 0.05;
        hi += span * 0.05;
    }
    const rx = struct {
        fn at(x: f64, l: f64, hgh: f64, x0: f64, wid: f64) f64 {
            return x0 + (x - l) / (hgh - l) * wid;
        }
    }.at;

    try w.print("<div class=\"chart\"><svg viewBox=\"0 0 {d} {d:.0}\" role=\"img\" aria-label=\"", .{ chart_w, h });
    try esc(w, c.name);
    try w.writeAll(": share of rows per level or bin");
    if (has_rate) try w.writeAll(", and target rate");
    try w.writeAll("\">");

    // Panel titles, grid, ticks.
    try w.print("<text x=\"{d:.1}\" y=\"12\">share of rows</text>", .{dist_x});
    for ([_]f64{ 0, 0.5, 1 }) |q| {
        const x = dist_x + q * dist_w;
        var buf: [16]u8 = undefined;
        try w.print("<line class=\"{s}\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ if (q == 0) "base" else "grid", x, x, top_pad - 4, h - bottom_pad });
        try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{s}</text>", .{ x, h - 8, anchor(q), pctText(&buf, q * top) });
    }
    if (has_rate) {
        try w.print("<text x=\"{d:.1}\" y=\"12\">{s}</text>", .{ rate_x, if (a.target_mode == .mean) "target mean" else "target rate" });
        for ([_]f64{ 0, 0.5, 1 }) |q| {
            const x = rate_x + q * rate_w;
            const v = lo + q * (hi - lo);
            try w.print("<line class=\"grid\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ x, x, top_pad - 4, h - bottom_pad });
            var buf: [24]u8 = undefined;
            const label = if (a.target_mode == .mean) std.fmt.bufPrint(&buf, "{d:.3}", .{v}) catch "?" else pctText(&buf, v);
            try w.print("<text class=\"tick\" x=\"{d:.1}\" y=\"{d:.1}\" text-anchor=\"{s}\">{s}</text>", .{ x, h - 8, anchor(q), label });
        }
    }

    // Rows.
    for (f.rows, 0..) |r, i| {
        const y = top_pad + @as(f64, @floatFromInt(i)) * band;
        try w.writeAll("<g class=\"row\"><title>");
        try esc(w, r.label);
        var buf: [16]u8 = undefined;
        try w.print(" — train {s} (", .{pctText(&buf, r.train_share)});
        try count(w, r.train_count);
        try w.writeAll(" rows)");
        if (r.test_share) |ts| try w.print(" · test {s}", .{pctText(&buf, ts)});
        if (r.rate) |rt| if (a.target_mode == .mean) try w.print(" · mean {d:.4}", .{rt}) else try w.print(" · rate {s}", .{pctText(&buf, rt)});
        if (r.extra_rate) |er| if (a.target_mode == .mean) try w.print(" · extra mean {d:.4}", .{er}) else try w.print(" · extra rate {s}", .{pctText(&buf, er)});
        try w.print("</title><rect class=\"hit\" x=\"0\" y=\"{d:.1}\" width=\"{d}\" height=\"{d:.1}\"/>", .{ y, chart_w, band });
        try w.print("<text x=\"{d}\" y=\"{d:.1}\" text-anchor=\"end\">", .{ label_w, y + band / 2 + 4 - row_pad / 2 });
        try truncLabel(w, r.label, 22);
        try w.writeAll("</text>");
        for (roles[0..n_series], 0..) |role, k| {
            const v = if (role == .train) r.train_share else (r.test_share orelse 0);
            const by = y + @as(f64, @floatFromInt(k)) * (bar_h + bar_gap);
            try hbar(w, dist_x, by, v / top * dist_w, bar_h, seriesVar(role));
        }
        try w.writeAll("</g>");
    }

    if (has_rate) {
        // Overall rate / mean as a reference line.
        var all_sum: f64 = 0;
        var all_n: f64 = 0;
        for (f.rows) |r| if (r.rate) |rt| {
            const k: f64 = @floatFromInt(r.train_count);
            all_sum += rt * k;
            all_n += k;
        };
        if (all_n > 0) {
            const x = rx(all_sum / all_n, lo, hi, rate_x, rate_w);
            try w.print("<line class=\"base\" x1=\"{d:.1}\" x2=\"{d:.1}\" y1=\"{d}\" y2=\"{d:.1}\"/>", .{ x, x, top_pad - 4, h - bottom_pad });
        }
        const ordered = c.kind == .numeric;
        for ([_]bool{ true, false }) |is_train| {
            if (!is_train and !has_extra_rate) continue;
            const color = if (is_train) "var(--s-train)" else "var(--s-extra)";
            if (ordered) {
                try w.print("<polyline fill=\"none\" stroke=\"{s}\" stroke-width=\"2\" stroke-linejoin=\"round\" stroke-linecap=\"round\" points=\"", .{color});
                for (f.rows, 0..) |r, i| {
                    if (r.kind != .value) continue;
                    const v = (if (is_train) r.rate else r.extra_rate) orelse continue;
                    const y = top_pad + @as(f64, @floatFromInt(i)) * band + (band - row_pad) / 2;
                    try w.print("{d:.1},{d:.1} ", .{ rx(v, lo, hi, rate_x, rate_w), y });
                }
                try w.writeAll("\"/>");
            }
            for (f.rows, 0..) |r, i| {
                const v = (if (is_train) r.rate else r.extra_rate) orelse continue;
                const y = top_pad + @as(f64, @floatFromInt(i)) * band + (band - row_pad) / 2;
                try w.print("<circle cx=\"{d:.1}\" cy=\"{d:.1}\" r=\"4\" fill=\"{s}\" stroke=\"var(--surface)\" stroke-width=\"2\"/>", .{ rx(v, lo, hi, rate_x, rate_w), y, color });
            }
        }
    }
    try w.writeAll("</svg></div>");
}

/// M3: spellings that share a base form but are separate levels, with rows
/// per file. Open by default: it is the finding, not a detail.
fn spellingTable(w: *Writer, a: *const Analysis, ci: usize) Writer.Error!void {
    var any = false;
    for (a.spelling_groups) |g| any = any or g.column == ci;
    if (!any) return;
    var has = [3]bool{ false, false, false };
    for (a.spelling_groups) |g| if (g.column == ci) for (g.spellings) |sp| for (sp.rows, 0..) |k, i| {
        has[i] = has[i] or k > 0;
    };
    try w.writeAll("<details open><summary>Spelling variants (separate levels; --fold=spelling merges them)</summary><table><thead><tr><th>spelling</th>");
    for ([_][]const u8{ "train", "test", "extra" }, has) |name, h| if (h) try w.print("<th>{s}</th>", .{name});
    try w.writeAll("</tr></thead><tbody>");
    for (a.spelling_groups) |g| {
        if (g.column != ci) continue;
        for (g.spellings, 0..) |sp, i| {
            try w.print("<tr{s}><td>", .{if (i == 0) " style=\"border-top:2px solid var(--axis)\"" else ""});
            try w.print("{f}", .{strings.visibleHtml(sp.text)});
            try w.writeAll("</td>");
            for (sp.rows, has) |k, h| if (h) {
                try w.writeAll("<td>");
                try count(w, k);
                try w.writeAll("</td>");
            };
            try w.writeAll("</tr>");
        }
    }
    try w.writeAll("</tbody></table></details>");
}

/// The chart's numbers as a table: every value reachable without hovering.
fn rowTable(w: *Writer, a: *const Analysis, f: *const target_rate.Feature) Writer.Error!void {
    var has_test = false;
    var has_rate = false;
    var has_extra = false;
    for (f.rows) |r| {
        has_test = has_test or r.test_share != null;
        has_rate = has_rate or r.rate != null;
        has_extra = has_extra or r.extra_rate != null;
    }
    const rate_head = if (a.target_mode == .mean) "mean" else "rate";
    try w.writeAll("<details><summary>Table</summary><table><thead><tr><th>row</th><th>train rows</th><th>train</th>");
    if (has_test) try w.writeAll("<th>test</th>");
    if (has_rate) try w.print("<th>{s}</th>", .{rate_head});
    if (has_extra) try w.print("<th>extra {s}</th>", .{rate_head});
    try w.writeAll("</tr></thead><tbody>");
    for (f.rows) |r| {
        var buf: [16]u8 = undefined;
        try w.writeAll("<tr><td>");
        try esc(w, r.label);
        try w.writeAll("</td><td>");
        try count(w, r.train_count);
        try w.print("</td><td>{s}</td>", .{pctText(&buf, r.train_share)});
        if (has_test) try w.print("<td>{s}</td>", .{if (r.test_share) |t| pctText(&buf, t) else "–"});
        for ([_]bool{ has_rate, has_extra }, [_]?f64{ r.rate, r.extra_rate }) |show, v| {
            if (!show) continue;
            if (v) |x| {
                if (a.target_mode == .mean) try w.print("<td>{d:.4}</td>", .{x}) else try w.print("<td>{s}</td>", .{pctText(&buf, x)});
            } else try w.writeAll("<td>–</td>");
        }
        try w.writeAll("</tr>");
    }
    try w.writeAll("</tbody></table></details>");
}

// ------------------------------------------------------------------ tests

const testing = std.testing;
const tbl = @import("table.zig");

fn render(arena: std.mem.Allocator, train: []const u8, tst: ?[]const u8) ![]const u8 {
    var tables: std.ArrayList(tbl.Table) = .empty;
    try tables.append(arena, try tbl.parse(arena, .train, "train.csv", train));
    if (tst) |t| try tables.append(arena, try tbl.parse(arena, .@"test", "test.csv", t));
    const a = try an.analyze(arena, tables.items, .{});
    var buf: Writer.Allocating = .init(arena);
    try write(&buf.writer, &a, .{});
    return buf.written();
}

test "esc and count" {
    var buf: Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try esc(&buf.writer, "<a href=\"x\">&'</a>");
    try count(&buf.writer, 1234567);
    try count(&buf.writer, 12);
    try testing.expectEqualStrings("&lt;a href=&quot;x&quot;&gt;&amp;&#39;&lt;/a&gt;1,234,56712", buf.written());
}

test "a hostile column name or level is escaped everywhere, never markup" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const html = try render(arena_state.allocator(), "id,\"<script>alert(1)</script>\",y\n0,\"<img src=x onerror=alert(2)>\",1\n1,b,0\n", "id,\"<script>alert(1)</script>\"\n2,b\n");
    // The only <script> tag is the report's own, at the end.
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, html, "<script>"));
    try testing.expect(std.mem.find(u8, html, "<img") == null);
    try testing.expect(std.mem.find(u8, html, "&lt;script&gt;alert(1)&lt;/script&gt;") != null);
    try testing.expect(std.mem.find(u8, html, "&lt;img src=x onerror=alert(2)&gt;") != null);
}

test "spelling variants get a table in their column's card, escaped" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const html = try render(arena_state.allocator(), "id,c\n0,New York\n1,new-york\n2,<b>NY</b>\n3,NY\n", null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, html, "Spelling variants (separate levels"));
    try testing.expect(std.mem.find(u8, html, "<td>new-york</td>") != null);
    try testing.expect(std.mem.find(u8, html, "<b>NY") == null);
    try testing.expect(std.mem.find(u8, html, "&lt;b&gt;NY&lt;/b&gt;") != null);
}

test "an invisible character is visible everywhere a value appears" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const html = try render(arena_state.allocator(), "id,c,y\n0,New York,1\n1,New\u{00A0}York,0\n2,New York,1\n", null);
    // Chart label, tooltip, table row, spelling table, findings.
    try testing.expect(std.mem.count(u8, html, "New&lt;U+00A0&gt;York") >= 4);
    try testing.expect(std.mem.find(u8, html, "New\u{00A0}York") == null);
}

test "page is self-contained: no external fetches" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const html = try render(arena_state.allocator(), "id,x,c,y\n0,1.5,a,1\n1,2.5,b,0\n2,3,a,1\n", "id,x,c\n3,2,b\n");
    try testing.expect(std.mem.find(u8, html, "http") == null);
    try testing.expect(std.mem.find(u8, html, " src=") == null);
    try testing.expect(std.mem.startsWith(u8, html, "<!doctype html>"));
    try testing.expect(std.mem.endsWith(u8, html, "</html>\n"));
}

test "one chart per column with rows, rate panel only with a target, table view for each" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const with_target = try render(arena, "id,x,c,y\n0,1.5,a,1\n1,2.5,b,0\n2,3,a,1\n", "id,x,c\n3,2,b\n");
    // Charts: x, c, y (target), the drift chart and the signal chart.
    try testing.expectEqual(@as(usize, 5), std.mem.count(u8, with_target, "<svg "));
    try testing.expectEqual(@as(usize, 4), std.mem.count(u8, with_target, "<summary>Table</summary>"));
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, with_target, ">target rate</text>"));
    const no_target = try render(arena, "id,x\n0,1\n1,2\n", null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, no_target, "<svg "));
    try testing.expect(std.mem.find(u8, no_target, "target rate") == null);
}

test "hbar: rounded data end, square baseline, nothing for zero length" {
    var buf: Writer.Allocating = .init(testing.allocator);
    defer buf.deinit();
    try hbar(&buf.writer, 10, 20, 0, 8, "red");
    try testing.expectEqual(@as(usize, 0), buf.written().len);
    try hbar(&buf.writer, 10, 20, 50, 8, "red");
    try testing.expectEqualStrings("<path fill=\"red\" d=\"M10.0,20.0H56.0Q60.0,20.0 60.0,24.0V24.0Q60.0,28.0 56.0,28.0H10.0Z\"/>", buf.written());
    // Shorter than the corner radius: the radius shrinks to the length, so
    // the path never runs backwards past its own baseline.
    buf.clearRetainingCapacity();
    try hbar(&buf.writer, 10, 20, 2, 8, "red");
    try testing.expectEqualStrings("<path fill=\"red\" d=\"M10.0,20.0H10.0Q12.0,20.0 12.0,22.0V26.0Q12.0,28.0 10.0,28.0H10.0Z\"/>", buf.written());
}

test "niceCeil" {
    try testing.expectEqual(@as(f64, 0.5), niceCeil(0.46));
    try testing.expectEqual(@as(f64, 0.2), niceCeil(0.2));
    try testing.expectApproxEqAbs(@as(f64, 0.8), niceCeil(0.51 * 1.5), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.12), niceCeil(0.10005), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.03), niceCeil(0.03), 1e-12);
}

test "numText" {
    var buf: [40]u8 = undefined;
    try testing.expectEqualStrings("42", numText(&buf, 42));
    try testing.expectEqualStrings("-3", numText(&buf, -3));
    try testing.expectEqualStrings("0.4978", numText(&buf, 0.4978118668822066));
    try testing.expectEqualStrings("1.5", numText(&buf, 1.5));
    try testing.expectEqualStrings("5.830e-5", numText(&buf, 0.00005830073554957682));
}
