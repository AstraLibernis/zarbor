# The model-training family: a map

**Status (2026-12-15):** F0-F3 done, LATER-D3 done (in zstrata); F4 and F5 done 2026-12-15 (version 0.7.0). Merged into `main` on
2026-12-14 (owner: "merge up to this point"), with every check passing and the outputs identical
byte for byte to the original zneuro and zscour (verify.sh); the work continues on `main`. The
zneuro and zscour repositories: local copies deleted, the GitHub ones deleted by the owner (checked 2026-12-15). Per-step status: plans/zarbor/PLAN.md section 8. Handoff with every reference and the next
steps: `~/workspace/notes/family-handoff.md` (outside git). `zig build test-tsan`'s occasional
data races predate the family work (std allocator + `mremap`, timing-dependent; plans/zarbor/PLAN.md section 8). The
appendix still names files by their old project paths (`zneuro/src/x.zig` is now
`neurons/src/x.zig`, `zscour/src/x.zig` is `audit/src/x.zig`). Since F4 N3 (2026-12-15) neurons'
sources are in four folders: `neurons/src/engine/` (spec, reference, cpu, vulkan, vk_trainer,
trainer, placement, eval, sweep, data, fit, targets, recipe, rowmath, simd, conv, runner,
assemble), `table/` (table, model, runrec, table_cv, groups), `challenges/` (challenges,
challenge_types, checkable, volumes, timestack), `cli/` (main, and since N4 one file per command: train, predict, challenge, errors, with shared);
`root.zig` stays in `neurons/src/`; `capability.zig` moved to `test/neurons/` with every test (W3, 2026-12-16).

Made 2026-12-01, before anything moves. It answers, for every file of the three projects,
what it does, where it goes and what happens to it; and it lists every duplicate, every
cross-cutting convention and every decision still open. The phases that act on it are in
`plans/zarbor/PLAN.md` section 8. When a phase moves a file, this map is updated in the same
commit.

## The decisions so far (owner, 2026-12-01)

1. Trees and networks share nothing inside the model and everything around it: the shared
   parts become **base** modules; the engines are individual to their tasks.
2. **One repository, zarbor grown into it.** zneuro moves in with its history.
3. The network engine is called **neurons**.
4. **zscour belongs in zarbor** too, as the **audit** part.
5. Engines are always compared with each other, never run alone: a **compare** part.

## Today: three projects

| Project | What it is | Zig files | Lines | Commits | Tags | Licence | Depends on |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| zarbor | gradient-boosted trees, random forest, linear; CLI `zarbor` (train, predict, blend, cv, tune, explain, info, profile); run records, SHAP, permutation | 85 | 29,542 | 172 | v0.4.0-v0.6.1 | LGPL-3.0+ | nothing (zsift copied in) |
| zneuro | neural networks, CPU and Vulkan; CLI `zneuro` (train, predict, challenge, errors); raw tables, hubs, the error map; 17 experiments | 55 | 20,058 | 102 | v0.1.0 | LGPL-3.0+ | zstrata (pool, sorts, gpu), zarbor 39366d5 |
| zscour | audits a dataset's CSV files before modelling (well-formed, signal, leaks, drift); CLI `zscour`; text and HTML report; cleaned copies | 28 | 8,979 | 18 | v0.1.0, v0.1.1 | **GPL-3.0+** | zarbor bd15c83 (trees for adversarial validation), zstrata (sorts); zsift copied in |

Outside the family, depending on it: **zvklab** pins zarbor c05daaa (and zscour pins
bd15c83 until it moves in). Pins are fixed commits, so nothing breaks; the root package
keeps exporting the module `zarbor` so a later bump still works.

## The family

```
                       ┌──────────────────────────────────────────┐
                       │ base   (src/base/, std only)             │
                       │ pool · csv(+zsift) · folds · record ·    │
                       │ inspect · errors · errmap · [metric]     │
                       └───────▲───────────▲───────────▲──────────┘
                               │           │           │
          ┌────────────────────┴┐   ┌──────┴───────┐  ┌┴─────────────────┐
          │ trees  (root, src/) │   │ neurons      │  │ audit  (audit/)  │
          │ gbdt · forest ·     │   │ (neurons/)   │  │ today's zscour   │
          │ linear · symmetric  │   │ + zstrata    │  │ + zstrata sorts  │
          └──────────▲──────────┘   └──────▲───────┘  └────────▲─────────┘
                     │                     │                   │
                     └──────────┬──────────┴───────────────────┘
                         ┌──────┴──────────────────────────┐
                         │ compare  (compare/)             │
                         │ every engine, same folds, one   │
                         │ scoreboard and error map each   │
                         └─────────────────────────────────┘
```

| Part | Where | Package | Depends on | Licence |
| --- | --- | --- | --- | --- |
| base | `src/base/` | the root package, each module exported by name | std; `csv` uses `pool` | LGPL-3.0+ |
| trees | `src/` (as today) | the root package, module `zarbor` | base | LGPL-3.0+ |
| neurons | `neurons/` | its own `build.zig`, `build.zig.zon` | root (path `..`), zstrata | LGPL-3.0+ |
| audit | `audit/` | its own package | root (path `..`), zstrata | LGPL-3.0+ (relicensed from GPL, D1) |
| compare | `compare/` | its own package | root, neurons, (audit) | LGPL-3.0+ |

The root never depends on neurons, audit or compare: building trees fetches no GPU stack and
no zstrata.

## Duplicates and overlaps (each gets one home)

| # | The same job | Where today | One home | Note |
| --- | --- | --- | --- | --- |
| 1 | CSV parser (zsift v0.4, commit a0e581c) | `zarbor/src/vendor/zsift/`, `zscour/src/vendor/zsift/` (identical code; zsift itself is at v0.5.0) | base/csv | refresh to v0.5.0 is a separate, later step |
| 2 | Dealing rows into folds | `zarbor/src/cv.zig` `assignFolds` (neurons already calls it); `zscour/src/signal.zig` its own 4 folds | base/folds | audit's 4 folds may be deliberate: read before merging (D6) |
| 3 | Equal-count bins that keep tied values together | `zarbor/src/bin_edges.zig` (tree quantisation, with policies), `zscour/src/target_rate.zig` `binEdges`, `zneuro/src/errors.zig` `numberKeys` (the tie bug fixed 2026-12-01 that zscour had already solved), `zneuro/src/table.zig` `fitNumber` (bins as inputs) | base/bins (new) for the three that only need cut points; trees keep their quantiser | compare the four on one column before merging |
| 4 | Thread pool | `zarbor/src/pool.zig`; zstrata `Pool` (neurons; zarbor's pool also used once in `zneuro/src/table.zig`) | base/pool, or zstrata's for all (D3) | **zstrata's for all** (D3 done 2026-12-14): base module `zstrata`, a folded copy |
| 5 | Radix sort of floats | `zarbor/src/radix.zig` (48 lines); zstrata `sort.floats`, `sort.floatIndex` (zscour) | one of them (D3) | zscour moved to zstrata's sorts on purpose (commit 892a333). **zstrata's for all** (D3 done 2026-12-14): `sort.radix` with `f32Key` for AUC and the profile |
| 6 | Run-record reading | only `zneuro/src/errors_records.zig` (`field`, `text`, predictions, data path); the writer is `zarbor/src/record.zig` | base/record | `zarbor runs` (R5) needs it too |
| 7 | "Which rows share a key" | `zneuro/experiments/hubgroups.zig` (`TextIds`, `groupsOf`, `Column.parse`), `zneuro/src/errors.zig` (`textKeys`, `levelKeys`) and `errors_records.zig` (key specs) | base/errors | |
| 8 | Column statistics before any model | `zarbor/src/csv_profile.zig` (`zarbor profile`), `zscour/src/stats.zig`, `analyze.zig` | base/profile (owner 2026-12-04; the map first said audit) | done 2026-12-04: `src/base/profile.zig`, byte for byte. "A view of audit" would have changed the printed numbers and made trees depend on audit; one rule for both is LATER-PROFILE (PLAN section 8) |
| 9 | Model-agnostic metrics (AUC, accuracy, log loss) | `zarbor/src/metric.zig` (tied to the objective enum); zscour calls `zarbor.metric.auc`; neurons computes accuracy itself in `tablecv`, `hubgroups` | base/metric (D4) | |
| 10 | Table cross-validation loop | `zneuro/experiments/tablecv.zig` `crossValidate` (also used by `shapes`), a second loop in `hubgroups.zig`; trees' `zarbor/src/cv.zig` | neurons library (F4); compare drives both engines | |
| 11 | Mutation check (break a line, see a test fail, restore) | `zscour/tools/mutate.zig`; done by hand in zarbor and zneuro | family tools | done 2026-12-02: `tools/mutate.zig`, steps `mutate`, `neurons-mutate`, `audit-mutate` |
| 12 | HTML report pages | `zscour/src/html.zig` (audit report), `zneuro/src/errors_page.html` (error map), `zneuro/docs/view/*` (experiment pages) | each stays with its part; shared colours and type later (D9) | being removed (owner 2026-12-15, PLAN W3): **closed: HTML removed 2026-12-15** (owner; PLAN W3 H2-H5: audit report, error map page, compare page, bench figure, neurons docs/view), to be rebuilt as one family page |
| 13 | Measurement notes | `docs/measurements.md` in all three; `zneuro/docs/history/*.tsv`; `zarbor/bench/tools.zig` | one `docs/measurements.md` with a section per part; histories stay per part | done 2026-12-04: sections Trees, Neurons, Audit |
| 14 | Argument syntax | zarbor `--key=value` (`src/cli/args.zig`); zneuro `--key value`; zneuro experiments `key=value`; zscour its own `parseArgs` | one syntax for the family CLI (D2) | changes what the owner types: decide first |

## Conventions that differ

| Convention | zarbor | zneuro | zscour | Family (proposed) |
| --- | --- | --- | --- | --- |
| Where tests live | `src/test/*_test.zig` (21 files), `tests.zig` root | in the file they test (31 files) | in the file (15 files) | all in `test/<part>/`, reaching the code by module name (D5, done 2026-12-16) |
| Regression fence | `zig build golden` (CLI output vs expected) | `zig build capability` (13 problems) | mutation checks | all kept, one `zig build check-all` runs them |
| Thread sanitizer | `test-tsan` | none | `test-tsan` | every part |
| Plan | `plans/zarbor/PLAN.md` sections 1-8 | `plans/zarbor/PLAN.md` + `docs/archive/` | `plans/zarbor/PLAN.md` M0-M10 | one family PLAN (sections per part), the old ones archived (D7) |
| Versions | v0.6.1 | 0.1.0 | v0.1.1 | one version for the repository (D8) |
| Binaries | `zarbor` | `zneuro`, 21 experiment tools | `zscour` | D2 |

## Open decisions for the owner

| # | Decision | Options | Proposed / **decided** |
| --- | --- | --- | --- |
| D1 | zscour's licence | keep GPL-3.0+ (then audit stays its own package and nothing of it can go into base; the binning of #3 could not come from zscour) or relicense to LGPL-3.0+ like the rest | **decided 2026-12-01: relicense zscour to LGPL-3.0-or-later**; one licence for the repository (done in F1, SPDX headers and COPYING) |
| D2 | Command line | one `zarbor` binary with parts as subcommands, or a binary per part as today; and one argument syntax | **decided 2026-12-01: one binary per part** (`zarbor` for trees, and binaries for neurons, audit, compare), **sharing one argument style**; proposed `--key=value` (zarbor's), the owner may say otherwise before F5 |
| D3 | Pool and sorts | zarbor's own `pool.zig` and `radix.zig`, or zstrata's for every part | (owner 2026-12-04: measured after F3 as its own step, LATER-D3 in PLAN section 8; base stays std-only, so a faster zstrata technique is brought into the base module) **decided 2026-12-01: measure both on the same jobs, keep the faster** for every part; both stay until measured. **Done 2026-12-14 (owner: zstrata's library is the single home): measured in zstrata (zstrata `plans/zstrata/archive/LIBRARY-PLAN.md`, L3), zstrata's kept, folded in as base module `zstrata`** |
| D4 | Metrics in base | move AUC, accuracy, log loss out of the objective enum into base/metric, or leave in trees | **decided 2026-12-01: move into base** (`base/metric`), used by trees, neurons, audit and compare |
| D5 | Test layout | one convention for all, or each part keeps its own | **decided 2026-12-16 (owner, W3):** one folder `test/` with a folder per part; tests import by name; folded copies keep theirs; rule 5 of `tools/rules.zig` holds it |
| D6 | audit's folds | base/folds, or keep its 4 lookup folds | **decided 2026-12-02 (owner): both abilities, expand later**: audit's folds become seeded and shuffleable (base `folds`), with a seed that can be pinned so a run repeats exactly. Today audit hashes the row number into 4 folds (ppscore's default), no seed; switching changes every power value and z in its report, so it is a later step, not part of the merge. Tagged **LATER-D6** in PLAN section 8 |
| D7 | Plans | one family PLAN, or one per part plus a family index | one family PLAN, old ones in docs/archive |
| D8 | Versions | one for the repository, or per part | one, starting at 0.7.0 |
| D9 | Shared page style | the HTML pages share colours and type | **closed 2026-12-15**: HTML removed (PLAN W3); a single family page, if rebuilt, settles its own style |
| D10 | One binning rule (found in F2, 2026-12-01) | base `bins.equalShareCuts` (neurons' encoding, the error map) cuts at fixed shares of all rows; audit's `target_rate.binEdges` re-aims each cut at the rows still unbinned, which divides the rest of a column after a spike (91% zeros) instead of merging it; one rule for every part, and which | later: a behaviour change (outputs differ), so not during the move; compare the two on spiky columns first |

## Order of work

Each step leaves every test, golden test and capability check passing and the outputs
identical; nothing changes behaviour.

| Step | What | Done when |
| --- | --- | --- |
| F0 | This map; the owner's decisions D1-D4 (the rest can wait) | decisions recorded here |
| F1 | zneuro into `neurons/`, zscour into `audit/`, both with their history (`git subtree add`); their zarbor dependency becomes the path `..` | `git log -- neurons/` and `-- audit/` show their commits; every part's tests, golden, capability and experiments pass from the new places |
| F2 | base: `src/base/` (pool, csv, folds, record + reader, inspect, errors, errmap, bins, metric per D4); the duplicates of the table above removed | every test passes; `zarbor cv` numbers, `zneuro errors` report and `zscour` report identical before and after on fixed inputs; a build step checks each base file imports only std and base |
| F3 | compare | on the archived Spaceship table it reproduces the S1 table without hand work |
| F4 | neurons inside (the audit of 2026-12-01: harness, keys, folders, cycles, CLI per command) | identical scores; no import cycles |
| F5 | the family CLI (D2), one README, one PLAN (D7), version (D8); the zneuro and zscour GitHub repositories archived with a pointer (owner confirms) | every command reachable from the top README |

## The router, one build, and no data in git (owner, 2026-12-01, after F1)

Owner: "We need an env or variables page that handles routing and calling shared files. So
that everything knows where everything goes and it's just 1 file to manage." Then: "It may
also contain other data files, other modules (if we use 3rd party). It's the all purpose
router. But it should not have any passwords, tokens, or personally identifiable info."
And: "be sure any actual data or csvs or submissions are gitignored. It may show our program
where they all sit (ideally in a zarbor controlled folder path), but it should not contain
actual git uploaded data. Only code and readmes (documents) tied to the program get
uploaded."

**`router.zig`** at the root, read by the build and importable by code (`@import("router")`):

| Section | Holds |
| --- | --- |
| modules | every module of ours: name, file, which modules it may use |
| third party | every outside dependency: what, version, pinned or vendored, who may use it (zstrata, zsift, the Vulkan bindings) |
| repo files | non-Zig files the code reads that are code: shaders, the error-page template |
| locations | where data lives outside the repository, relative to the home directory, each overridable by an environment variable (`ZARBOR_DATA` for the root) |

Never in it: passwords, tokens, keys, email addresses, user names, absolute home paths. A
secret is named only by the environment variable that points to it (`ZKAGGLE_TOKEN_FILE`).
`zig build check` enforces this, the "import by name only" rule and the "no data in git" rule.

**One package.** One `build.zig` and one `build.zig.zon` at the root; neurons, audit and
compare are modules of it built from the router; zstrata is a folded copy in
`src/vendor/zstrata` (since 2026-12-14; before, a lazy download), base module `zstrata` for
every part, its STAMP checked by every build. Nothing is fetched. The steps of the old
neurons and audit build files keep their names behind a part prefix
(`zig build neurons-capability`, `audit-test`, ...).

**The data folder, `~/workspace/zarbor-data/`** (owner's choice; outside the repository
because zkaggle refuses to download into a git repository; never a git repository itself):

| Folder | Holds | Today |
| --- | --- | --- |
| `competitions/` | competitions as Kaggle gives them | `~/workspace/kaggle/competitions` (empty) |
| `work/` | prepared tables, models, submissions per competition | `~/workspace/kaggle/work` (empty) |
| `runs/` | run records | `runs/` beside each tool's work |
| `results/` | measurement histories, bench results, the data behind the result pages | `neurons/docs/history/*.tsv`, `bench/*.tsv`, `bench/arena/scoreboard.*`, `fig_light.png`, `neurons/docs/view/*.json` (in git today) |
| `fixtures/` | the golden test's data and its 72 expected outputs | `test/golden/titanic3.csv`, `test/golden/expected/` (in git today) |
| `archive/` | packed old work | `~/workspace/archive` |

Owner's choices for what leaves git: the golden test's data **and** its expected outputs
(a fresh clone cannot run `zig build golden` until `fixtures/` is filled; the router records
each file's sha256 so the test refuses a wrong one); every results file. Stays in git: code
(Zig, shaders, the page template), the pages themselves (`docs/view/*.html`, which load their
data from `results/`), documents. Files leave git's tracking going forward; older commits
still hold them (rewriting history is possible but irreversible: not done unless asked).

| Step | What | Done when |
| --- | --- | --- |
| F2.0a | `router.zig` (four sections), every part built from it, one package, lazy zstrata (one version) | every test, golden, capability and the F1 identical-output checks pass |
| F2.0b | data out of git into `~/workspace/zarbor-data/` (moved, not deleted); `.gitignore` keeps data out; tools write results through the router | `git ls-files` holds only code and documents (a check step fails on a data file); golden passes reading `fixtures/`; pages render from `results/` |
| F2.0c | `zig build check`: imports by name only, router free of secrets and absolute home paths, no data tracked | it catches a planted path import, a planted fake token and a planted CSV (each tested once) |

## How F2 has to be done (worked out 2026-12-01, after F1)

A Zig source file can belong to only one module. So a base file cannot stay a plain
`@import("pool.zig")` inside the `zarbor` module and also be the `pool` module: every file
that imports it by path must import it by module name instead (`@import("pool")`), and
`root.zig` re-exports it (`pub const pool = @import("pool")`) so `zarbor.pool` keeps working
for zvklab and any old caller. Who imports what today (inside the root package):

| Base file | Imported by path from | Used by neurons / audit through `zarbor.` |
| --- | --- | --- |
| `pool.zig` | 33 files (most of the tree engine, 20 tests) | `pool.Pool` (audit, neurons `table.zig`) |
| `csv.zig` (+ zsift) | 13 files | `csv.Frame`, `ColumnKind`, `readCsv`, `readCsvHinted` (neurons) |
| `metric.zig` | 18 files | `metric.auc` (audit) |
| `cv.zig` (`assignFolds` only) | 10 files | `cv.assignFolds` (neurons) |
| `record.zig` | 3 files | `record` (neurons runrec) |
| `inspect.zig` | 3 files | `inspect` (neurons runrec) |
| `radix.zig` | 4 files (D3 decides) | none (moved to base 2026-12-01: base metric needs it; D3 still open) |

Order inside F2, one base module per commit, each ending with root tests, golden 72/72 and
the neurons and audit checks of F1 identical: `inspect` (3 importers, no imports: the
smallest, proves the pattern), `pool`, `csv` (with zsift, and audit's copy of zsift
deleted), `record` (after csv: `record.Ids.from` takes a `csv.Frame`, and a base module uses
only base modules before it; corrected 2026-12-01, the first order had record second), `folds` (out of `cv.zig`), `metric` (D4: out of the objective enum, so it imports
only std), then `errors` and `errmap` from neurons, then the bins of duplicate #3. A build
step lists each base module's imports and fails on anything but std and base.

## Appendix: every file

Destination and action for each of the 168 Zig files. "Stays" means it stays with its
part; "move" means its part changes.

### zarbor (85 files; the root package)

| File | Lines | What it does | Goes to | Action |
| --- | ---: | --- | --- | --- |
| `zarbor/bench/barrier.zig` | 61 | What does one parallel region cost? | trees | stays |
| `zarbor/bench/binshape.zig` | 455 | What shape should a histogram bin be? | trees | stays |
| `zarbor/bench/expbench.zig` | 129 | How expensive is `sigmoid`, and whose fault is it? | trees | stays |
| `zarbor/bench/histbench.zig` | 388 | Standalone microbenchmark for the histogram accumulation kernel. | trees | stays |
| `zarbor/bench/layoutbench.zig` | 158 | Uniform stride vs packed per-feature offsets, including the reduce. | trees | stays |
| `zarbor/bench/sz.zig` | 8 |  | trees | stays |
| `zarbor/bench/tools.zig` | 939 | bench/tools.zig — zarbor's benchmark glue, in Zig. Replaces run.py, summarise.py, | trees | stays |
| `zarbor/bench/widecat.zig` | 280 | What does one wide categorical column cost? | trees | stays |
| `zarbor/build.zig` | 147 |  | trees | stays |
| `zarbor/src/bin_edges.zig` | 512 | Bin edges: where a numeric column's cuts go, and quantising a column onto them. | trees | stays |
| `zarbor/src/booster.zig` | 953 | The boosting loop. The objective dispatches through `inline else`, so each | trees | stays |
| `zarbor/src/builder.zig` | 1041 | Growing one tree: sampling, histograms, split search, partitioning and leaves. | trees | stays |
| `zarbor/src/cli/args.zig` | 32 | The one argv syntax: positionals and `--key=value`; each command decides what unknown or bare flags mean. | trees | stays |
| `zarbor/src/cli/common.zig` | 102 | Messages shared by the train and score commands. | trees | stays |
| `zarbor/src/cli/cv.zig` | 416 | `zarbor cv`: k-fold cross-validation from the command line (see zarbor.cv). | trees | stays |
| `zarbor/src/cli/explain.zig` | 269 | `zarbor explain`: what a saved model uses. Without data, feature importance from the trees' | trees | stays |
| `zarbor/src/cli/info.zig` | 73 | `zarbor info`: what a saved model holds. | trees | stays |
| `zarbor/src/cli/main.zig` | 96 | zarbor — the CLI: fit gradient-boosted trees, a random forest or a linear | trees | stays |
| `zarbor/src/cli/profile.zig` | 55 | `zarbor profile`: what is in a CSV, before any model. | trees | stays (2026-12-04: calls base `profile`) |
| `zarbor/src/cli/runrec.zig` | 309 | What zarbor's `train` and `cv` put in a run record (src/record.zig, docs/runs.md): the | trees | stays |
| `zarbor/src/cli/score.zig` | 294 | `zarbor predict` and `zarbor blend`: score a CSV with one or more saved models. | trees | stays |
| `zarbor/src/cli/train.zig` | 589 | `zarbor <train.csv>`: fit one model against one train/valid split. | trees | stays |
| `zarbor/src/cli/tune.zig` | 629 | `zarbor tune`: hyperparameter search from the command line (see zarbor.tune). | trees | stays |
| `zarbor/src/config.zig` | 239 | Hyperparameter surface for every model in zarbor. | trees | stays |
| `zarbor/src/csv_profile.zig` | 236 | What is in a loaded CSV: per-column statistics and the report `zarbor profile` prints. | base/profile | moved 2026-12-04 (`src/base/profile.zig`) |
| `zarbor/src/csv.zig` | 592 | CSV parsing: bytes on disk to a column-major `Frame`. Every model pays | base/csv | move |
| `zarbor/src/cv.zig` | 454 | K-fold cross-validation in one process (the CLI is src/cli/cv.zig). | base/folds + trees | split: assignFolds to base, tree training stays |
| `zarbor/src/data.zig` | 550 | Quantisation, plus re-exports of the CSV, schema and binning modules (CSV | trees | stays |
| `zarbor/src/explain.zig` | 411 | What a trained model uses: feature importance from the trees' stored node statistics, and | trees | stays |
| `zarbor/src/fitted.zig` | 179 | Any fitted model, behind one interface, so callers switch on the algorithm | trees | stays |
| `zarbor/src/forest.zig` | 229 | Random forest: bagged, unshrunk trees, averaged. | trees | stays |
| `zarbor/src/goss.zig` | 282 | GOSS (gradient-based one-side sampling): which rows a boosting round keeps. | trees | stays |
| `zarbor/src/hist.zig` | 307 | Histogram construction; the split search is in split.zig. This is the whole cost of boosting. | trees | stays |
| `zarbor/src/inspect.zig` | 211 | Model-agnostic inspection: what a model relies on, asked only through its predictions, so | base/inspect | move |
| `zarbor/src/label_encoder.zig` | 215 | Target encoding: which class of a string label becomes 1. | trees | stays |
| `zarbor/src/leaf_linear.zig` | 122 | Linear leaves: an affine fit over a leaf's root-to-leaf numeric features. | trees | stays |
| `zarbor/src/linear.zig` | 473 | Regularised linear and logistic regression: the simple baseline. | trees | stays |
| `zarbor/src/lin_solve.zig` | 610 | Fitting the linear model: the penalised objective, L-BFGS (OWL-QN under L1) and Adam. | trees | stays |
| `zarbor/src/metric.zig` | 487 | Evaluation metrics. | base/metric (decide) | move if metrics leave the objective enum; else stays |
| `zarbor/src/model.zig` | 862 | Saving, loading, scoring and blending trained models. | trees | stays |
| `zarbor/src/objective.zig` | 60 | The loss every model minimises. | trees | stays |
| `zarbor/src/partition.zig` | 241 | Partitioning a node's rows between its children, in parallel. | trees | stays |
| `zarbor/src/pool.zig` | 194 | A persistent parallel-for pool. Zig 0.16 dropped `std.Thread.Pool`/`Mutex` | base/pool | move |
| `zarbor/src/prof.zig` | 112 | Phase timers for tree building. `perf` cannot run here (no CAP_PERFMON, | trees | stays |
| `zarbor/src/radix.zig` | 48 | LSD radix sort on an f32 key carried in the high half of a u64, for the two places that sort | trees (decide) | duplicate of zstrata.sort: replace or keep (pool/sort decision) |
| `zarbor/src/record.zig` | 531 | Run records: every training leaves a folder `runs/<id>/` of small CSV files saying what was | base/record | move; reader joins from neurons errors_records |
| `zarbor/src/root.zig` | 29 | zarbor — tabular models on binned data: gradient-boosted trees, random forest | trees | stays |
| `zarbor/src/schema.zig` | 278 | The binning a trained model carries, and how new data is binned with it. | trees | stays |
| `zarbor/src/split.zig` | 498 | Split search: the best cut of a node's histograms, numeric or categorical. | trees | stays |
| `zarbor/src/symmetric.zig` | 2426 | Symmetric (oblivious) trees, CatBoost's default: one split per depth, shared by every node at | trees | stays |
| `zarbor/src/test/bin_test.zig` | 237 | Binning: the per-value floor, edge placement and each policy, at the | trees | stays |
| `zarbor/src/test/booster_test.zig` | 230 |  | trees | stays |
| `zarbor/src/test/csv_test.zig` | 411 |  | base tests | move with the module |
| `zarbor/src/test/cv_test.zig` | 186 |  | base + trees tests | split with cv |
| `zarbor/src/test/explain_test.zig` | 300 | Importance and SHAP. Agreement with XGBoost's `pred_contribs`, LightGBM's `pred_contrib` and | trees | stays |
| `zarbor/src/test/extra_train_test.zig` | 203 | `--extra-train`: a second file's rows appended to the first's (`csv.appendFrame`), and | trees | stays |
| `zarbor/src/test/fastpath_test.zig` | 219 | The two fast paths added on 2026-11-19 must decide exactly what the code they shortcut | trees | stays |
| `zarbor/src/test/inspect_test.zig` | 135 | Model-agnostic inspection (src/inspect.zig) on functions whose answers are known: a linear | base tests | move with the module |
| `zarbor/src/test/linear_test.zig` | 76 |  | trees | stays |
| `zarbor/src/test/losses_test.zig` | 289 | The regression losses: absolute error and quantile (LightGBM's, with leaves renewed to a | trees | stays |
| `zarbor/src/test/metric_test.zig` | 163 |  | follows its module | decide with it |
| `zarbor/src/test/model_test.zig` | 1681 | End-to-end regression tests for the three models. | trees | stays |
| `zarbor/src/test/multiclass_test.zig` | 458 | Multiclass (softmax) boosting. Tree-for-tree parity with XGBoost `multi:softprob` and LightGBM | trees | stays |
| `zarbor/src/test/pool_test.zig` | 132 |  | base tests | move with the module |
| `zarbor/src/test/radix_test.zig` | 37 |  | follows its module | decide with it |
| `zarbor/src/test/record_test.zig` | 109 | Run records (src/record.zig): the fingerprint, the folder per run, the index, CSV quoting. | base tests | move with the module |
| `zarbor/src/test/split_test.zig` | 264 | Split-search semantics pinned against XGBoost and LightGBM. | trees | stays |
| `zarbor/src/test/sweep_test.zig` | 894 | Min/max sweep: every config field, asserted against what it claims to do. | trees | stays |
| `zarbor/src/test/symmetric_test.zig` | 749 | Symmetric (CatBoost-style) trees. Row-for-row parity with catboost 1.2.10 is measured outside | trees | stays |
| `zarbor/src/tests.zig` | 67 | Test root. Tests live in src/test/, not beside the code they test. | trees | stays |
| `zarbor/src/test/tune_test.zig` | 425 |  | trees | stays |
| `zarbor/src/test/weights_test.zig` | 470 | Sample weights (`--weight-col`). Tree-for-tree parity with XGBoost's and LightGBM's weighted | trees | stays |
| `zarbor/src/tree.zig` | 435 | Regression trees over binned features: the grow parameters (`Params`), the fitted `Tree` with | trees | stays |
| `zarbor/src/tune.zig` | 488 | Hyperparameter search: space, evaluator and strategies (flags and printing | trees | stays |
| `zarbor/src/vendor/zsift/core/convert.zig` | 71 | On-demand conversion of a borrowed field's bytes into a typed value. The bottom | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/header.zig` | 54 | A zero-allocation view over a record's column names, so fields can be reached by | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/parallel.zig` | 331 | Multi-core parsing: split one input at exact record starts, parse ranges in parallel. | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/reader.zig` | 123 | Typed row reader: deserialize each record straight into a caller struct `T`. | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/record.zig` | 55 | An ergonomic, borrowed view over one record's fields — positional (`at`/`as`) and, | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/scalar.zig` | 197 | Scalar (byte-at-a-time) CSV parser — the lenient, in-memory reference. | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/simd.zig` | 572 | SIMD fast-path parsers, built on the chunk classifier (the `classify` | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/stream.zig` | 212 | Streaming CSV over a `std.Io.Reader`, plus an auto-selecting facade that | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/core/types.zig` | 105 | Types shared by the scalar (`csv.Parser`) and SIMD (`csv.SimdParser`) parsers. | base/csv (vendored zsift) | move |
| `zarbor/src/vendor/zsift/csv.zig` | 66 | zsift — public API surface for parsing delimited/tabular text (CSV by default; | base/csv (vendored zsift) | move |
| `zarbor/test/golden/golden.zig` | 287 | test/golden/golden.zig — end-to-end regression fence for refactors. | trees | stays |

### zneuro (55 files; becomes `neurons/`)

| File | Lines | What it does | Goes to | Action |
| --- | ---: | --- | --- | --- |
| `zneuro/build.zig` | 179 |  | neurons | moves with zneuro |
| `zneuro/experiments/allchallenges.zig` | 278 | Every challenge (src/challenges.zig) at a few levels, each with three | neurons | moves with zneuro |
| `zneuro/experiments/blockspeed.zig` | 374 | Where blocks (conv layers) train fastest: time per step of Life | neurons | moves with zneuro |
| `zneuro/experiments/blocksweep.zig` | 208 | Blocks (conv layers) swept on grid rules: Life on 16x16 boards and three | neurons | moves with zneuro |
| `zneuro/experiments/combo.zig` | 539 | `gradients combo`: speed x accuracy. For each kind of data, a grid of | neurons | moves with zneuro |
| `zneuro/experiments/goebel.zig` | 368 | Can a network build a square packing from its parts? The Göbel strip | neurons | moves with zneuro |
| `zneuro/experiments/gradients.zig` | 265 | Each tool as a gradient, not a switch: one knob at a time swept over a | neurons | moves with zneuro |
| `zneuro/experiments/history.zig` | 163 | Saved results for experiments: every run appends tab-separated rows to | neurons | moves with zneuro |
| `zneuro/experiments/hubgroups.zig` | 851 | Group hubs (plans/zarbor/PLAN.md "Group hubs"): a network that reads, besides a passenger's own | neurons/experiments | stays; harness to neurons library (F4) |
| `zneuro/experiments/json.zig` | 33 | Small JSON writers for the data files the pages under docs/view read. | neurons | moves with zneuro |
| `zneuro/experiments/lifewalk.zig` | 214 | Data for the Life walkthrough page (docs/view/lifewalk.html): one small | neurons | moves with zneuro |
| `zneuro/experiments/matrix.zig` | 189 | What helps what: every challenge (src/challenges.zig) against every | neurons | moves with zneuro |
| `zneuro/experiments/patchview.zig` | 223 | Data for the patch page (docs/view/patches.html): what a block sees and | neurons | moves with zneuro |
| `zneuro/experiments/placecost.zig` | 393 | A learned cost model for placement: predict how long a training step | neurons | moves with zneuro |
| `zneuro/experiments/selfplay.zig` | 400 | Self-play on tic-tac-toe, round after round, until a ceiling, judged on | neurons | moves with zneuro |
| `zneuro/experiments/shapeproof.zig` | 410 | Do patch shapes help, and how do they compare with other ways to make a | neurons | moves with zneuro |
| `zneuro/experiments/shapes.zig` | 156 | Does a network's shape change how it thinks on a table? (plans/zarbor/PLAN.md "Shapes on a | neurons/experiments | stays; harness to neurons library (F4) |
| `zneuro/experiments/tablecv.zig` | 362 | A network on a raw table, scored like the trees (plans/zarbor/PLAN.md E3): the | neurons/experiments | stays; harness to neurons library (F4) |
| `zneuro/experiments/tests.zig` | 29 | Every experiment's own tests in one binary (`zig build test`); importing | neurons | moves with zneuro |
| `zneuro/experiments/timestack.zig` | 194 | Time as the third axis (plans/zarbor/PLAN.md D2d): the next board of a flat | neurons | moves with zneuro |
| `zneuro/experiments/volhub.zig` | 178 | Does a hub help? (plans/zarbor/PLAN.md H2; owner 2026-11-30: "one cell in the | neurons | moves with zneuro |
| `zneuro/experiments/volshape.zig` | 228 | Does the shape of a stack of boards matter? (plans/zarbor/PLAN.md D2b; owner | neurons | moves with zneuro |
| `zneuro/experiments/volwindow.zig` | 287 | Which 3D window learns which 3D rule? (plans/zarbor/PLAN.md D2c.) The flat | neurons | moves with zneuro |
| `zneuro/src/assemble.zig` | 200 | Building a whole from parts a network has scored, with an exact check | neurons | moves with zneuro |
| `zneuro/src/capability.zig` | 150 | The capability gate: `zig build capability` (always ReleaseFast). | neurons | moves with zneuro |
| `zneuro/src/challenges.zig` | 853 | Problems with known answers, each a ladder from easy to hard, each with | neurons | moves with zneuro |
| `zneuro/src/checkable.zig` | 824 | Challenges whose every answer an exact program computes, checked again | neurons | moves with zneuro |
| `zneuro/src/cli_errors.zig` | 65 | `zneuro errors RECORD...`: where a model is wrong, from its run records. The work is in | family CLI (errors) | move |
| `zneuro/src/cli_train.zig` | 659 | `zneuro train` and `zneuro predict`: the same training method for any | neurons | moves with zneuro |
| `zneuro/src/conv.zig` | 692 | A conv layer ("block") for one row: units on an h × w grid with channels, | neurons | moves with zneuro |
| `zneuro/src/cpu.zig` | 533 | The fast CPU backend. Same semantics as `reference.zig` (same rows per | neurons | moves with zneuro |
| `zneuro/src/data.zig` | 356 | Preparing training data: the same few methods whatever the data is. | neurons | moves with zneuro |
| `zneuro/src/errors_records.zig` | 607 | Where a model is wrong, from its run records (plans/zarbor/PLAN.md "Where it is wrong", X2-X3). Each | base/errmap | move; record reading goes to base/record; table reading to base/csv |
| `zneuro/src/errors.zig` | 455 | Where a model is wrong (plans/zarbor/PLAN.md "Where it is wrong"): a model's mistakes on rows it did | base/errors | move |
| `zneuro/src/eval.zig` | 151 | Using a trained network: its loss on data it did not train on, the best | neurons | moves with zneuro |
| `zneuro/src/fit.zig` | 469 | One way to train, whatever the data: shuffle, hold a part back, train in | neurons | moves with zneuro |
| `zneuro/src/main.zig` | 240 | The zneuro command. | neurons | moves with zneuro |
| `zneuro/src/model.zig` | 472 | A trained model on disk: the input encoding, the spec (layers, | neurons | moves with zneuro |
| `zneuro/src/placement.zig` | 253 | Placement by measurement: a training job runs where a short trial of that | neurons | moves with zneuro |
| `zneuro/src/recipe.zig` | 371 | The one way to train, as a library call: raw rows in, a trained model | neurons | moves with zneuro |
| `zneuro/src/reference.zig` | 551 | The reference backend: plain loops, one row and one network at a time, | neurons | moves with zneuro |
| `zneuro/src/root.zig` | 61 | zneuro: neural networks that scale from one CPU core to the whole GPU. | neurons | moves with zneuro |
| `zneuro/src/rowmath.zig` | 221 | The per-row math every CPU path shares: the reference (the oracle), the | neurons | moves with zneuro |
| `zneuro/src/runner.zig` | 1119 | Many training runs at once on every CPU thread and the card, placed by | neurons | moves with zneuro |
| `zneuro/src/runrec.zig` | 448 | Run records for a network on a raw table: zarbor's format (`zarbor.record`, zarbor's | neurons | moves with zneuro |
| `zneuro/src/simd.zig` | 24 | Vector width and multiply-add for hot loops, as in zstrata's lib/simd.zig | neurons | moves with zneuro |
| `zneuro/src/spec.zig` | 601 | What a network is, independent of where it runs: a stack of layers and | neurons | moves with zneuro |
| `zneuro/src/sweep.zig` | 111 | Learning-rate sweep with populations: one network per rate, trained side | neurons | moves with zneuro |
| `zneuro/src/table.zig` | 700 | A table with text, numbers and empty fields → the numbers a network | neurons | moves with zneuro |
| `zneuro/src/targets.zig` | 75 | Training targets from sequences: when examples come in episodes (steps | neurons | moves with zneuro |
| `zneuro/src/timestack.zig` | 232 | Rules that depend on the past (challenge kind `history`, plans/zarbor/PLAN.md | neurons | moves with zneuro |
| `zneuro/src/trainer.zig` | 441 | One trainer type over the backends, so a caller writes one code path and | neurons | moves with zneuro |
| `zneuro/src/vk_trainer.zig` | 1227 | The Vulkan backend: training that stays on the card. Parameters, Adam | neurons | moves with zneuro |
| `zneuro/src/volumes.zig` | 276 | Rules on volumes (challenge kind `volume`): a stack of d boards, h × w | neurons | moves with zneuro |
| `zneuro/src/vulkan.zig` | 100 | The Vulkan backend's foundation: one device for the process, built on | neurons | moves with zneuro |

### zscour (28 files; becomes `audit/`)

| File | Lines | What it does | Goes to | Action |
| --- | ---: | --- | --- | --- |
| `zscour/build.zig` | 64 |  | audit | moves with zscour |
| `zscour/src/adversarial.zig` | 473 | M5 — adversarial validation: can a classifier tell train rows from test | audit | moves with zscour |
| `zscour/src/analyze.zig` | 1143 | Every check: per file, per column, per row and across files. Produces an | audit | moves with zscour |
| `zscour/src/assoc.zig` | 506 | M6 — associations between feature columns (plans/zarbor/PLAN.md): which pairs | audit | moves with zscour |
| `zscour/src/bars.zig` | 78 | Terminal drawing for the report: horizontal share bars (M1) and 8-level | audit | moves with zscour |
| `zscour/src/clean.zig` | 184 | Cleaned copies of the data files. Rewrites only what the report flagged: | audit | moves with zscour |
| `zscour/src/discrete.zig` | 327 | M4 — numeric columns that are really discrete, and whether the target | audit | moves with zscour |
| `zscour/src/drift.zig` | 73 | Distribution shift between two samples of one column. KS and total | audit | moves with zscour |
| `zscour/src/html.zig` | 1177 | M1.5 — the HTML report: one self-contained file (inline CSS, inline SVG, | audit | moves with zscour |
| `zscour/src/main.zig` | 198 | zscour: audit a tabular dataset's CSV files for the problems that quietly | audit | moves with zscour |
| `zscour/src/missingness.zig` | 258 | M8 — the structure of missing values (plans/zarbor/PLAN.md). | audit | moves with zscour |
| `zscour/src/report.zig` | 145 | The text report: files, one line per column, then findings by severity. | audit | moves with zscour |
| `zscour/src/signal.zig` | 604 | M2 — single-feature predictive power, and leak checks on the id column and | audit | stays; own 4 folds (decide: base/folds) |
| `zscour/src/stats.zig` | 389 | M7 — per-column statistics and file-order checks (plans/zarbor/PLAN.md). | audit | moves with zscour |
| `zscour/src/strings.zig` | 487 | M3 — spelling variants beyond case, punctuation-only values, missing | audit | moves with zscour |
| `zscour/src/table.zig` | 241 | One CSV file as raw text: header, column-major fields, and what was wrong | audit | stays: raw text on purpose (sees what typed reading hides) |
| `zscour/src/target_rate.zig` | 769 | M1 — target rate per categorical level and per numeric bin, train and | audit | stays; binEdges is one of three tie-safe binnings |
| `zscour/src/vendor/zsift/core/convert.zig` | 71 | On-demand conversion of a borrowed field's bytes into a typed value. The bottom | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/header.zig` | 54 | A zero-allocation view over a record's column names, so fields can be reached by | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/parallel.zig` | 331 | Multi-core parsing: split one input at exact record starts, parse ranges in parallel. | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/reader.zig` | 123 | Typed row reader: deserialize each record straight into a caller struct `T`. | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/record.zig` | 55 | An ergonomic, borrowed view over one record's fields — positional (`at`/`as`) and, | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/scalar.zig` | 197 | Scalar (byte-at-a-time) CSV parser — the lenient, in-memory reference. | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/simd.zig` | 572 | SIMD fast-path parsers, built on the chunk classifier (the `classify` | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/stream.zig` | 212 | Streaming CSV over a `std.Io.Reader`, plus an auto-selecting facade that | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/core/types.zig` | 105 | Types shared by the scalar (`csv.Parser`) and SIMD (`csv.SimdParser`) parsers. | — | delete: identical copy of zarbor's |
| `zscour/src/vendor/zsift/csv.zig` | 66 | zsift — public API surface for parsing delimited/tabular text (CSV by default; | — | delete: identical copy of zarbor's |
| `zscour/tools/mutate.zig` | 77 | Mutation check: apply one textual break, run the tests with a time limit, restore the file. | family tools | move: one mutation tool for all parts |
