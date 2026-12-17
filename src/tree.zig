// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 AstraLibernis

//! Regression trees over binned features: construction (`Builder`, builder.zig) and every
//! type of tree_types.zig (grow parameters, the fitted `Tree`, binned prediction), under one
//! name. The types have their own file so the builder's files share them without importing
//! each other (rule 4).

const types = @import("tree_types.zig");
pub const Builder = @import("builder.zig").Builder;
pub const max_path = types.max_path;
pub const symmetric_max_depth = types.symmetric_max_depth;
pub const GrowPolicy = types.GrowPolicy;
pub const ScoreFunction = types.ScoreFunction;
pub const BootstrapType = types.BootstrapType;
pub const BoostingType = types.BoostingType;
pub const CatSplit = types.CatSplit;
pub const Params = types.Params;
pub const binValue = types.binValue;
pub const Node = types.Node;
pub const NodeKind = types.NodeKind;
pub const PartKind = types.PartKind;
pub const Part = types.Part;
pub const Combo = types.Combo;
pub const comboKey = types.comboKey;
pub const partValue = types.partValue;
pub const comboKeyValues = types.comboKeyValues;
pub const LinTerm = types.LinTerm;
pub const NodeStat = types.NodeStat;
pub const Tree = types.Tree;
pub const LeafSpan = types.LeafSpan;
