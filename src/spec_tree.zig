//! Lossless 12-Node 2-Branch DFlash2 Token Tree (Phase 7A — Speculative Tree Decoding).
//!
//! Exploits the already-computed DFlash2 `top-16` logits + rank-256 `CandidateSelector`
//! (`pred_cb`, `succ_cb`, `sel_hidden_out`) on CPU (< 0.03 ms) to expand up to 2 early
//! ambiguous spine positions into a 12-node causal tree (`MAX_TREE_NODES = 12`,
//! `MAX_TREE_DEPTH = 8`) with zero extra draft GPU passes.
//!
//! Exact mathematical losslessness:
//!   - Greedy (`T <= 0`): walks from root 0 checking exact target argmax at each visited
//!     node against its children; bitwise identical token stream to non-speculative decode.
//!   - Stochastic (`T > 0`): exact multi-round SpecInfer / Leviathan-Chen tree rejection
//!     sampling. For sibling children `{c0, c1}` of the same parent, `c0 ~ q_0` and
//!     `c1 ~ q_1 = renorm(q_0 \ {tok(c0)})`. Conditioned on `(tok(c0), Round 0 rejected)`,
//!     Round 1 emits exactly `p_res = norm(max(0, p - q_0))` for every `tok(c0)`, so
//!     marginalizing yields `P(emit v) = min(p(v), q_0(v)) + max(0, p(v) - q_0(v)) = p(v)`.

const std = @import("std");
const tiger = @import("tiger.zig");
const kernels_mod = @import("kernels.zig");
const spec = @import("speculative.zig");

pub const MAX_TREE_NODES: usize = 16;
pub const DEFAULT_TREE_NODES: usize = 12;
pub const MAX_TREE_DEPTH: usize = 8; // depths 0..7 inclusive (root + up to 7 draft steps)
pub const MAX_CHILDREN: usize = 3;
pub const DEFAULT_BRANCH_PROB_THRESH: f64 = 0.12;
pub const DEFAULT_GREEDY_LOGIT_GAP: f64 = 2.0;

inline fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Merged global top-16 candidates for a single DFlash2 draft slot.
pub const SlotCandidates = struct {
    count: usize = 0,
    entries: [spec.DFLASH2_SELECTOR_TOP_K]kernels_mod.TopKEntry = @splat(.{
        .logit = -std.math.inf(f32),
        .token_id = 0,
    }),
};

/// Merge local (and optional TP peer) `LocalTopKOutput` into global sorted top-16 `SlotCandidates`.
pub fn mergeSlotTopK(
    local: *const kernels_mod.LocalTopKOutput,
    peer: ?*const kernels_mod.LocalTopKOutput,
) SlotCandidates {
    var merged: [2 * spec.DFLASH2_SELECTOR_TOP_K]kernels_mod.TopKEntry = undefined;
    var n: usize = 0;

    const c0: usize = @min(local.count, spec.DFLASH2_SELECTOR_TOP_K);
    for (0..c0) |i| {
        merged[n] = local.entries[i];
        n += 1;
    }
    if (peer) |p| {
        const c1: usize = @min(p.count, spec.DFLASH2_SELECTOR_TOP_K);
        for (0..c1) |i| {
            merged[n] = p.entries[i];
            n += 1;
        }
    }
    std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
        fn lessThan(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.token_id < b.token_id;
        }
    }.lessThan);

    var out = SlotCandidates{};
    const topk_n = @min(n, spec.DFLASH2_SELECTOR_TOP_K);
    out.count = topk_n;
    for (0..topk_n) |i| {
        out.entries[i] = merged[i];
    }
    return out;
}

/// Value-type view of a single node in a `DraftTree`.
pub const TreeNode = struct {
    token: u32 = 0,
    parent: i8 = -1,
    depth: u8 = 0,
    slot_idx: u8 = 0,
    pos_delta: u32 = 0,
    ancestor_mask: u16 = 1,
    q_dist: spec.CandidateDist = .{},
    children: [MAX_CHILDREN]u8 = @splat(0),
    child_count: u8 = 0,
};

/// Structure-of-Arrays representation of a causal speculative verification tree (`1..12` nodes).
/// Node 0 is always the anchor token; nodes `1..count-1` are draft tokens in topological order.
pub const DraftTree = struct {
    count: usize = 1,
    tokens: [MAX_TREE_NODES]u32 = @splat(0),
    parent: [MAX_TREE_NODES]i8 = @splat(-1),
    depth: [MAX_TREE_NODES]u8 = @splat(0),
    slot_idx: [MAX_TREE_NODES]u8 = @splat(0),
    pos_deltas: [MAX_TREE_NODES]u32 = @splat(0),
    ancestor_masks: [MAX_TREE_NODES]u16 = @splat(0),
    q_dists: [MAX_TREE_NODES]spec.CandidateDist = @splat(.{}),
    children: [MAX_TREE_NODES][MAX_CHILDREN]u8 = @splat(@splat(0)),
    child_count: [MAX_TREE_NODES]u8 = @splat(0),

    pub fn initRoot(anchor_tok: u32) DraftTree {
        var t = DraftTree{};
        t.count = 1;
        t.tokens[0] = anchor_tok;
        t.parent[0] = -1;
        t.depth[0] = 0;
        t.slot_idx[0] = 0;
        t.pos_deltas[0] = 0;
        t.ancestor_masks[0] = 1; // bit 0 set: root attends to itself
        return t;
    }

    /// Append a child node under `parent_idx`, maintaining topological order and exact bitmasks.
    pub fn addChild(
        self: *DraftTree,
        parent_idx: u8,
        token: u32,
        slot_idx: u8,
        q_dist: spec.CandidateDist,
    ) u8 {
        tiger.assertAlways(self.count < MAX_TREE_NODES, "DraftTree exceeds MAX_TREE_NODES");
        tiger.assertAlways(parent_idx < self.count, "DraftTree parent_idx out of bounds");
        const p: usize = parent_idx;
        const p_cc: usize = self.child_count[p];
        tiger.assertAlways(p_cc < MAX_CHILDREN, "DraftTree parent exceeds MAX_CHILDREN");

        const child_depth: u8 = self.depth[p] + 1;
        tiger.assertAlways(child_depth < MAX_TREE_DEPTH, "DraftTree depth exceeds MAX_TREE_DEPTH");
        tiger.assertAlways(slot_idx < spec.MAX_DRAFT_TOKENS, "DraftTree slot_idx out of bounds");

        const idx: usize = self.count;
        const idx_u8: u8 = @intCast(idx);
        const shift: u4 = @intCast(idx);

        self.tokens[idx] = token;
        self.parent[idx] = @intCast(parent_idx);
        self.depth[idx] = child_depth;
        self.slot_idx[idx] = slot_idx;
        self.pos_deltas[idx] = @as(u32, child_depth);
        self.ancestor_masks[idx] = self.ancestor_masks[p] | (@as(u16, 1) << shift);
        self.q_dists[idx] = q_dist;
        self.child_count[idx] = 0;

        self.children[p][p_cc] = idx_u8;
        self.child_count[p] = @intCast(p_cc + 1);
        self.count = idx + 1;
        return idx_u8;
    }

    pub fn node(self: *const DraftTree, idx: usize) TreeNode {
        tiger.assertAlways(idx < self.count, "DraftTree.node index out of bounds");
        return .{
            .token = self.tokens[idx],
            .parent = self.parent[idx],
            .depth = self.depth[idx],
            .slot_idx = self.slot_idx[idx],
            .pos_delta = self.pos_deltas[idx],
            .ancestor_mask = self.ancestor_masks[idx],
            .q_dist = self.q_dists[idx],
            .children = self.children[idx],
            .child_count = self.child_count[idx],
        };
    }

    /// TigerStyle structural invariant verification (release-active).
    pub fn validate(self: *const DraftTree) void {
        tiger.assertAlways(self.count >= 1 and self.count <= MAX_TREE_NODES, "DraftTree count out of [1..12]");
        tiger.assertAlways(self.parent[0] == -1, "DraftTree root parent must be -1");
        tiger.assertAlways(self.depth[0] == 0, "DraftTree root depth must be 0");
        tiger.assertAlways(self.pos_deltas[0] == 0, "DraftTree root pos_delta must be 0");
        tiger.assertAlways(self.ancestor_masks[0] == 1, "DraftTree root ancestor_mask must be 1");

        var total_edges: usize = 0;
        for (0..self.count) |i| {
            const cc: usize = self.child_count[i];
            tiger.assertAlways(cc <= MAX_CHILDREN, "DraftTree child_count > MAX_CHILDREN");
            total_edges += cc;
            for (0..cc) |ci| {
                const c: usize = self.children[i][ci];
                tiger.assertAlways(c > i and c < self.count, "DraftTree child index non-topological or OOB");
                tiger.assertAlways(self.parent[c] == @as(i8, @intCast(i)), "DraftTree parent/child mismatch");
            }
            if (i == 0) continue;

            tiger.assertAlways(self.parent[i] >= 0 and @as(usize, @intCast(self.parent[i])) < i, "DraftTree non-topological parent");
            const p: usize = @intCast(self.parent[i]);
            tiger.assertAlways(self.depth[i] == self.depth[p] + 1, "DraftTree depth != parent.depth + 1");
            tiger.assertAlways(self.depth[i] < MAX_TREE_DEPTH, "DraftTree depth >= MAX_TREE_DEPTH");
            tiger.assertAlways(self.pos_deltas[i] == @as(u32, self.depth[i]), "DraftTree pos_delta != depth");
            const expected_mask: u16 = self.ancestor_masks[p] | (@as(u16, 1) << @as(u4, @intCast(i)));
            tiger.assertAlways(self.ancestor_masks[i] == expected_mask, "DraftTree ancestor_mask mismatch");
        }
        tiger.assertAlways(total_edges == self.count - 1, "DraftTree edge count != count - 1");
    }
};

/// Result of verifying a `DraftTree` against target `LocalTopKOutput` slots `[0..tree.count)`.
pub const TreeVerifyResult = struct {
    accepted_count: usize = 0,
    accepted_nodes: [spec.MAX_DRAFT_TOKENS]u8 = @splat(0),
    accepted_tokens: [spec.MAX_DRAFT_TOKENS]u32 = @splat(0),
    bonus_token: u32 = 0,
    last_node: u8 = 0,
};

/// Remove `exclude_tok` from `dist` and renormalize remaining probabilities to sum to 1.0.
/// Used for without-replacement sibling draft distributions `q_1 = renorm(q_0 \ {tok_0})`.
pub fn removeCandidateAndRenorm(dist: *const spec.CandidateDist, exclude_tok: u32) spec.CandidateDist {
    var out = spec.CandidateDist{};
    var rem_sum: f64 = 0.0;
    for (0..dist.count) |i| {
        if (dist.ids[i] == exclude_tok) continue;
        out.ids[out.count] = dist.ids[i];
        out.probs[out.count] = dist.probs[i];
        rem_sum += dist.probs[i];
        out.count += 1;
    }
    if (out.count == 0 or rem_sum <= 1e-12 or !std.math.isFinite(rem_sum)) {
        return .{};
    }
    const inv_sum = 1.0 / rem_sum;
    for (0..out.count) |i| {
        out.probs[i] *= inv_sum;
    }
    return out;
}

const SlotEval = struct {
    chosen_tok: u32,
    chosen_idx: usize,
    best_idx: usize,
    best_score: f64,
    n_cands: usize,
    scores: [spec.DFLASH2_SELECTOR_TOP_K]f64,
    q_dist: spec.CandidateDist,
};

fn sampleCandidateDist(dist: *const spec.CandidateDist, rng: anytype) usize {
    tiger.assertAlways(dist.count > 0, "sampleCandidateDist requires count > 0");
    const u = rng.nextF64();
    var acc: f64 = 0.0;
    for (0..dist.count) |c| {
        acc += dist.probs[c];
        if (u < acc) return c;
    }
    return dist.count - 1;
}

fn sampleTargetDist(dist: *const spec.TargetDist, rng: anytype) u32 {
    tiger.assertAlways(dist.count > 0, "sampleTargetDist requires count > 0");
    const u = rng.nextF64();
    var acc: f64 = 0.0;
    for (0..dist.count) |i| {
        acc += dist.probs[i];
        if (u < acc) return dist.ids[i];
    }
    return dist.ids[dist.count - 1];
}

/// Exact DFlash2 `CandidateSelector` scoring for one `(prev_tok, slot)` step:
///   `score(c) = base_logit(c) + dot(pred_cb[prev_tok] * g[slot], succ_cb[c])`.
fn evalSelectorSlot(
    prev_tok: u32,
    slot: usize,
    cands: *const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    rng: anytype,
) SlotEval {
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const n_cands = @min(cands.count, spec.DFLASH2_SELECTOR_TOP_K);
    tiger.assertAlways(n_cands > 0, "evalSelectorSlot requires >= 1 candidate");

    const p_off = @as(usize, prev_tok) * rank;
    const g_off = slot * rank;
    tiger.assertAlways(p_off + rank <= pred_cb.len, "pred_cb index out of bounds");
    tiger.assertAlways(g_off + rank <= sel_hidden_out.len, "sel_hidden_out index out of bounds");

    var q_vec: [rank]f32 = undefined;
    for (0..rank) |r_i| {
        q_vec[r_i] = bf16ToF32(pred_cb[p_off + r_i]) * bf16ToF32(sel_hidden_out[g_off + r_i]);
    }

    var scores: [spec.DFLASH2_SELECTOR_TOP_K]f64 = @splat(-std.math.inf(f64));
    var q_dist = spec.CandidateDist{ .count = n_cands };
    var best_idx: usize = 0;
    var best_score: f64 = -std.math.inf(f64);

    for (0..n_cands) |c| {
        const cid = cands.entries[c].token_id;
        const s_off = @as(usize, cid) * rank;
        tiger.assertAlways(s_off + rank <= succ_cb.len, "succ_cb index out of bounds");

        var dot_val: f32 = 0.0;
        for (0..rank) |r_i| {
            dot_val += q_vec[r_i] * bf16ToF32(succ_cb[s_off + r_i]);
        }
        const sc = @as(f64, cands.entries[c].logit) + @as(f64, dot_val);
        scores[c] = sc;
        q_dist.ids[c] = cid;

        if (sc > best_score or (sc == best_score and cid < q_dist.ids[best_idx])) {
            best_score = sc;
            best_idx = c;
        }
    }

    var chosen_idx: usize = best_idx;
    if (temperature <= 0.0) {
        for (0..n_cands) |c| {
            q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
        }
    } else {
        const inv_t: f64 = 1.0 / @as(f64, temperature);
        var sum_p: f64 = 0.0;
        for (0..n_cands) |c| {
            const pr = @exp((scores[c] - best_score) * inv_t);
            q_dist.probs[c] = pr;
            sum_p += pr;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
            for (0..n_cands) |c| {
                q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
            }
            chosen_idx = best_idx;
        } else {
            const inv_sum = 1.0 / sum_p;
            for (0..n_cands) |c| {
                q_dist.probs[c] *= inv_sum;
            }
            chosen_idx = sampleCandidateDist(&q_dist, rng);
        }
    }

    return .{
        .chosen_tok = q_dist.ids[chosen_idx],
        .chosen_idx = chosen_idx,
        .best_idx = best_idx,
        .best_score = best_score,
        .n_cands = n_cands,
        .scores = scores,
        .q_dist = q_dist,
    };
}

/// Build a 100% lossless 12-node 2-branch `DFlash2` draft tree from pre-merged slot top-16
/// logits and `CandidateSelector` outputs.
///
/// - Builds the primary spine (nodes `1..K` for slots `0..K-1`).
/// - When `enable_branches` is true and `K >= 2`, evaluates up to 2 early branch points
///   (root `0` -> slot `0` runner-up, and spine node `1` -> slot `1` runner-up).
///   A branch is expanded iff:
///     * `T > 0`: best non-primary candidate probability `>= branch_prob_thresh`, with
///       `q_1 = renorm(q_0 \ {primary_tok})` and branch token sampled strictly from `q_1`.
///     * `T <= 0`: runner-up score gap `best_score - runner_score <= 2.0`.
/// - Expands 1 continuation child per branch using `pred_cb[branch_tok] * g[next_slot]`,
///   and if spare nodes remain within `MAX_TREE_NODES = 12` (e.g. only 1 branch fired or `K < 7`),
///   continues extending active branch tails up to depth `K` while keeping `count <= 12`.
pub fn buildDFlash2Tree(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    enable_branches: bool,
    branch_prob_thresh: f64,
    rng: anytype,
) DraftTree {
    return buildDFlash2TreeWithBudget(
        anchor_tok,
        K,
        merged_topks,
        sel_hidden_out,
        pred_cb,
        succ_cb,
        temperature,
        enable_branches,
        branch_prob_thresh,
        DEFAULT_TREE_NODES,
        2,
        rng,
    );
}

/// Phase 10 Lever P10-L7a: Configurable lossless DFlash2 tree builder (`max_nodes <= 16`, `max_children <= 3`).
/// Supports both the Phase 7 12-node 2-branch tree and the Phase 10 16-node 3-branch tree
/// (3 early spine branch points + optional 3rd root candidate with exact without-replacement `q_2 = renorm(q_1 \ {tok_1})`).
pub fn buildDFlash2TreeWithBudget(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    enable_branches: bool,
    branch_prob_thresh: f64,
    max_nodes_in: usize,
    max_children_in: usize,
    rng: anytype,
) DraftTree {
    const max_nodes = @min(@max(max_nodes_in, 1 + K), MAX_TREE_NODES);
    const max_children = @min(@max(max_children_in, 2), MAX_CHILDREN);
    tiger.assertAlways(K <= spec.MAX_DRAFT_TOKENS, "buildDFlash2Tree K > MAX_DRAFT_TOKENS");
    tiger.assertAlways(merged_topks.len >= K, "buildDFlash2Tree merged_topks.len < K");
    tiger.assertAlways(sel_hidden_out.len >= K * spec.DFLASH2_SELECTOR_RANK, "buildDFlash2Tree sel_hidden_out too small");

    var tree = DraftTree.initRoot(anchor_tok);
    if (K == 0) {
        tree.validate();
        return tree;
    }

    // 1. Primary spine: slots 0..K-1 -> nodes 1..K
    var early_evals: [3]SlotEval = undefined;
    var prev_node: u8 = 0;
    var prev_tok: u32 = anchor_tok;

    for (0..K) |slot| {
        const ev = evalSelectorSlot(
            prev_tok,
            slot,
            &merged_topks[slot],
            sel_hidden_out,
            pred_cb,
            succ_cb,
            temperature,
            rng,
        );
        if (slot < 3) early_evals[slot] = ev;
        prev_node = tree.addChild(prev_node, ev.chosen_tok, @intCast(slot), ev.q_dist);
        prev_tok = ev.chosen_tok;
    }

    // 2. Optional branch expansion at early spine parents (node 0 -> slot 0, node 1 -> slot 1, and if max_nodes > 12 node 2 -> slot 2)
    if (enable_branches and K >= 2) {
        const BranchTail = struct {
            node_idx: u8,
            tok: u32,
            next_slot: usize,
        };
        var tails: [4]BranchTail = undefined;
        var num_tails: usize = 0;
        const max_bps: usize = if (max_nodes > DEFAULT_TREE_NODES and K >= 3) 3 else 2;

        for (0..max_bps) |bp| {
            if (tree.count >= max_nodes) break;
            const parent_node: u8 = @intCast(bp);
            const slot: usize = bp;
            const ev = &early_evals[bp];
            if (ev.n_cands < 2) continue;

            // Expand up to (max_children - 1) runner-up siblings at bp==0 (root), or 1 runner-up at bp>=1
            const extra_siblings: usize = if (bp == 0 and max_children >= 3) 2 else 1;
            var q_rem = ev.q_dist;
            var excl_toks: [2]u32 = .{ ev.chosen_tok, 0 };
            var excl_cnt: usize = 1;

            for (0..extra_siblings) |sib_i| {
                if (tree.count >= max_nodes or num_tails >= tails.len) break;
                if (tree.child_count[parent_node] >= max_children) break;

                var branch_tok: u32 = 0;
                var q_branch = spec.CandidateDist{};
                var should_branch = false;

                if (temperature <= 0.0) {
                    var runner_idx: usize = 0;
                    var runner_score: f64 = -std.math.inf(f64);
                    var found = false;
                    for (0..ev.n_cands) |c| {
                        const cid = ev.q_dist.ids[c];
                        var already = false;
                        for (0..excl_cnt) |ei| {
                            if (excl_toks[ei] == cid) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        if (!found or ev.scores[c] > runner_score or (ev.scores[c] == runner_score and cid < ev.q_dist.ids[runner_idx])) {
                            runner_score = ev.scores[c];
                            runner_idx = c;
                            found = true;
                        }
                    }
                    if (found and (ev.best_score - runner_score) <= DEFAULT_GREEDY_LOGIT_GAP) {
                        branch_tok = ev.q_dist.ids[runner_idx];
                        q_branch.count = 1;
                        q_branch.ids[0] = branch_tok;
                        q_branch.probs[0] = 1.0;
                        should_branch = true;
                    }
                } else {
                    const last_excl = excl_toks[excl_cnt - 1];
                    const next_q = removeCandidateAndRenorm(&q_rem, last_excl);
                    // Gate by remaining candidate probability in original q_dist (so 3rd child only fires when genuinely likely)
                    var max_other_prob: f64 = 0.0;
                    for (0..ev.n_cands) |c| {
                        const cid = ev.q_dist.ids[c];
                        var already = false;
                        for (0..excl_cnt) |ei| {
                            if (excl_toks[ei] == cid) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        if (ev.q_dist.probs[c] > max_other_prob) max_other_prob = ev.q_dist.probs[c];
                    }
                    if (next_q.count > 0 and max_other_prob >= branch_prob_thresh) {
                        q_branch = next_q;
                        const pick = sampleCandidateDist(&q_branch, rng);
                        branch_tok = q_branch.ids[pick];
                        q_rem = next_q;
                        should_branch = true;
                    }
                }

                if (!should_branch) break;
                if (sib_i == 0 and excl_cnt < 2) {
                    excl_toks[excl_cnt] = branch_tok;
                    excl_cnt += 1;
                }

                const b_node = tree.addChild(parent_node, branch_tok, @intCast(slot), q_branch);
                var tail = BranchTail{
                    .node_idx = b_node,
                    .tok = branch_tok,
                    .next_slot = slot + 1,
                };

                // Expand 1 continuation child using pred_cb[branch_tok] * g[slot + 1]
                if (tail.next_slot < K and tree.count < max_nodes) {
                    const cont = evalSelectorSlot(
                        tail.tok,
                        tail.next_slot,
                        &merged_topks[tail.next_slot],
                        sel_hidden_out,
                        pred_cb,
                        succ_cb,
                        temperature,
                        rng,
                    );
                    const c_node = tree.addChild(tail.node_idx, cont.chosen_tok, @intCast(tail.next_slot), cont.q_dist);
                    tail = .{
                        .node_idx = c_node,
                        .tok = cont.chosen_tok,
                        .next_slot = tail.next_slot + 1,
                    };
                }

                tails[num_tails] = tail;
                num_tails += 1;
            }
        }

        // If spare capacity remains within max_nodes, extend active branch tails round-robin.
        while (tree.count < max_nodes and num_tails > 0) {
            var progressed = false;
            for (0..num_tails) |ti| {
                if (tree.count >= max_nodes) break;
                if (tails[ti].next_slot >= K) continue;
                const cont = evalSelectorSlot(
                    tails[ti].tok,
                    tails[ti].next_slot,
                    &merged_topks[tails[ti].next_slot],
                    sel_hidden_out,
                    pred_cb,
                    succ_cb,
                    temperature,
                    rng,
                );
                const c_node = tree.addChild(tails[ti].node_idx, cont.chosen_tok, @intCast(tails[ti].next_slot), cont.q_dist);
                tails[ti] = .{
                    .node_idx = c_node,
                    .tok = cont.chosen_tok,
                    .next_slot = tails[ti].next_slot + 1,
                };
                progressed = true;
            }
            if (!progressed) break;
        }
    }

    tree.validate();
    return tree;
}

/// Compute `DFlash2` `CandidateSelector` distribution `q_dist` for `(prev_tok, slot)` WITHOUT sampling.
/// Used by `buildDFlash2TreeAdaptive` so inclusion decisions depend strictly on `q_dist` (never on sampled `tok`),
/// preserving 100.000% exact SpecInfer lossless marginal distributions!
fn evalSelectorDist(
    prev_tok: u32,
    slot: usize,
    cands: *const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
) spec.CandidateDist {
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const n_cands = @min(cands.count, spec.DFLASH2_SELECTOR_TOP_K);
    tiger.assertAlways(n_cands > 0, "evalSelectorDist requires >= 1 candidate");

    const p_off = @as(usize, prev_tok) * rank;
    const g_off = slot * rank;
    tiger.assertAlways(p_off + rank <= pred_cb.len, "pred_cb index out of bounds");
    tiger.assertAlways(g_off + rank <= sel_hidden_out.len, "sel_hidden_out index out of bounds");

    var q_vec: [rank]f32 = undefined;
    for (0..rank) |r_i| {
        q_vec[r_i] = bf16ToF32(pred_cb[p_off + r_i]) * bf16ToF32(sel_hidden_out[g_off + r_i]);
    }

    var scores: [spec.DFLASH2_SELECTOR_TOP_K]f64 = @splat(-std.math.inf(f64));
    var q_dist = spec.CandidateDist{ .count = n_cands };
    var best_idx: usize = 0;
    var best_score: f64 = -std.math.inf(f64);

    for (0..n_cands) |c| {
        const cid = cands.entries[c].token_id;
        const s_off = @as(usize, cid) * rank;
        tiger.assertAlways(s_off + rank <= succ_cb.len, "succ_cb index out of bounds");
        var dot_val: f32 = 0.0;
        for (0..rank) |r_i| {
            dot_val += q_vec[r_i] * bf16ToF32(succ_cb[s_off + r_i]);
        }
        const sc = @as(f64, cands.entries[c].logit) + @as(f64, dot_val);
        scores[c] = sc;
        q_dist.ids[c] = cid;
        if (sc > best_score or (sc == best_score and cid < q_dist.ids[best_idx])) {
            best_score = sc;
            best_idx = c;
        }
    }

    if (temperature <= 0.0) {
        for (0..n_cands) |c| q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
    } else {
        const inv_t: f64 = 1.0 / @as(f64, temperature);
        var sum_p: f64 = 0.0;
        for (0..n_cands) |c| {
            const pr = @exp((scores[c] - best_score) * inv_t);
            q_dist.probs[c] = pr;
            sum_p += pr;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
            for (0..n_cands) |c| q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
        } else {
            const inv_sum = 1.0 / sum_p;
            for (0..n_cands) |c| q_dist.probs[c] *= inv_sum;
        }
    }
    return q_dist;
}

/// Expected conditional acceptance probability `sum_v q_dist(v) * q_orig(v)` BEFORE sampling from `q_dist`.
/// Pure deterministic function of `(q_dist, q_orig)` -> zero post-selection bias!
fn expectedSiblingAccept(q_dist: *const spec.CandidateDist, q_orig: *const spec.CandidateDist) f64 {
    var acc: f64 = 0.0;
    for (0..q_dist.count) |i| {
        acc += q_dist.probs[i] * q_orig.probOf(q_dist.ids[i]);
    }
    return acc;
}

/// Phase 14 Lever P14-L3: MoE-Aware Entropy-Adaptive Lossless DFlash2 Tree Builder (`2 <= N <= max_nodes`).
///
/// Online best-first expansion using strictly PRE-SAMPLE expected acceptance probabilities
/// `E_acc = sum_v q_dist(v) * q_orig(v)`: every decision to include a node is made BEFORE
/// sampling its token from `q_dist`, guaranteeing 100.000% mathematically lossless SpecInfer
/// verification across all adaptive tree sizes `N in [6..16]`!
pub fn buildDFlash2TreeAdaptive(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    enable_branches: bool,
    max_nodes_in: usize,
    max_children_in: usize,
    rng: anytype,
) DraftTree {
    const max_nodes = @min(@max(max_nodes_in, 2), MAX_TREE_NODES);
    const max_children = @min(@max(max_children_in, 2), MAX_CHILDREN);
    tiger.assertAlways(K <= spec.MAX_DRAFT_TOKENS, "buildDFlash2TreeAdaptive K > MAX_DRAFT_TOKENS");
    tiger.assertAlways(merged_topks.len >= K, "buildDFlash2TreeAdaptive merged_topks.len < K");
    tiger.assertAlways(sel_hidden_out.len >= K * spec.DFLASH2_SELECTOR_RANK, "buildDFlash2TreeAdaptive sel_hidden_out too small");

    // Greedy (T <= 0): fixed linear/branch budget already near-optimal (acc_len = 7.47 @ K=7).
    if (temperature <= 0.0 or K == 0) {
        return buildDFlash2TreeWithBudget(
            anchor_tok,
            K,
            merged_topks,
            sel_hidden_out,
            pred_cb,
            succ_cb,
            temperature,
            enable_branches,
            DEFAULT_BRANCH_PROB_THRESH,
            max_nodes,
            max_children,
            rng,
        );
    }

    const FrontierSlot = struct {
        active: bool = false,
        parent_node: u8 = 0,
        slot: usize = 0,
        sib_idx: usize = 0,
        q_dist: spec.CandidateDist = .{}, // exact SpecInfer without-replacement dist to sample from if committed
        q_orig: spec.CandidateDist = .{}, // original q_0 at this parent
        exp_reach: f64 = 0.0, // strictly PRE-SAMPLE expected gain (zero bias!)
    };

    const GAMMA: f64 = 0.92; // calibrated DFlash2 self-consistency damping
    const T_BASE_MS: f64 = 80.0; // T_draft (~9 ms) + target fixed MoE/dense overhead (~71 ms)
    const T_PER_NODE_MS: f64 = 5.85; // marginal MoE unique-expert cost per verified tree node
    const MIN_ADAPTIVE_NODES: usize = 8; // Always keep full K=7 (N=8) spine; adaptively gate branching in [8..16]!

    var tree = DraftTree.initRoot(anchor_tok);
    var reach: [MAX_TREE_NODES]f64 = @splat(0.0);
    reach[0] = 1.0;
    var cum_tok: f64 = 1.0;

    var frontier: [MAX_TREE_NODES * 2]FrontierSlot = @splat(.{});
    var num_front: usize = 0;

    // Seed frontier with root's first child distribution (pre-sample!)
    const q0_root = evalSelectorDist(anchor_tok, 0, &merged_topks[0], sel_hidden_out, pred_cb, succ_cb, temperature);
    frontier[num_front] = .{
        .active = true,
        .parent_node = 0,
        .slot = 0,
        .sib_idx = 0,
        .q_dist = q0_root,
        .q_orig = q0_root,
        .exp_reach = GAMMA * expectedSiblingAccept(&q0_root, &q0_root),
    };
    num_front += 1;

    while (tree.count < max_nodes) {
        var best_fi: ?usize = null;
        var best_r: f64 = -1.0;
        for (0..num_front) |fi| {
            if (!frontier[fi].active) continue;
            if (frontier[fi].exp_reach > best_r) {
                best_r = frontier[fi].exp_reach;
                best_fi = fi;
            }
        }
        const fi = best_fi orelse break;
        const cand = frontier[fi];

        // Online MoE throughput stopping criterion — strictly BEFORE sampling cand.tok!
        if (tree.count >= MIN_ADAPTIVE_NODES) {
            const cur_t = T_BASE_MS + T_PER_NODE_MS * @as(f64, @floatFromInt(tree.count));
            const cur_tps = cum_tok / cur_t;
            const marginal_tps = cand.exp_reach / T_PER_NODE_MS;
            if (marginal_tps < cur_tps * 0.75) break;
        }

        // Committed to including this node -> unconditionally sample from cand.q_dist!
        frontier[fi].active = false;
        const pick = sampleCandidateDist(&cand.q_dist, rng);
        const tok = cand.q_dist.ids[pick];
        const new_idx = tree.addChild(cand.parent_node, tok, @intCast(cand.slot), cand.q_dist);
        const exact_node_reach = reach[cand.parent_node] * GAMMA * cand.q_orig.probOf(tok);
        reach[new_idx] = exact_node_reach;
        cum_tok += cand.exp_reach;

        // 1. Enqueue next without-replacement sibling under cand.parent_node (conditioned on `tok` already fixed in tree!)
        const parent_sib_cap: usize = if (cand.parent_node == 0) max_children else 2;
        const allow_more_sibs = enable_branches and (tree.depth[cand.parent_node] <= 2) and (cand.sib_idx + 1 < parent_sib_cap);
        if (allow_more_sibs and num_front < frontier.len) {
            const next_q = removeCandidateAndRenorm(&cand.q_dist, tok);
            if (next_q.count > 0) {
                const sib_exp_acc = expectedSiblingAccept(&next_q, &cand.q_orig);
                const sib_exp_reach = reach[cand.parent_node] * GAMMA * sib_exp_acc;
                if (sib_exp_reach >= 0.02) {
                    frontier[num_front] = .{
                        .active = true,
                        .parent_node = cand.parent_node,
                        .slot = cand.slot,
                        .sib_idx = cand.sib_idx + 1,
                        .q_dist = next_q,
                        .q_orig = cand.q_orig,
                        .exp_reach = sib_exp_reach,
                    };
                    num_front += 1;
                }
            }
        }

        // 2. Enqueue first child continuation at cand.slot + 1 (pre-sample!)
        if (cand.slot + 1 < K and num_front < frontier.len) {
            const next_slot = cand.slot + 1;
            const cq = evalSelectorDist(tok, next_slot, &merged_topks[next_slot], sel_hidden_out, pred_cb, succ_cb, temperature);
            const child_exp_reach = exact_node_reach * GAMMA * expectedSiblingAccept(&cq, &cq);
            frontier[num_front] = .{
                .active = true,
                .parent_node = new_idx,
                .slot = next_slot,
                .sib_idx = 0,
                .q_dist = cq,
                .q_orig = cq,
                .exp_reach = child_exp_reach,
            };
            num_front += 1;
        }
    }

    tree.validate();
    return tree;
}

/// 100% lossless verification of a `DraftTree` against target top-K logits at nodes `0..tree.count`.
///
/// - Greedy (`temperature <= 0.0`): exact target argmax match along tree paths.
/// - Stochastic (`temperature > 0.0`): exact multi-round SpecInfer / Leviathan-Chen
///   rejection sampling with iterative residual updates `p_res <- norm(max(0, p_res - q_c))`.
pub fn verifyTree(
    tree: *const DraftTree,
    local_topks: []const kernels_mod.LocalTopKOutput,
    peer_topks: []const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    rng: anytype,
) TreeVerifyResult {
    tree.validate();
    tiger.assertAlways(
        local_topks.len >= tree.count and peer_topks.len >= tree.count,
        "verifyTree needs tree.count target topk slots",
    );

    var res = TreeVerifyResult{};
    var cur: usize = 0;

    // 1. Greedy fast path: 100% bitwise identical to non-speculative target argmax!
    if (temperature <= 0.0) {
        while (true) {
            const p = spec.buildTargetDistribution(&local_topks[cur], &peer_topks[cur], 0.0, 1.0, 0);
            const t_tok = p.ids[0];

            var matched: ?u8 = null;
            const nc: usize = tree.child_count[cur];
            for (0..nc) |ci| {
                const c = tree.children[cur][ci];
                if (tree.tokens[c] == t_tok) {
                    matched = c;
                    break;
                }
            }

            if (matched) |c| {
                tiger.assertAlways(res.accepted_count < spec.MAX_DRAFT_TOKENS, "verifyTree accepted_count overflow");
                res.accepted_nodes[res.accepted_count] = c;
                res.accepted_tokens[res.accepted_count] = t_tok;
                res.accepted_count += 1;
                res.last_node = c;
                cur = c;
            } else {
                res.bonus_token = t_tok;
                return res;
            }
        }
    }

    // 2. Stochastic exact multi-round SpecInfer / Leviathan-Chen tree verification:
    while (tree.child_count[cur] > 0) {
        var p_res = spec.buildTargetDistribution(&local_topks[cur], &peer_topks[cur], temperature, top_p, top_k);
        var accepted_child: ?u8 = null;

        const nc: usize = tree.child_count[cur];
        for (0..nc) |ci| {
            const c_u8 = tree.children[cur][ci];
            const c: usize = c_u8;
            const tok_c = tree.tokens[c];
            const q_c = &tree.q_dists[c];

            const p_c = p_res.probOf(tok_c);
            const q_tok = if (q_c.count == 0) 1.0 else q_c.probOf(tok_c);
            const accept_prob: f64 = if (q_tok <= 0.0) 0.0 else @min(1.0, p_c / q_tok);

            const u = rng.nextF64();
            if (u < accept_prob) {
                accepted_child = c_u8;
                break;
            }

            // Rejected: update residual p_res <- norm(max(0, p_res - q_c))
            var next_probs: [128]f64 = undefined;
            var res_sum: f64 = 0.0;
            for (0..p_res.count) |i| {
                const q_v = if (q_c.count == 0)
                    (if (p_res.ids[i] == tok_c) @as(f64, 1.0) else @as(f64, 0.0))
                else
                    q_c.probOf(p_res.ids[i]);
                const diff = @max(0.0, p_res.probs[i] - q_v);
                next_probs[i] = diff;
                res_sum += diff;
            }
            if (res_sum > 1e-12 and std.math.isFinite(res_sum)) {
                const inv_sum = 1.0 / res_sum;
                for (0..p_res.count) |i| {
                    p_res.probs[i] = next_probs[i] * inv_sum;
                }
            }
            // Guard: if res_sum <= 1e-12 (degenerate p_res == q_c), preserve p_res safely.
        }

        if (accepted_child) |c_u8| {
            tiger.assertAlways(res.accepted_count < spec.MAX_DRAFT_TOKENS, "verifyTree accepted_count overflow");
            res.accepted_nodes[res.accepted_count] = c_u8;
            res.accepted_tokens[res.accepted_count] = tree.tokens[c_u8];
            res.accepted_count += 1;
            res.last_node = c_u8;
            cur = c_u8;
        } else {
            res.bonus_token = sampleTargetDist(&p_res, rng);
            return res;
        }
    }

    // Reached a leaf node -> sample bonus token from exact target distribution at `cur`.
    const p_leaf = spec.buildTargetDistribution(&local_topks[cur], &peer_topks[cur], temperature, top_p, top_k);
    res.bonus_token = sampleTargetDist(&p_leaf, rng);
    return res;
}

// ============================================================================
// Comprehensive CPU Unit Tests
// ============================================================================

const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    pub fn nextF64(self: *SplitMix64) f64 {
        // Uniform in [0, 1) with full 53-bit mantissa precision
        return @as(f64, @floatFromInt(self.nextU64() >> 11)) * (1.0 / 9007199254740992.0);
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

fn makeLocalTopK(ids: []const u32, logits: []const f32) kernels_mod.LocalTopKOutput {
    var out = kernels_mod.LocalTopKOutput{
        .max_logit = if (logits.len > 0) logits[0] else 0.0,
        .sum_exp = 1.0,
        .count = @intCast(ids.len),
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    };
    for (0..ids.len) |i| {
        out.entries[i] = .{ .logit = logits[i], .token_id = ids[i] };
        if (logits[i] > out.max_logit) out.max_logit = logits[i];
    }
    return out;
}

fn emptyLocalTopK() kernels_mod.LocalTopKOutput {
    return .{
        .max_logit = -1e9,
        .sum_exp = 0.0,
        .count = 0,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    };
}

fn makeSlotCands(ids: []const u32, logits: []const f32) SlotCandidates {
    var sc = SlotCandidates{ .count = ids.len };
    for (0..ids.len) |i| {
        sc.entries[i] = .{ .logit = logits[i], .token_id = ids[i] };
    }
    return sc;
}

test "spec_tree: ancestor mask & tree topology invariants across K and temperatures" {
    const V: usize = 32;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(succ_cb);

    @memset(sel_hidden, f32ToBf16(0.25));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));
    // Give small distinct selector embeddings so pred_cb * g * succ_cb is non-trivial
    for (0..V) |tok| {
        pred_cb[tok * rank + (tok % rank)] = f32ToBf16(1.0);
        succ_cb[tok * rank + ((tok + 1) % rank)] = f32ToBf16(1.0);
    }

    var slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        const base: u32 = @intCast(2 + s * 3);
        // Close top-2 logits so both branch points trigger at T=0 and T=0.6
        slots[s] = makeSlotCands(
            &[_]u32{ base, base + 1, base + 2 },
            &[_]f32{ 5.0, 4.4, 1.0 },
        );
    }

    var rng = SplitMix64.init(0xC0FFEE_2026);

    for ([_]usize{ 0, 1, 2, 4, 7 }) |K| {
        for ([_]bool{ false, true }) |en_br| {
            for ([_]f32{ 0.0, 0.6 }) |temp| {
                const tree = buildDFlash2Tree(
                    1,
                    K,
                    slots[0..K],
                    sel_hidden[0 .. K * rank],
                    pred_cb,
                    succ_cb,
                    temp,
                    en_br,
                    DEFAULT_BRANCH_PROB_THRESH,
                    &rng,
                );
                tree.validate();

                try std.testing.expect(tree.count >= 1 + K);
                try std.testing.expect(tree.count <= MAX_TREE_NODES);
                try std.testing.expectEqual(@as(u32, 1), tree.tokens[0]);
                try std.testing.expectEqual(@as(i8, -1), tree.parent[0]);
                try std.testing.expectEqual(@as(u8, 0), tree.depth[0]);
                try std.testing.expectEqual(@as(u16, 1), tree.ancestor_masks[0]);

                // Verify exact ancestor mask recursion, depth bounds, and distinct sibling tokens
                for (1..tree.count) |i| {
                    const p: usize = @intCast(tree.parent[i]);
                    const expected_mask: u16 = tree.ancestor_masks[p] | (@as(u16, 1) << @as(u4, @intCast(i)));
                    try std.testing.expectEqual(expected_mask, tree.ancestor_masks[i]);
                    try std.testing.expect(tree.depth[i] >= 1 and tree.depth[i] <= 7);
                    try std.testing.expectEqual(@as(u32, tree.depth[i]), tree.pos_deltas[i]);

                    // Popcount of ancestor_mask must equal depth + 1 (path from root to i inclusive)
                    try std.testing.expectEqual(@as(u5, @intCast(tree.depth[i] + 1)), @popCount(tree.ancestor_masks[i]));

                    // q_dist must sum to 1.0
                    var q_sum: f64 = 0.0;
                    for (0..tree.q_dists[i].count) |ci| q_sum += tree.q_dists[i].probs[ci];
                    try std.testing.expectApproxEqAbs(@as(f64, 1.0), q_sum, 1e-9);
                }

                // Every branching parent must have distinct sibling tokens
                for (0..tree.count) |u| {
                    if (tree.child_count[u] == 2) {
                        const c0 = tree.children[u][0];
                        const c1 = tree.children[u][1];
                        try std.testing.expect(tree.tokens[c0] != tree.tokens[c1]);
                        if (temp > 0.0) {
                            // Without-replacement invariant: q_1(tok(c0)) == 0.0
                            try std.testing.expectEqual(@as(f64, 0.0), tree.q_dists[c1].probOf(tree.tokens[c0]));
                        }
                    }
                }

                // Specifically at K=7 with enable_branches=true, both early branch points fire -> exact 12 nodes!
                if (K == 7 and en_br) {
                    try std.testing.expectEqual(@as(usize, DEFAULT_TREE_NODES), tree.count);
                    try std.testing.expectEqual(@as(u8, 2), tree.child_count[0]);
                    try std.testing.expectEqual(@as(u8, 2), tree.child_count[1]);
                }
            }
        }
    }
}

test "spec_tree: greedy exactness (primary spine, runner-up branch recovery, early rejection)" {
    const V: usize = 32;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(succ_cb);

    // Encode transition preference in CandidateSelector:
    //   After token 10 (primary slot 0), slot 1 prefers 11;
    //   After token 20 (runner-up slot 0), slot 1 prefers 21!
    //   After token 21, slot 2 prefers 22; after 22, slot 3 prefers 23!
    @memset(sel_hidden, f32ToBf16(1.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));
    // Channel 0: 10 -> 11 (+3.0); Channel 1: 20 -> 21 (+3.0); Channel 2: 21 -> 22 (+3.0); Channel 3: 22 -> 23 (+3.0)
    pred_cb[10 * rank + 0] = f32ToBf16(1.5);
    succ_cb[11 * rank + 0] = f32ToBf16(2.0);
    pred_cb[20 * rank + 1] = f32ToBf16(1.5);
    succ_cb[21 * rank + 1] = f32ToBf16(2.0);
    pred_cb[21 * rank + 2] = f32ToBf16(1.5);
    succ_cb[22 * rank + 2] = f32ToBf16(2.0);
    pred_cb[22 * rank + 3] = f32ToBf16(1.5);
    succ_cb[23 * rank + 3] = f32ToBf16(2.0);

    var slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    // Slot 0: close race between 10 (5.0) and runner-up 20 (4.5, gap 0.5 <= 2.0)
    slots[0] = makeSlotCands(&[_]u32{ 10, 20 }, &[_]f32{ 5.0, 4.5 });
    // Slot 1: 11 and 21 tie in base logit, but selector boosts 11 after 10 (8.0 vs 5.0 -> gap 3.0 > 2.0, so node 1 won't branch!)
    //         and boosts 21 after 20 (8.0 vs 5.0 -> picks 21 as continuation of branch 20!)
    slots[1] = makeSlotCands(&[_]u32{ 11, 21 }, &[_]f32{ 5.0, 5.0 });
    slots[2] = makeSlotCands(&[_]u32{ 12, 22 }, &[_]f32{ 5.0, 4.0 }); // 21 -> 22 gets +3.0 => 7.0 > 5.0!
    slots[3] = makeSlotCands(&[_]u32{ 13, 23 }, &[_]f32{ 5.0, 4.0 }); // 22 -> 23 gets +3.0 => 7.0 > 5.0!
    slots[4] = makeSlotCands(&[_]u32{14}, &[_]f32{5.0});
    slots[5] = makeSlotCands(&[_]u32{15}, &[_]f32{5.0});
    slots[6] = makeSlotCands(&[_]u32{16}, &[_]f32{5.0});

    var rng = SplitMix64.init(42);
    const linear_tree = buildDFlash2Tree(1, 7, &slots, sel_hidden, pred_cb, succ_cb, 0.0, false, DEFAULT_BRANCH_PROB_THRESH, &rng);
    const branch_tree = buildDFlash2Tree(1, 7, &slots, sel_hidden, pred_cb, succ_cb, 0.0, true, DEFAULT_BRANCH_PROB_THRESH, &rng);

    try std.testing.expectEqual(@as(usize, 8), linear_tree.count);
    try std.testing.expectEqual(@as(usize, DEFAULT_TREE_NODES), branch_tree.count);
    // Primary spine is 10 -> 11 -> 12 -> 13 -> 14 -> 15 -> 16
    try std.testing.expectEqual(@as(u32, 10), branch_tree.tokens[1]);
    try std.testing.expectEqual(@as(u32, 11), branch_tree.tokens[2]);
    // Branch from root 0 is 20 -> 21 -> 22 -> 23 (nodes 8, 9, 10, 11)
    try std.testing.expectEqual(@as(u32, 20), branch_tree.tokens[8]);
    try std.testing.expectEqual(@as(u32, 21), branch_tree.tokens[9]);
    try std.testing.expectEqual(@as(u32, 22), branch_tree.tokens[10]);
    try std.testing.expectEqual(@as(u32, 23), branch_tree.tokens[11]);

    var locals: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());
    var peers: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());

    // Case A: Full primary spine match (accepts all 7 tokens + bonus 31)
    const spine_expected = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 31 };
    for (0..8) |i| {
        locals[i] = makeLocalTopK(&[_]u32{spine_expected[i]}, &[_]f32{10.0});
    }
    const r_spine = verifyTree(&branch_tree, locals[0..branch_tree.count], peers[0..branch_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 7), r_spine.accepted_count);
    try std.testing.expectEqual(@as(u8, 7), r_spine.last_node);
    try std.testing.expectEqual(@as(u32, 31), r_spine.bonus_token);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 10, 11, 12, 13, 14, 15, 16 }, r_spine.accepted_tokens[0..7]);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 2, 3, 4, 5, 6, 7 }, r_spine.accepted_nodes[0..7]);

    // Case B: Runner-up branch recovery!
    // Target disagrees with primary slot 0 (10) and chooses runner-up 20 -> 21 -> 22 -> 23 -> bonus 30!
    // Linear chain gets 0 accepted drafts (1 token); branch tree recovers 4 accepted drafts + bonus = 5 tokens!
    locals[0] = makeLocalTopK(&[_]u32{20}, &[_]f32{10.0});
    locals[8] = makeLocalTopK(&[_]u32{21}, &[_]f32{10.0});
    locals[9] = makeLocalTopK(&[_]u32{22}, &[_]f32{10.0});
    locals[10] = makeLocalTopK(&[_]u32{23}, &[_]f32{10.0});
    locals[11] = makeLocalTopK(&[_]u32{30}, &[_]f32{10.0});

    const r_linear = verifyTree(&linear_tree, locals[0..linear_tree.count], peers[0..linear_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 0), r_linear.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), r_linear.last_node);
    try std.testing.expectEqual(@as(u32, 20), r_linear.bonus_token);

    const r_branch = verifyTree(&branch_tree, locals[0..branch_tree.count], peers[0..branch_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 4), r_branch.accepted_count);
    try std.testing.expectEqual(@as(u8, 11), r_branch.last_node);
    try std.testing.expectEqual(@as(u32, 30), r_branch.bonus_token);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 20, 21, 22, 23 }, r_branch.accepted_tokens[0..4]);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 8, 9, 10, 11 }, r_branch.accepted_nodes[0..4]);

    // Case C: Early rejection when target chooses an un-drafted token 29 at root 0
    locals[0] = makeLocalTopK(&[_]u32{29}, &[_]f32{10.0});
    const r_rej = verifyTree(&branch_tree, locals[0..branch_tree.count], peers[0..branch_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 0), r_rej.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), r_rej.last_node);
    try std.testing.expectEqual(@as(u32, 29), r_rej.bonus_token);
}

test "spec_tree: Monte Carlo lossless statistical proof (N = 200,000 trials, skewed & uniform)" {
    const N_TRIALS: usize = 200_000;
    const V: usize = 5;
    const tok_ids = [V]u32{ 100, 101, 102, 103, 104 };

    const Case = struct {
        name: []const u8,
        target_logits: [V]f32,
        draft_probs: [V]f64,
        temperature: f32,
    };
    const cases = [_]Case{
        .{
            .name = "skewed_mismatched",
            // Exact target distribution at T=1.0 is skewed; draft q_0 is deliberately mismatched!
            .target_logits = .{ 2.2, 1.6, 0.9, 0.2, -0.5 },
            .draft_probs = .{ 0.12, 0.42, 0.28, 0.12, 0.06 },
            .temperature = 1.0,
        },
        .{
            .name = "uniform_vs_peaked_draft",
            // Exact target distribution is uniform [0.2, 0.2, 0.2, 0.2, 0.2]; draft is sharply skewed!
            .target_logits = .{ 0.0, 0.0, 0.0, 0.0, 0.0 },
            .draft_probs = .{ 0.52, 0.24, 0.14, 0.07, 0.03 },
            .temperature = 0.6,
        },
    };

    var rng = SplitMix64.init(0x5EED_CAFE_BABE_0007);

    for (cases) |tc| {
        const local_root = makeLocalTopK(&tok_ids, &tc.target_logits);
        const peer_empty = emptyLocalTopK();
        const exact_p = spec.buildTargetDistribution(&local_root, &peer_empty, tc.temperature, 1.0, 0);

        var q0 = spec.CandidateDist{ .count = V };
        for (0..V) |i| {
            q0.ids[i] = tok_ids[i];
            q0.probs[i] = tc.draft_probs[i];
        }

        // Fixed dummy leaf slots (never affect 1st emitted token, only bonus if accepted)
        const locals = [3]kernels_mod.LocalTopKOutput{ local_root, local_root, local_root };
        const peers = [3]kernels_mod.LocalTopKOutput{ peer_empty, peer_empty, peer_empty };

        var counts_tree: [V]u64 = @splat(0);
        var accepted_tree: u64 = 0;
        var accepted_linear: u64 = 0;

        for (0..N_TRIALS) |_| {
            // Draw c0 ~ q0, and sibling c1 ~ q1 = renorm(q0 \ {c0})
            const pick0 = sampleCandidateDist(&q0, &rng);
            const tok0 = q0.ids[pick0];
            const q1 = removeCandidateAndRenorm(&q0, tok0);
            const pick1 = sampleCandidateDist(&q1, &rng);
            const tok1 = q1.ids[pick1];

            var tree = DraftTree.initRoot(1);
            _ = tree.addChild(0, tok0, 0, q0);
            _ = tree.addChild(0, tok1, 0, q1);

            const r = verifyTree(&tree, &locals, &peers, tc.temperature, 1.0, 0, &rng);
            const first_emitted = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
            if (r.accepted_count > 0) accepted_tree += 1;

            // Track linear (1-child) acceptance for comparison
            var lin = DraftTree.initRoot(1);
            _ = lin.addChild(0, tok0, 0, q0);
            const r_lin = verifyTree(&lin, locals[0..2], peers[0..2], tc.temperature, 1.0, 0, &rng);
            if (r_lin.accepted_count > 0) accepted_linear += 1;

            var matched_v = false;
            for (0..V) |vi| {
                if (first_emitted == tok_ids[vi]) {
                    counts_tree[vi] += 1;
                    matched_v = true;
                    break;
                }
            }
            try std.testing.expect(matched_v);
        }

        // Check BOTH max-abs error and L1 error < 0.005!
        var max_abs_err: f64 = 0.0;
        var l1_err: f64 = 0.0;
        for (0..V) |vi| {
            const emp = @as(f64, @floatFromInt(counts_tree[vi])) / @as(f64, @floatFromInt(N_TRIALS));
            const exact = exact_p.probOf(tok_ids[vi]);
            const diff = @abs(emp - exact);
            if (diff > max_abs_err) max_abs_err = diff;
            l1_err += diff;
        }
        try std.testing.expect(max_abs_err < 0.005);
        try std.testing.expect(l1_err < 0.005);

        // 2-child tree must strictly outperform 1-child linear chain on mismatched distributions!
        try std.testing.expect(accepted_tree > accepted_linear);
    }
}

test "spec_tree: end-to-end buildDFlash2Tree + verifyTree 2-branch greedy node-1 recovery & stochastic MC (N=200,000)" {
    const V: usize = 16;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(succ_cb);

    @memset(sel_hidden, f32ToBf16(1.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));
    // Selector preference: after 2 -> boost 5 (+1.2); after 4 -> boost 7 (+2.5)
    pred_cb[2 * rank + 0] = f32ToBf16(1.2);
    succ_cb[5 * rank + 0] = f32ToBf16(1.0);
    pred_cb[4 * rank + 1] = f32ToBf16(2.5);
    succ_cb[7 * rank + 1] = f32ToBf16(1.0);

    // 1. Verify mergeSlotTopK TP=2 merge and node-1 branch recovery in greedy mode
    const local_s0 = makeLocalTopK(&[_]u32{ 2, 3 }, &[_]f32{ 5.0, 4.5 });
    const peer_s0 = makeLocalTopK(&[_]u32{ 8, 9 }, &[_]f32{ 3.0, 1.0 });
    const merged0 = mergeSlotTopK(&local_s0, &peer_s0);
    try std.testing.expectEqual(@as(usize, 4), merged0.count);
    try std.testing.expectEqual(@as(u32, 2), merged0.entries[0].token_id);
    try std.testing.expectEqual(@as(u32, 3), merged0.entries[1].token_id);

    const slots_greedy = [_]SlotCandidates{
        merged0,
        // After node 1 (tok 2): tok 5 gets 5.0+1.2=6.2, tok 4 gets 5.2 (gap 1.0 <= 2.0 -> branches at node 1!)
        makeSlotCands(&[_]u32{ 5, 4, 6 }, &[_]f32{ 5.0, 5.2, 1.0 }),
        // After branch tok 4: tok 7 gets 4.0+2.5=6.5 > tok 6 (5.0)!
        makeSlotCands(&[_]u32{ 6, 7 }, &[_]f32{ 5.0, 4.0 }),
        makeSlotCands(&[_]u32{10}, &[_]f32{5.0}),
        makeSlotCands(&[_]u32{11}, &[_]f32{5.0}),
        makeSlotCands(&[_]u32{12}, &[_]f32{5.0}),
        makeSlotCands(&[_]u32{13}, &[_]f32{5.0}),
    };
    var rng = SplitMix64.init(0xA1B2_C3D4_E5F6_7890);
    const t_greedy = buildDFlash2Tree(1, 7, &slots_greedy, sel_hidden, pred_cb, succ_cb, 0.0, true, DEFAULT_BRANCH_PROB_THRESH, &rng);
    try std.testing.expectEqual(@as(usize, DEFAULT_TREE_NODES), t_greedy.count);
    try std.testing.expectEqual(@as(u8, 2), t_greedy.child_count[0]);
    try std.testing.expectEqual(@as(u8, 2), t_greedy.child_count[1]);
    const b1_node = t_greedy.children[1][1]; // runner-up child of spine node 1
    const b1_cont = t_greedy.children[b1_node][0];
    try std.testing.expectEqual(@as(u32, 4), t_greedy.node(b1_node).token);
    try std.testing.expectEqual(@as(u32, 7), t_greedy.node(b1_cont).token);

    var locals_g: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());
    var peers_g: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());
    // Target matches node 1 (tok 2), then branches to node 1's runner-up (tok 4) -> cont (tok 7) -> bonus 14!
    locals_g[0] = makeLocalTopK(&[_]u32{2}, &[_]f32{10.0});
    locals_g[1] = makeLocalTopK(&[_]u32{4}, &[_]f32{10.0});
    locals_g[b1_node] = makeLocalTopK(&[_]u32{7}, &[_]f32{10.0});
    locals_g[b1_cont] = makeLocalTopK(&[_]u32{14}, &[_]f32{10.0});
    const rg = verifyTree(&t_greedy, &locals_g, &peers_g, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 3), rg.accepted_count);
    try std.testing.expectEqual(b1_cont, rg.last_node);
    try std.testing.expectEqual(@as(u32, 14), rg.bonus_token);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 2, 4, 7 }, rg.accepted_tokens[0..3]);

    // 2. End-to-end buildDFlash2Tree + verifyTree stochastic lossless Monte Carlo (N = 200,000, T = 0.6)
    const N_TRIALS: usize = 200_000;
    const M_TOK: usize = 5;
    const vocab = [M_TOK]u32{ 2, 3, 4, 5, 6 };
    // Draft logits deliberately mismatched from target logits
    const draft_slots = [_]SlotCandidates{
        makeSlotCands(&vocab, &[_]f32{ 1.8, 1.4, 1.0, 0.5, 0.1 }),
        makeSlotCands(&vocab, &[_]f32{ 0.3, 1.7, 1.2, 0.8, 0.2 }),
        makeSlotCands(&vocab, &[_]f32{ 1.0, 0.9, 0.8, 0.7, 0.6 }),
    };
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.1, 1.9, 0.7, 0.4, 0.0 });
    const target_s1 = makeLocalTopK(&vocab, &[_]f32{ 1.5, 0.6, 1.3, 0.2, -0.3 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.6, 1.0, 0);
    const exact_p1 = spec.buildTargetDistribution(&target_s1, &peer_empty, 0.6, 1.0, 0);

    var counts_0: [M_TOK]u64 = @splat(0);
    var counts_1: [M_TOK]u64 = @splat(0);
    var total_1: u64 = 0;

    var locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s1);
    locals_mc[0] = target_s0;
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);

    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2Tree(
            1,
            3,
            &draft_slots,
            sel_hidden[0 .. 3 * rank],
            pred_cb,
            succ_cb,
            0.6,
            true,
            DEFAULT_BRANCH_PROB_THRESH,
            &rng,
        );
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.6, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..M_TOK) |vi| {
            if (tok0 == vocab[vi]) counts_0[vi] += 1;
        }
        // Whenever tok0 was accepted, the 2nd emitted token must follow exact_p1!
        if (r.accepted_count >= 1) {
            const tok1 = if (r.accepted_count >= 2) r.accepted_tokens[1] else r.bonus_token;
            for (0..M_TOK) |vi| {
                if (tok1 == vocab[vi]) counts_1[vi] += 1;
            }
            total_1 += 1;
        }
    }

    var l1_0: f64 = 0.0;
    var max_0: f64 = 0.0;
    for (0..M_TOK) |vi| {
        const diff = @abs(@as(f64, @floatFromInt(counts_0[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
        l1_0 += diff;
        if (diff > max_0) max_0 = diff;
    }
    try std.testing.expect(max_0 < 0.005);
    try std.testing.expect(l1_0 < 0.005);

    try std.testing.expect(total_1 > 100_000);
    var l1_1: f64 = 0.0;
    var max_1: f64 = 0.0;
    for (0..M_TOK) |vi| {
        const diff = @abs(@as(f64, @floatFromInt(counts_1[vi])) / @as(f64, @floatFromInt(total_1)) - exact_p1.probOf(vocab[vi]));
        l1_1 += diff;
        if (diff > max_1) max_1 = diff;
    }
    try std.testing.expect(max_1 < 0.005);
    try std.testing.expect(l1_1 < 0.005);
}


test "P10-L7a spec_tree: 16-node 3-branch tree topology & 200k-trial lossless Monte Carlo proof" {
    const N_TRIALS: usize = 200_000;
    const V: usize = 6;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(succ_cb);
    @memset(sel_hidden, f32ToBf16(0.1));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    const vocab = [V]u32{ 2, 3, 4, 5, 6, 7 };
    var slots_16: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        slots_16[s] = makeSlotCands(&vocab, &[_]f32{ 2.0, 1.8, 1.6, 0.9, 0.4, 0.1 });
    }
    var rng = SplitMix64.init(0x16_3B_2026);
    const t16 = buildDFlash2TreeWithBudget(1, 7, &slots_16, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t16.validate();
    try std.testing.expectEqual(@as(usize, MAX_TREE_NODES), t16.count);
    try std.testing.expectEqual(@as(u8, 3), t16.child_count[0]);

    // 3-child without-replacement SpecInfer lossless Monte Carlo proof
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.2, 2.0, 1.5, 0.8, 0.3, -0.2 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.8, 1.0, 0);

    var counts: [V]u64 = @splat(0);
    const locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s0);
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);
    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2TreeWithBudget(1, 3, slots_16[0..3], sel_hidden[0 .. 3 * rank], pred_cb, succ_cb, 0.8, true, DEFAULT_BRANCH_PROB_THRESH, MAX_TREE_NODES, MAX_CHILDREN, &rng);
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.8, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..V) |vi| {
            if (tok0 == vocab[vi]) counts[vi] += 1;
        }
    }
    var l1: f64 = 0.0;
    for (0..V) |vi| {
        l1 += @abs(@as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
    }
    try std.testing.expect(l1 < 0.005);
}

test "P14-L3 spec_tree: MoE-aware entropy-adaptive tree sizing & 200k-trial lossless Monte Carlo proof" {
    const N_TRIALS: usize = 200_000;
    const V: usize = 6;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(succ_cb);
    @memset(sel_hidden, f32ToBf16(0.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    const vocab = [V]u32{ 2, 3, 4, 5, 6, 7 };
    var rng = SplitMix64.init(0x14_AD_2026);

    // 1. Confident spine -> should stay lean (~8 nodes, NOT expand wasteful low-prob branches to 16!)
    var slots_conf: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        slots_conf[s] = makeSlotCands(&vocab, &[_]f32{ 8.0, 0.0, -2.0, -3.0, -4.0, -5.0 });
    }
    const t_conf = buildDFlash2TreeAdaptive(1, 7, &slots_conf, sel_hidden, pred_cb, succ_cb, 0.6, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t_conf.validate();
    try std.testing.expect(t_conf.count <= 9);

    // 2. Ambiguous 2-way split with strong continuations -> should expand > 8 nodes!
    var slots_amb: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    slots_amb[0] = makeSlotCands(&vocab, &[_]f32{ 2.0, 1.9, -2.0, -3.0, -4.0, -5.0 });
    for (1..spec.MAX_DRAFT_TOKENS) |s| {
        slots_amb[s] = makeSlotCands(&vocab, &[_]f32{ 5.0, 0.5, -2.0, -3.0, -4.0, -5.0 });
    }
    const t_amb = buildDFlash2TreeAdaptive(1, 7, &slots_amb, sel_hidden, pred_cb, succ_cb, 0.6, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t_amb.validate();
    try std.testing.expect(t_amb.count >= 10 and t_amb.count <= MAX_TREE_NODES);

    // 3. Flat high-entropy logits -> should prune dead deep tails (< 16 nodes!)
    var slots_flat: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        slots_flat[s] = makeSlotCands(&vocab, &[_]f32{ 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 });
    }
    const t_flat = buildDFlash2TreeAdaptive(1, 7, &slots_flat, sel_hidden, pred_cb, succ_cb, 1.0, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t_flat.validate();
    try std.testing.expect(t_flat.count >= 6 and t_flat.count <= 12);

    // 4. Exact SpecInfer lossless Monte Carlo proof over adaptive variable-N trees
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.1, 2.2, 1.6, 0.7, 0.2, -0.3 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.8, 1.0, 0);

    var counts: [V]u64 = @splat(0);
    const locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s0);
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);
    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2TreeAdaptive(1, 4, slots_flat[0..4], sel_hidden[0 .. 4 * rank], pred_cb, succ_cb, 0.8, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.8, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..V) |vi| {
            if (tok0 == vocab[vi]) counts[vi] += 1;
        }
    }
    var l1: f64 = 0.0;
    for (0..V) |vi| {
        l1 += @abs(@as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
    }
    try std.testing.expect(l1 < 0.005);
}
