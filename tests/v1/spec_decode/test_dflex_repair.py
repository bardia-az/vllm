# SPDX-License-Identifier: Apache-2.0
"""Verify the repair policy independently of hardware and model weights."""

import pytest

from vllm.config.speculative import DFlexRepairConfig
from vllm.v1.spec_decode.dflex_repair import (
    DeferredCorrection,
    DeferredTail,
    Exit,
    RequestHistory,
    Scores,
    allocate,
    branch_tails,
    chain,
    committed_exit,
    pack,
    parallel_tree,
    prune,
    rank,
    repair_fresh,
    spine_widths,
    successors,
    tail_widths,
    unpack_tree,
)


def test_private_int8_head_requires_full_vocabulary():
    DFlexRepairConfig(int8_draft_head=True).validate_budget(15, 31)
    with pytest.raises(ValueError, match="int8_draft_head"):
        DFlexRepairConfig(int8_draft_head=True, draft_vocab_limit=4096).validate_budget(15, 31)


def test_deferred_lookup_requires_stable_proposals():
    opts = dict(overlap_lookup=True, early_score=True, overlap_features=True, overlap_commit=True, fresh_topk=4)
    DFlexRepairConfig(**opts).validate_budget(15, 31)
    for override in (dict(lookup_tokens=1), dict(late="chain"), dict(early_score=False), dict(fresh_topk=1)):
        with pytest.raises(ValueError, match="overlap_lookup"):
            DFlexRepairConfig(**(opts | override)).validate_budget(15, 31)


def test_device_frontier_requires_a_bounded_branching_layout():
    options = dict(device_frontier=True, spine_topk=3, tail_topk=3, fused_inputs=True)
    DFlexRepairConfig(**options, rescore_nodes=15).validate_budget(15, 31)
    for nodes in (0, 31, 33):
        with pytest.raises(ValueError, match="device_frontier"):
            DFlexRepairConfig(**options, rescore_nodes=nodes).validate_budget(15, 31)


def test_equal_reach_uses_row_then_token_even_on_a_full_frontier():
    tree = chain(8, [4, 2], ())
    scores = Scores(
        [[(4, .5), (9, .25), (6, .25)], [(2, .5), (1, .5)], [(3, 1.)]], [0., .5, .5]
    )
    alive, top = rank(tree, scores, 2, ())
    assert alive == [1., .5, .25]
    assert top == [Exit(0, 6, .25), Exit(0, 9, .25)]
    assert rank(tree, scores, 2, {6})[1] == [Exit(0, 9, .25), Exit(1, 1, .25)]
    assert rank(tree, scores, 0, ())[1] == []


def test_history_queries_use_only_verified_tokens_and_keep_the_attachment():
    history = RequestHistory([7, 8, 9, 4, 5, 6, 7], 3)
    history.extend([8])
    tree = chain(8, [9, 1, 2, 3], ())
    assert history.graft(tree, 8, 4, 4, ()) is tree
    assert history.graft(tree, 7, 4, 4, {4}) is tree
    result = history.graft(tree, 7, 4, 4, {6})
    assert result.tokens == [8, 9, 1, 4, 5]
    assert result.parents == [-1, 0, 1, 1, 3]
    assert history.tokens == [7, 8, 9, 4, 5, 6, 7, 8]
    assert history.graft(tree, 7, 2, 4, ()).tokens == [8, 9, 4]


def test_parallel_tree_shares_prefixes_and_packs_greedy_rows_first():
    rows = [[0.6, 0.4, 1, 2], [0.8, 0.2, 3, 4], [0.9, 0.1, 5, 6]]
    tree = parallel_tree(9, rows, 5, ())
    assert tree.tokens == [9, 1, 3, 5, 2, 3]
    assert tree.parents == [-1, 0, 1, 2, 0, 4]
    assert tree.accept([2, 0, 0, 0, 3, 7], 6) == [0, 4, 5]
    assert parallel_tree(9, rows, 1, {1}).tokens == [9, 2]
    assert parallel_tree(9, rows, 3, {1, 2}).tokens == [9]
    assert parallel_tree(9, rows, 0, ()).tokens == [9]


def test_parallel_tree_protect_and_conflicting_modes():
    rows = [[0.51, 0.49, 1, 2]] * 3
    packed = parallel_tree(9, rows, 3, (), protect=3)
    assert packed.tokens == [9, 1, 1, 1]
    assert packed.parents == [-1, 0, 1, 2]
    with pytest.raises(ValueError, match="spine_topk"):
        DFlexRepairConfig(spine_topk=3).validate_budget(15, 31)
    with pytest.raises(ValueError, match="fresh_topk"):
        DFlexRepairConfig(fresh_topk=3, fresh_repairs=1).validate_budget(15, 31)


def test_ar_repair_splits_again_under_one_global_budget():
    policy = DFlexRepairConfig(tail_topk=2, tips=1)
    spine = chain(9, [1, 2, 3], ())
    fork = Exit(1, 4, 0.65)
    tail = [[0.6, 0.4, 5, 6], [0.95, 0.05, 7, 8]]
    tree = branch_tails(
        policy, 6, spine, [1, 0.9, 0.15, 0.1], [(fork, tail)], {8}, [fork, Exit(0, 10, 0.05)]
    )
    assert tree.tokens == [9, 1, 4, 5, 7, 6, 7]
    assert tree.parents == [-1, 0, 1, 2, 3, 2, 5]
    assert tree.accept([1, 4, 6, 0, 0, 7, 0], 7) == [0, 1, 2, 5, 6]


def test_ar_rescoring_can_promote_a_sibling_and_its_own_repair():
    policy = DFlexRepairConfig(spine_topk=2, tail_topk=2, rescore_nodes=5)
    policy.validate_budget(15, 31)
    tree = unpack_tree([9, 1, 2, 3, 4, 5], [-1, 0, 1, 2, 0, 4], 5, 10)
    scores = Scores([[], [], [], [], [(6, 0.8)], []], [1, 0.15, 0.4, 0.7, 0.85, 0.2])
    survival, exits = rank(tree, scores, 1, (), limit=2)
    assert exits[0].row == 4
    result = branch_tails(policy, 3, tree, survival, [(exits[0], [[0.9, 0.1, 7, 8]])], (), [])
    assert result.tokens == [9, 4, 6, 7]
    assert result.parents == [-1, 0, 1, 2]
    with pytest.raises(ValueError, match="rescore_nodes"):
        DFlexRepairConfig(rescore_nodes=8).validate_budget(15, 31)


def test_missing_edges_are_not_renormalized_and_leaves_compete():
    tree = chain(1, [2, 3], ())
    tree.append(0, 4)
    scores = Scores(
        [[(2, 0.6), (4, 0.3), (5, 0.1)], [(3, 0.8)], [(5, 0.9)], [(9, 1.0)]],
        [1.0, 0.6, 0.8, 0.3],
    )
    _, exits = rank(tree, scores, 2, {9})
    assert exits == [Exit(2, 5, 0.6 * 0.8 * 0.9), Exit(0, 5, 0.1)]
    assert committed_exit(tree, [2, 3, 5]) == (2, 5)
    assert committed_exit(tree, [5]) == (0, 5)
    assert committed_exit(tree, [4, 5]) == (3, 5)
    with pytest.raises(RuntimeError, match="before the bonus"):
        committed_exit(tree, [2, 4, 5])


@pytest.mark.parametrize(
    "tokens,parents",
    [([1, 2], [-1, 1]), ([1, 2, 2], [-1, 0, 0]), ([1, 9], [-1, 0]), ([1], [])],
)
def test_wire_data_cannot_reorder_or_duplicate_tree_rows(tokens, parents):
    with pytest.raises(ValueError):
        unpack_tree(tokens, parents, 2, 9)


@pytest.mark.parametrize(
    "allocation,expected",
    [("uniform", [0, 1]), ("weighted", [0, 0]), ("joint", [1, 0])],
)
def test_shared_repair_budget(allocation, expected):
    policy = DFlexRepairConfig(
        allocation=allocation, repairs=2, branches=2, marginal=(1.0, 0.30)
    )
    futures = [Exit(0, 5, 0.8), Exit(0, 6, 0.2)]
    forks = [[Exit(0, 7, 0.1), Exit(1, 8, 0.05)], [Exit(0, 9, 0.7)]]
    assert [i for i, _ in allocate(policy, futures, forks)] == expected


def test_reserved_repairs_share_remaining_slots_by_joint_mass():
    policy = DFlexRepairConfig(
        futures=2, branches=3, repairs=3, reserve_repairs=True, allocation="joint"
    )
    first = [Exit(0, 7, 0.4), Exit(1, 8, 0.3), Exit(2, 9, 0.2)]
    second = [Exit(0, 10, 0.05)]
    futures = [Exit(0, 5, 0.9), Exit(0, 6, 0.1)]
    assert allocate(policy, futures, [first, second]) == [
        (0, first[0]), (1, second[0]), (0, first[1])
    ]
    assert allocate(policy, futures, [first, []]) == [(0, f) for f in first]


def test_spines_share_a_total_budget_by_ranked_mass():
    exits = [Exit(0, i, p) for i, p in enumerate((0.42, 0.28, 0.21, 0.09))]
    assert spine_widths(exits, 28, 15) == [12, 8, 6, 2]
    assert spine_widths(exits[:1], 28, 15) == [15]
    assert spine_widths([Exit(0, i, 0.5) for i in range(2)], 5, 4) == [3, 2]


@pytest.mark.parametrize(
    "allocation,expected",
    [("harmonic", [15, 5, 3, 4]), ("calibrated", [13, 6, 2, 6])],
)
def test_compact_tail_minima_and_spare_row_priority(allocation, expected):
    futures = [Exit(0, 1, 0.65), Exit(0, 2, 0.25)]
    jobs = [
        (0, Exit(3, 8, 0.65)),
        (1, Exit(2, 6, 0.4)),
        (0, Exit(4, 5, 0.1)),
    ]
    extra = [Exit(2, 99, 0.08)]
    policy = DFlexRepairConfig(
        futures=2,
        repairs=4,
        tail_futures=1,
        reserve_repairs=True,
        tail_min=3,
        tail=15,
        tail_budget=10,
        tail_allocation=allocation,
    )
    policy.validate_budget(15, 27)
    assert tail_widths(policy, futures, jobs, extra) == [3, 3, 1, 3]
    policy.tail_budget = 27
    assert tail_widths(policy, futures, jobs, extra) == expected
    assert tail_widths(policy, futures, jobs[:1], []) == [15]


def test_harmonic_tails_match_spines_for_equal_minima_and_joint_masses():
    policy = DFlexRepairConfig(
        futures=2,
        repairs=3,
        tail_futures=1,
        reserve_repairs=True,
        tail=6,
        tail_budget=11,
        tail_allocation="harmonic",
    )
    policy.validate_budget(15, 27)
    futures = [Exit(0, 1, 0.5), Exit(0, 2, 0.25)]
    jobs = [(0, Exit(1, 3, 0.5)), (1, Exit(2, 4, 0.5))]
    backup = Exit(0, 5, 0.125)
    # The last row breaks a tie between the second repair and the backup.
    joint = [Exit(1, 3, 0.25), Exit(2, 4, 0.125), backup]
    widths = tail_widths(policy, futures, jobs, [backup])
    assert widths == spine_widths(joint, 11, 6) == [6, 3, 2]


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(spine_budget=2), "spine_budget"),
        (dict(spine_budget=46), "spine_budget"),
        (dict(spine_budget=28, spine_width=10), "spine_budget"),
        (dict(spine_budget=28, fresh_repairs=1), "spine_budget"),
        (dict(lazy_repair_trees=True), "lazy_tail_trees"),
        (dict(tail_allocation="harmonic"), "reserve_repairs"),
        (
            dict(
                tail_allocation="harmonic",
                reserve_repairs=True,
                tail_budget=20,
                draft_vocab_limit=4096,
            ),
            "full unmodified",
        ),
        (dict(tail_allocation="calibrated"), "reserve_repairs"),
        (
            dict(
                tail_allocation="calibrated",
                reserve_repairs=True,
                tail_budget=20,
                draft_vocab_limit=4096,
            ),
            "full unmodified",
        ),
    ],
)
def test_compact_refill_constraints(options, reason):
    with pytest.raises(ValueError, match=reason):
        DFlexRepairConfig(**options).validate_budget(15, 27)


def test_tail_widths_discount_by_depth_and_leave_excess_padding():
    policy = DFlexRepairConfig(
        futures=1, repairs=3, tail_futures=2, tail=4, tail_budget=10,
        tail_min=2, tail_weight=2, tail_decay=0.5,
    )
    policy.validate_budget(5, 9)
    leaders = [Exit(0, 2, 0.8)]
    jobs = [(0, Exit(0, 3, 0.2))]
    extra = [Exit(0, 4, 0.12), Exit(0, 5, 0.01)]
    assert tail_widths(policy, leaders, jobs, extra) == [4, 4, 2]
    assert tail_widths(policy, leaders, jobs, []) == [4]
    assert tail_widths(policy, leaders, [], extra) == [4, 4]


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(spine_width=16), "spine_width"),
        (dict(reserve_repairs=True, tail_futures=5), "reserve_repairs"),
        (dict(lazy_tail_trees=True), "lazy_tail_trees"),
        (dict(tail_min=5, tail_futures=2, tail_budget=25), "tail_budget"),
        (dict(tail_budget=61), "tail_budget"),
        (dict(tail_weight=1.8), "tail_budget"),
        (dict(exit_mass=0.92, tail_futures=1, min_exits=5), "min_exits"),
    ],
)
def test_invalid_successor_budgets(options, reason):
    with pytest.raises(ValueError, match=reason):
        DFlexRepairConfig(**options).validate_budget(15, 31)


class Example:
    width = 5

    def score(self, trees, count, prior=None, prefixes=None):
        (tree,) = trees
        if prior is None:
            assert tree.tokens == list("@GJK")
            return [Scores([[], [("H", 0.3)], [], []], [1, 0.9, 0.4, 0.2])], pack(
                trees, 10
            )
        assert tree.tokens == list("HABCDE")
        assert prefixes == [[0, 1]]
        scores = Scores(
            [[], [], [("X", 0.35)], [], [], []], [1, 0.9, 0.9, 0.27, 0.4, 0.3]
        )
        return [scores], pack(trees, 6, len(prior.tokens), prefixes)

    def refill(self, bank, paths, tokens, width):
        if tokens == ["H"]:
            assert paths == [[0, 1]] and width == 5
            return [list("ABCDE")]
        assert paths == [[0, 1, 10, 11, 12]] and tokens == ["X"] and width == 3
        return [list("PQZ")]


@pytest.mark.parametrize(
    "late,expired,expected",
    [
        ("wait", [], "HABCDEXPQ"),
        ("chain", [True], "HABCDE"),
        ("chain", [False, True], "HABCDE"),
        ("chain", [False, False], "HABCDEXPQ"),
    ],
)
def test_two_passes_and_repaired_continuations(late, expired, expected):
    policy = DFlexRepairConfig(
        futures=1, repairs=1, branches=1, tail=3, ar_limit=32, allocation="joint",
        protect=5, decay=0.8, late=late,
    )
    result = successors(
        Example(), policy, chain("@", "GJK", ()), {"Z"}, iter(expired).__next__, 8
    )
    tree = result[1, "H"]
    assert tree.tokens == list(expected)
    if "X" in expected:
        assert tree.accept(list("ABX---PQR"), 9) == [0, 1, 2, 6, 7, 8]


def test_masks_exclude_siblings_other_futures_and_padding():
    tree = unpack_tree([1, 2, 3], [-1, 0, 0], 2, 4)
    packed = pack([tree, tree], 7, 3, [[0, 1], [0, 2]])
    assert packed.visible[2] == [0, 1, 3, 5]
    assert packed.visible[5] == [0, 2, 6, 8]
    assert packed.visible[6] == [9]
    assert packed.depths == [2, 3, 3, 2, 3, 3, 0]


@pytest.mark.parametrize("topk", [1, 2])
def test_fourth_pass_can_cover_another_exit_with_only_primary_history(topk):
    class ExtraExit(Example):
        def score(self, trees, count, prior=None, prefixes=None):
            scores, bank = super().score(trees, count, prior, prefixes)
            if prior is None:
                assert count == 2
                scores[0].top[2].append(("H", 0.2))
            else:
                scores[0].top[1].append(("Y", 0.1))
            return scores, bank

        def refill(self, bank, paths, tokens, width):
            if not bank.previous:
                return super().refill(bank, paths, tokens, width)
            # The lower-ranked exit shares its token with the first
            # future but has a different parent and no secondary rows.
            assert paths == [[0, 1, 10, 11, 12], [0, 1, 2]]
            assert tokens == ["X", "H"] and width == 3
            if topk == 1:
                return [[4, 5, 6], [7, 8, 9]]
            return [[[0.9, 0.1, t, 12] for t in row] for row in ([4, 5, 6], [7, 8, 9])]

    policy = DFlexRepairConfig(
        futures=1, repairs=2, branches=2, tail=3, tail_topk=topk, tail_futures=1
    )
    policy.validate_budget(5, 9)
    result = successors(ExtraExit(), policy, chain("@", "GJK", ()), {9}, lambda: False, 9)
    assert set(result) == {(1, "H"), (2, "H")}
    assert "X" in result[1, "H"].tokens and "Y" not in result[1, "H"].tokens
    assert result[2, "H"].tokens[:3] == ["H", 7, 8]
    assert 9 not in result[2, "H"].tokens
    assert len(result[2, "H"].tokens) <= 10


def test_extra_exits_require_refill_capacity():
    with pytest.raises(ValueError, match="tail_futures"):
        DFlexRepairConfig(tail_futures=6).validate_budget(15, 31)
    with pytest.raises(ValueError, match="tail_futures"):
        DFlexRepairConfig(tail_futures=1, tail=0).validate_budget(15, 31)


@pytest.mark.parametrize("stops", [(), (19,)])
def test_leader_and_extra_exit_share_rows_without_sharing_history(stops):
    class Forecast:
        width = 5

        def score(self, trees, count, prior=None, prefixes=None):
            (tree,) = trees
            if prior is None:
                choices = [(11, 0.8), (12, 0.12), (13, 0.05), (14, 0.03)]
                return [Scores([choices], [1])], pack(trees, 10)
            assert tree.parents == [-1, 0, 1, 0]
            scores = Scores([[(20, 0.1)], [], [], []], [1, 0.7, 0.7, 0.2])
            return [scores], pack(trees, 4, len(prior.tokens), prefixes)

        def refill(self, bank, paths, tokens, width):
            if not bank.previous:
                assert tokens == [11] and width == 2
                return [[[0.7, 0.2, 7, 8], [0.7, 0.2, 9, 10]]]
            assert tokens == [20, 12] and paths == [[0, 10], [0]]
            assert width == [3, 5]
            return [[[0.8, 0.2, 18, 19]] * n for n in width]

    policy = DFlexRepairConfig(
        futures=1, repairs=4, branches=4, tail_futures=3, tail=5,
        tail_min=2, tail_weight=1.8, tail_budget=8, tail_topk=2,
        exit_mass=0.75, min_exits=2, spine_topk=2, spine_width=2,
        rescore_nodes=3, lazy_tail_trees=True, early_score=True,
        overlap_lookup=True, overlap_commit=True, overlap_features=True, fresh_topk=4,
    )
    policy.validate_budget(5, 9)
    args = Forecast(), policy, chain(1, [], ()), stops, lambda: False, 9
    eager = successors(*args)
    result = successors(*args, defer_tails=True)
    assert set(result) == {(0, 11), (0, 12)}
    assert 20 in result[0, 11].tokens
    tail = result[0, 12]
    if stops:
        assert 19 not in tail.tokens
    else:
        assert isinstance(tail, DeferredTail)
        tail = tail.expand()
    assert tail.tokens == eager[0, 12].tokens
    assert tail.parents == eager[0, 12].parents


@pytest.mark.parametrize("allocation", ["harmonic", "calibrated"])
def test_compact_lookup_defers_leaders_and_backups_with_stops(allocation):
    class Forecast:
        width = 5

        def score(self, trees, count, prior=None, prefixes=None):
            if prior is None:
                return [Scores([[(11, 0.8), (12, 0.2)]], [1])], pack(trees, 10)
            assert trees[0].tokens == [11, 7]
            scores = Scores([[(20, 0.1)], []], [1, 0.7])
            return [scores], pack(trees, 4, len(prior.tokens), prefixes)

        def refill(self, bank, paths, tokens, width):
            if not bank.previous:
                assert width == [3]
                return [[7, 19, 8]]
            assert tokens == [20, 12] and paths == [[0, 10], [0]]
            return [[[0.8, 0.2, 18, 19]] * n for n in width]

    policy = DFlexRepairConfig(
        futures=1, repairs=2, branches=2, tail_futures=1, tail=5,
        tail_budget=8, tail_min=2, tail_topk=2, reserve_repairs=True,
        tail_allocation=allocation, spine_budget=3, lazy_tail_trees=True,
        lazy_repair_trees=True, early_score=True, overlap_lookup=True,
        overlap_commit=True, overlap_features=True, fresh_topk=4,
    )
    policy.validate_budget(5, 9)
    stops = {19}
    args = Forecast(), policy, chain(1, [], ()), stops, lambda: False, 9
    eager = successors(*args)
    lazy = successors(*args, defer_tails=True)
    assert isinstance(lazy[0, 11], DeferredCorrection)
    assert isinstance(lazy[0, 12], DeferredTail)
    stops.clear()
    for key, pending in lazy.items():
        tree = pending.expand()
        assert 19 not in tree.tokens
        assert tree.tokens == eager[key].tokens
        assert tree.parents == eager[key].parents


@pytest.mark.parametrize("stops,expected", [((), 1), ({"Z"}, 0)])
def test_linked_middle_passes_preserve_repairs(stops, expected):
    class Linked(Example):
        calls = 0

        def refill_and_score(self, bank, prefixes, tokens):
            self.calls += 1
            drafts = self.refill(bank, prefixes, tokens, self.width)
            spines = [chain(tokens[0], drafts[0], ())]
            return drafts, *self.score(spines, 1, bank, prefixes)

    policy = DFlexRepairConfig(futures=1, repairs=1, branches=1, tail=3)
    args = (policy, chain("@", "GJK", ()), stops, lambda: False, 9)
    linked = Linked()
    got = successors(linked, *args)[1, "H"]
    baseline = successors(Example(), *args)[1, "H"]
    assert linked.calls == expected
    assert (got.tokens, got.parents) == (baseline.tokens, baseline.parents)


def test_fresh_uses_only_verified_history_and_keeps_the_repair_budget():
    policy = DFlexRepairConfig(fresh_repairs=1, tail=2)
    tree = repair_fresh(Example(), policy, chain("@", "GJK", ()), (), 6)
    assert tree.tokens == list("@GJKHAB")
    assert tree.path(6) == [0, 1, 4, 5, 6]
    tree = repair_fresh(Example(), policy, chain("@", "GJK", ()), (), 2)
    assert len(tree.tokens) == 3


def test_tips_skip_duplicate_edges_and_preserve_completed_tails():
    spine = chain(0, [1, 2], ())
    fork = Exit(0, 3, 0.3)
    alts = [fork, Exit(1, 4, 0.1), Exit(2, 5, 0.05)]
    policy = DFlexRepairConfig(tips=2, tail=1)
    tree = prune(policy, 5, spine, [1.0, 0.6, 0.2], [(fork, [6])], (), alts)
    assert tree.tokens == [0, 1, 2, 3, 6, 4]
    assert tree.parents == [-1, 0, 1, 0, 3, 1]


def test_supplemental_repair_budget_is_bounded():
    with pytest.raises(ValueError, match="graph_sampler"):
        DFlexRepairConfig(graph_sampler=True, fused_inputs=True).validate_budget(15, 31)
    with pytest.raises(ValueError, match="fresh repairs"):
        DFlexRepairConfig(fresh_repairs=4).validate_budget(15, 31)
    with pytest.raises(ValueError, match="tips"):
        DFlexRepairConfig(tips=32).validate_budget(15, 31)
