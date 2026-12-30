# SPDX-License-Identifier: Apache-2.0
"""Scheduling-independent policy for one round of greedy DFlex repair trees."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import exp, isfinite, log
from typing import NamedTuple

from .dflex_tree import TokenTree


class Exit(NamedTuple):
    row: int
    token: int
    mass: float


class Scores(NamedTuple):
    top: list[list[tuple[int, float]]]
    edge: list[float]


class RequestHistory:
    """Index completed text only. A predicted path can query but never update it."""

    def __init__(self, prompt, minimum):
        self.minimum = minimum
        self.tokens = []
        self.following = {}
        self.extend(prompt)

    def extend(self, tokens):
        history = self.tokens
        for token in tokens:
            if len(history) >= self.minimum:
                self.following[tuple(history[-self.minimum :])] = len(history)
            history.append(token)

    def graft(self, tree, position, capacity, budget, stops):
        """Graft the longest matching missing edge, preserving packed ancestors."""
        history = self.tokens
        if len(history) != position + 1 or not history or history[-1] != tree.tokens[0]:
            return tree
        best = self.minimum - 1
        paths = []
        match = None
        prefix = tuple(history[-17:-1])
        for i, parent in enumerate(tree.parents):
            path = (prefix if i == 0 else paths[parent])[-15:] + (tree.tokens[i],)
            paths.append(path)
            next_pos = self.following.get(path[-self.minimum :])
            if next_pos is None or i >= capacity:
                continue
            token = history[next_pos]
            if token in tree.children[i] or token in stops:
                continue
            length = self.minimum
            while length < min(next_pos, len(path)) and path[-length - 1] == history[next_pos - length - 1]:
                length += 1
            if length > best:
                best = length
                match = i, next_pos
        if match is None:
            return tree
        parent, start = match
        tail = []
        for token in history[start : start + min(budget, capacity - parent)]:
            if token in stops:
                break
            tail.append(token)
        # Packed order puts parents before children. Keep the attachment
        # row even when the original tree already filled the entire budget.
        keep = capacity + 1 - len(tail)
        result = TokenTree(tree.tokens[0])
        for i in range(1, min(len(tree.tokens), keep)):
            result.append(tree.parents[i], tree.tokens[i])
        for token in tail:
            parent = result.append(parent, token)
        return result


def unpack_tree(tokens, parents, capacity, vocab_size):
    """Validate the parent-before-child wire format before using it for KV."""
    if not 1 <= len(tokens) == len(parents) <= capacity + 1 or parents[0] != -1:
        raise ValueError("Invalid DFlex tree size or root")
    if any(type(t) is not int or not 0 <= t < vocab_size for t in tokens):
        raise ValueError("Invalid DFlex tree token")
    tree = TokenTree(tokens[0])
    for i in range(1, len(tokens)):
        parent = parents[i]
        if type(parent) is not int or not 0 <= parent < i:
            raise ValueError("Invalid DFlex tree parent")
        if tree.append(parent, tokens[i]) != i:
            raise ValueError("Duplicate DFlex tree edge")
    return tree


def chain(anchor, tokens, stops):
    tree = TokenTree(anchor)
    for token in tokens:
        if token in stops:
            break
        tree.append(len(tree.tokens) - 1, token)
    return tree


def parallel_tree(anchor, rows, capacity, stops, protect=0):
    """Allocate nodes by marginal path probability from one parallel forward.

    Each row holds top-k probabilities followed by token ids. A sibling
    inherits its own path mass, but shares later marginal distributions.
    Only the target decides whether any such continuation is correct.
    Pack the greedy prefix first to keep the common KV path in place.
    """
    choices = []
    for row in rows:
        k = len(row) // 2
        # Underflowed probabilities sort last. Keeping these valid edges
        # gives a predictable node count for a deferred, stop-free schedule.
        choices.append(
            [(int(t), p) for p, t in zip(row[:k], row[k:], strict=True) if t not in stops]
        )
    tree = TokenTree(anchor)
    heap = []
    masses = [1.0]

    # Each parent offers its strongest outstanding child. A weaker
    # sibling cannot become eligible before that child.
    def offer(parent, rank):
        depth = tree.depths[parent]
        if depth < len(choices) and rank < len(choices[depth]):
            token, p = choices[depth][rank]
            heappush(heap, (-masses[parent] * p, parent, rank, token))

    offer(0, 0)
    while heap and len(tree.tokens) <= capacity:
        neg, parent, index, token = heappop(heap)
        child = tree.append(parent, token)
        masses.append(-neg)
        offer(parent, index + 1)
        offer(child, 0)

    # Reserve a minimum spine, then fill remaining rows in priority order.
    packed = TokenTree(anchor)
    tip = 0
    greedy = True
    for depth, options in enumerate(choices):
        if not options or len(packed.tokens) > capacity:
            break
        token = options[0][0]
        greedy = greedy and token in tree.children[tip]
        if depth >= protect and not greedy:
            break
        if greedy:
            tip = tree.children[tip][token]
        packed.append(len(packed.tokens) - 1, token)
    dest = [0]
    for i in range(1, len(tree.tokens)):
        if len(packed.tokens) > capacity:
            break
        dest.append(packed.append(dest[tree.parents[i]], tree.tokens[i]))
    return packed


def committed_exit(tree, emitted):
    """Resolve a verified path, including the final unmatched target token."""
    row = 0
    for token in emitted[:-1]:
        child = tree.children[row].get(token)
        if child is None:
            raise RuntimeError("DFlex sampler left the scheduled tree before the bonus")
        row = child
    if emitted[-1] in tree.children[row]:
        raise RuntimeError("DFlex sampler stopped before an available child")
    return row, emitted[-1]


class DeferredTail(NamedTuple):
    """Host predictions owned by the worker until an exact lookup."""

    anchor: int
    rows: list[list[float]]
    capacity: int
    protect: int
    stops: tuple[int, ...] = ()

    def expand(self) -> TokenTree:
        return parallel_tree(
            self.anchor, self.rows, self.capacity, self.stops, self.protect
        )


class DeferredCorrection(NamedTuple):
    """A scored leader and its conditional repairs, local to the draft worker."""

    policy: object
    capacity: int
    spine: TokenTree
    survival: list[float]
    branches: list[tuple[Exit, list[list[float]]]]
    stops: tuple[int, ...]
    alternatives: list[Exit]

    def expand(self) -> TokenTree:
        return branch_tails(*self)


def rank(tree, scores, count, stops, *, limit=None):
    """Rank absent edges globally using full-softmax mass, including leaf exits."""
    survival = [1.0]
    exits = []
    for i, parent in enumerate(tree.parents):
        if i:
            survival.append(survival[parent] * scores.edge[i])
        if limit is not None and tree.depths[i] >= limit:
            continue
        for token, probability in scores.top[i]:
            if token in tree.children[i] or token in stops:
                continue
            mass = survival[i] * probability
            if not isfinite(mass) or not 0 <= mass <= 1:
                raise ValueError("Invalid DFlex AR probability")
            if mass:
                # Only the best few missing edges from the entire tree
                # can be selected. Keep a sorted frontier of that size.
                if len(exits) == count and (not count or mass < -exits[-1][0]):
                    continue
                exits.append((-mass, i, token))
                exits.sort()
                if len(exits) > count:
                    exits.pop()
    return survival, [Exit(i, token, -neg) for neg, i, token in exits]


def allocate(policy, futures, alternatives):
    """Share one budget across all futures with a per-future cap."""
    reserved = []
    pool = []
    weights = policy.marginal
    for i, (future, forks) in enumerate(zip(futures, alternatives, strict=True)):
        for j, fork in enumerate(forks[: policy.branches]):
            if policy.reserve_repairs and j == 0:
                reserved.append((i, fork))
                continue
            if policy.allocation == "weighted":
                weight = (
                    weights[j]
                    if j < len(weights)
                    else weights[-1] * 0.5 ** (j + 1 - len(weights))
                )
                score = future.mass * weight
            elif policy.allocation == "joint":
                score = future.mass * fork.mass
            else:
                score = 0.0
            pool.append((-score, j, i, fork))
    remaining = policy.repairs - len(reserved)
    return reserved + [(i, fork) for _, _, i, fork in sorted(pool)[:remaining]]


def _harmonic_widths(
    masses: list[float], widths: list[int], budget: int, cap: int
) -> list[int]:
    """Extend the reserved widths by mass / next depth, breaking ties in pack order."""
    queue = [
        (-mass / (n + 1), i)
        for i, (mass, n) in enumerate(zip(masses, widths, strict=True))
        if n < cap
    ]
    heapify(queue)
    for _ in range(budget - sum(widths)):
        if not queue:
            break
        _, i = heappop(queue)
        widths[i] += 1
        if widths[i] < cap:
            heappush(queue, (-masses[i] / (widths[i] + 1), i))
    return widths


def spine_widths(futures: list[Exit], budget: int, cap: int) -> list[int]:
    """Reserve one row per ranked exit before extending the provisional chains."""
    return _harmonic_widths([f.mass for f in futures], [1] * len(futures), budget, cap)


# Binomial fits on 1,359 Run A development visits. Features are intercept,
# log exit mass, log conditional mass, fork row and the backup indicator.
_FORK_USE = (
    0.05222444160865242, 1.0253627468110513, 1.0750824925729119,
    0.059556712726030414, 0.09653905985103238,
)
_CONTINUATION = (
    1.6072259508015463, -0.12170845582608233, 0.5460053318053555,
    0.031952848737493614, -0.4351553512374656,
)


def _tail_value(future: Exit, fork: Exit | None) -> tuple[float, float]:
    # rank() excludes zero-mass exits. A backup starts at the primary exit.
    log_p = log(future.mass)
    log_q = log(fork.mass) if fork is not None else 0.0
    row = fork.row if fork is not None else 0

    def probability(weights):
        bias, primary, conditional, depth, backup = weights
        z = bias + log_p * primary + log_q * conditional + row * depth
        if fork is None:
            z += backup
        try:
            return 1.0 / (1.0 + exp(-z))
        except OverflowError:
            return 0.0

    return probability(_FORK_USE), probability(_CONTINUATION)


def _calibrated_widths(policy, futures, jobs, extra, widths):
    values = [_tail_value(futures[i], fork) for i, fork in jobs]
    values.extend(_tail_value(f, None) for f in extra)

    # A token at depth d is useful only if the fork is taken and survives d steps.
    queue = [
        (-use * survival ** (n + 1), i)
        for i, ((use, survival), n) in enumerate(zip(values, widths, strict=True))
        if n < policy.tail
    ]
    heapify(queue)
    for _ in range(policy.tail_budget - sum(widths)):
        if not queue:
            break
        value, i = heappop(queue)
        widths[i] += 1
        if widths[i] < policy.tail:
            heappush(queue, (value * values[i][1], i))
    return widths


def tail_widths(policy, futures, jobs, extra):
    """Allocate spare rows in packed refill order."""
    if policy.tail_budget is None:
        return policy.tail
    if policy.tail_allocation == "discounted":
        widths = [policy.repair_min] * len(jobs)
    else:
        # Reserve a standalone continuation for the first repair per leader.
        covered = set()
        widths = []
        for i, _ in jobs:
            widths.append(1 if i in covered else policy.repair_min)
            covered.add(i)
    widths.extend([policy.tail_min] * len(extra))
    if policy.tail_allocation == "calibrated":
        return _calibrated_widths(policy, futures, jobs, extra, widths)
    masses = [futures[i].mass * fork.mass for i, fork in jobs]
    if policy.tail_allocation == "harmonic":
        masses.extend(f.mass for f in extra)
        return _harmonic_widths(masses, widths, policy.tail_budget, policy.tail)
    masses.extend(f.mass * policy.tail_weight for f in extra)
    queue = [
        (-mass * policy.tail_decay**width, i)
        for i, (mass, width) in enumerate(zip(masses, widths, strict=True))
        if width < policy.tail
    ]
    heapify(queue)
    for _ in range(policy.tail_budget - sum(widths)):
        if not queue:
            break  # Fewer available exits. Leave the unused graph rows padded.
        cost, i = heappop(queue)
        widths[i] += 1
        if widths[i] < policy.tail:
            heappush(queue, (cost * policy.tail_decay, i))
    return widths


def prune(policy, capacity, spine, survival, branches, stops, alternatives=()):
    """Keep highest-scoring nodes, breaking ties in favor of ancestors."""
    pool = [
        (-(1.0 if i <= policy.protect else survival[i]), 0, i)
        for i in range(1, len(spine.tokens))
    ]
    streams = []
    for r, (fork, tail) in enumerate(branches, 1):
        tokens = [fork.token]
        for token in tail[: policy.tail]:
            if token in stops:
                break
            tokens.append(token)
        streams.append(tokens)
        for j in range(len(tokens)):
            pool.append((-fork.mass * policy.decay**j, r, j))

    # Edge probabilities and the discount are <= 1. Every retained child
    # therefore brings all its ancestors with it, even in a tie.
    lengths = [0] * (len(streams) + 1)
    for _, stream, _ in sorted(pool)[:capacity]:
        lengths[stream] += 1
    result = chain(spine.tokens[0], spine.tokens[1 : 1 + lengths[0]], stops)
    for (fork, _), tokens, n in zip(branches, streams, lengths[1:], strict=True):
        if n and fork.row > lengths[0]:
            raise RuntimeError("DFlex pruning lost a repair ancestor")
        parent = fork.row
        for token in tokens[:n]:
            parent = result.append(parent, token)
    # The retained spine is stored first. Never attach an exit to a repaired
    # row with the same numerical index as a discarded spine position.
    remaining = min(policy.tips, capacity + 1 - len(result.tokens))
    for alt in alternatives:
        if not remaining:
            break
        if alt.row <= lengths[0] and alt.token not in result.children[alt.row]:
            result.append(alt.row, alt.token)
            remaining -= 1
    return result


def repair_fresh(engine, policy, spine, stops, capacity):
    """Score a fresh block, then reuse the primary refill pass for its forks."""
    count = policy.fresh_repairs + policy.tips
    (scores,), bank = engine.score([spine], count)
    survival, exits = rank(spine, scores, count, stops, limit=policy.ar_limit)
    jobs = exits[: policy.fresh_repairs]
    if not jobs:
        return spine
    tails = [[] for _ in jobs]
    if policy.tail:
        tails = engine.refill(
            bank, [spine.path(f.row) for f in jobs], [f.token for f in jobs], engine.width
        )
    return prune(policy, capacity, spine, survival, list(zip(jobs, tails, strict=True)), stops, exits)


def branch_tails(policy, capacity, spine, survival, branches, stops, alternatives):
    """Let all AR corrections compete for nodes, including inside each refill.

    The trunk and corrections have AR path probabilities. A child below a
    correction inherits its parent's mass times its own refill probability.
    A new fork can therefore displace a weak continuation at any depth.
    """
    pool = [
        (-(1.0 if i <= policy.protect else p), 0, i, 0, token)
        for i, (p, token) in enumerate(zip(survival, spine.tokens, strict=True))
        if i
    ]
    jobs = list(branches)
    used = {(fork.row, fork.token) for fork, _ in jobs}
    for fork in alternatives:
        if len(jobs) >= len(branches) + policy.tips:
            break
        if (fork.row, fork.token) not in used:
            jobs.append((fork, ()))
    # The first candidate of each stream is the correction itself.
    for stream, (fork, _) in enumerate(jobs, 1):
        pool.append((-fork.mass, stream, 0, -1, fork.token))
    heapify(pool)
    chosen = [[] for _ in jobs]
    retained = set()
    for _ in range(capacity):
        if not pool:
            break
        neg, stream, depth, parent, token = heappop(pool)
        if not stream:
            retained.add(depth)
            continue
        nodes = chosen[stream - 1]
        index = len(nodes)
        nodes.append((parent, token))
        rows = jobs[stream - 1][1]
        if depth >= len(rows):
            continue
        row = rows[depth]
        k = len(row) // 2
        for j in range(k):
            t = int(row[j + k])
            if t not in stops and row[j] > 0:
                heappush(pool, (neg * row[j], stream, depth + 1, index, t))
    # A marginal tree can lose a whole subtree when AR scores its actual
    # prefixes. Rebuild in the original order and map surviving parent IDs.
    result = TokenTree(spine.tokens[0])
    remap = {0: 0}
    for row in sorted(retained):
        remap[row] = result.append(remap[spine.parents[row]], spine.tokens[row])
    for (fork, _), nodes in zip(jobs, chosen, strict=True):
        if nodes and fork.row not in remap:
            raise RuntimeError("DFlex branching tail lost its ancestor")
        start = len(result.tokens)
        for parent, token in nodes:
            result.append(remap[fork.row] if parent < 0 else start + parent, token)
    return result


@dataclass
class Forest:
    """Rows attend to a path in a previous bank and their local ancestors."""

    tokens: list[int]
    depths: list[int]
    visible: list[list[int]]
    parents: list[int]
    starts: list[int]
    previous: int


def pack(trees, size, previous=0, histories=None):
    tokens, depths, visible, parents, starts = [], [], [], [], []
    if histories is None:
        histories = [[] for _ in trees]
    for tree, history in zip(trees, histories, strict=True):
        if any(not 0 <= j < previous for j in history):
            raise ValueError("Invalid DFlex private history")
        start = len(tokens)
        starts.append(start)
        tokens.extend(tree.tokens)
        for i, parent in enumerate(tree.parents):
            depths.append(len(history) + tree.depths[i])
            visible.append([*history, *(previous + start + j for j in tree.path(i))])
            parents.append(start + max(0, parent))
    if len(tokens) > size:
        raise ValueError("Packed DFlex row budget exceeded")
    for i in range(len(tokens), size):
        tokens.append(0)
        depths.append(0)
        visible.append([previous + i])
        parents.append(i)
    return Forest(tokens, depths, visible, parents, starts, previous)


def successors(engine, policy, current, stops, expired, capacity, *, defer_tails=False):
    """Prepare the next trees. The target result is never a scoring input."""
    count = policy.futures + policy.tail_futures
    scores, primary = engine.score([current], count)
    _, ranked = rank(current, scores[0], count, stops)
    futures = ranked[: policy.futures]
    extra = ranked[policy.futures :]
    if not futures:
        return {}
    paths = [current.path(f.row) for f in futures]
    anchors = [f.token for f in futures]
    widths = None
    if policy.spine_budget is not None:
        widths = spine_widths(futures, policy.spine_budget, engine.width)
    combined = getattr(engine, "refill_and_score", None)
    scored = None
    if (
        combined is not None
        and policy.repairs
        and (not policy.rescore_nodes or getattr(engine, "tree_handoff", False))
        and (not stops or widths is not None or getattr(engine, "tree_handoff", False))
        and policy.late == "wait"
        and all(len(path) < policy.ar_limit for path in paths)
    ):
        # The next AR layout is already known. The backend can pass draft
        # tokens straight into the next forward without a host round trip.
        if widths is not None:
            scored = combined(primary, paths, anchors, stops, widths=widths)
        elif stops:
            scored = combined(primary, paths, anchors, stops)
        else:
            scored = combined(primary, paths, anchors)
    if scored is None:
        width = widths or policy.spine_width or engine.width
        tokens = engine.refill(primary, paths, anchors, width)
    else:
        tokens, scores, secondary = scored
    keys = [(f.row, f.token) for f in futures]
    if scored is not None and policy.rescore_nodes:
        # The device already chose the edges and causally scored their
        # exact paths. Preserve its row order for the refill history.
        spines = tokens
    elif policy.spine_topk > 1:
        spines = [
            parallel_tree(f.token, row, policy.rescore_nodes or capacity, stops, policy.protect)
            for f, row in zip(futures, tokens, strict=True)
        ]
    else:
        spines = [chain(f.token, row, stops) for f, row in zip(futures, tokens, strict=True)]
    result = dict(zip(keys, spines, strict=True))
    if policy.rescore_nodes > capacity:
        # Ineligible rows still need a valid, bounded fallback.
        result = {
            key: parallel_tree(key[1], row, capacity, stops, policy.protect)
            for key, row in zip(keys, tokens, strict=True)
        }
    if not policy.repairs or (policy.late == "chain" and expired()):
        return result

    eligible = [i for i, path in enumerate(paths) if len(path) < policy.ar_limit]
    if not eligible:
        return result
    selected = [spines[i] for i in eligible]
    histories = [paths[i] for i in eligible]
    count = policy.branches + policy.tips
    if scored is None:
        scores, secondary = engine.score(selected, count, primary, histories)
    alternatives, survival = [], []
    for spine, score, path in zip(selected, scores, histories, strict=True):
        alive, exits = rank(
            spine, score, count, stops, limit=policy.ar_limit - len(path)
        )
        survival.append(alive)
        alternatives.append(exits)
    leaders = [futures[i] for i in eligible]
    jobs = allocate(policy, leaders, alternatives)
    if (not jobs and not extra) or (policy.late == "chain" and expired()):
        return result
    # The final pass sees both projected banks. A lower-ranked primary
    # exit needs only its own ancestors in the first bank. This lets it
    # share the refill batch without allocating a second-pass spine.
    jobs = jobs[: policy.repairs - len(extra)]
    if policy.exit_mass is not None:
        # Reuse the freed rows for depth, keeping the same conditional repairs.
        mass = sum(f.mass for f in futures)
        for i, future in enumerate(extra):
            if len(futures) + i >= policy.min_exits and mass >= policy.exit_mass:
                extra = extra[:i]
                break
            mass += future.mass
    tails = [[] for _ in jobs]
    if policy.tail and (jobs or extra):
        prefixes = [
            secondary.visible[secondary.starts[i] + fork.row] for i, fork in jobs
        ]
        prefixes.extend(current.path(f.row) for f in extra)
        anchors = [fork.token for _, fork in jobs] + [f.token for f in extra]
        widths = tail_widths(policy, leaders, jobs, extra)
        rows = engine.refill(secondary, prefixes, anchors, widths)
        tails = rows[: len(jobs)]
        for future, row in zip(extra, rows[len(jobs) :], strict=True):
            if policy.tail_topk == 1:
                tree = chain(future.token, row, stops)
            elif defer_tails and policy.lazy_tail_trees and (
                not stops or policy.lazy_repair_trees
            ):
                tree = DeferredTail(
                    future.token, row, capacity, policy.protect, tuple(stops)
                )
            else:
                tree = parallel_tree(future.token, row, capacity, stops, policy.protect)
            result[future.row, future.token] = tree
    groups = [[] for _ in eligible]
    for (i, fork), tail in zip(jobs, tails, strict=True):
        groups[i].append((fork, tail))
    for i, group in enumerate(groups):
        if group or policy.tips or policy.rescore_nodes:
            if defer_tails and policy.lazy_repair_trees:
                result[keys[eligible[i]]] = DeferredCorrection(
                    policy, capacity, selected[i], survival[i], group,
                    tuple(stops), alternatives[i],
                )
                continue
            select = branch_tails if policy.tail_topk > 1 else prune
            result[keys[eligible[i]]] = select(
                policy, capacity, selected[i], survival[i], group, stops, alternatives[i]
            )
    return result
