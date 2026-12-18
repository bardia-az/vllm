# SPDX-License-Identifier: Apache-2.0
"""Match one request's completed SSD candidates against its verifier output."""

from dataclasses import dataclass


@dataclass
class Successor:
    cut: int
    correction: int
    tokens: list[int]
    confidence: list[float]
    log_odds: list[float] | None = None


@dataclass
class CacheMatch:
    tokens: list[int]
    hits: int
    reason: str
    cut: int | None = None
    log_odds: list[float] | None = None
    alternatives: tuple = ()
    matching_rows: tuple[int, ...] = ()


def match_successor(proposal, committed, candidates, limit, stops, *, audit=False):
    """Select a suffix and carry the producing rows' diffusion scores forward."""
    if not committed or limit <= 0 or any(token in stops for token in committed):
        return CacheMatch([], 0, "terminal")
    boundary = len(committed) - 1
    reason = "wrong_cut"
    hits = {}
    matching_rows = []
    for i, branch in enumerate(candidates):
        if branch.cut == boundary and reason == "wrong_cut":
            reason = "wrong_token"
        prefix = [*proposal[: branch.cut], branch.correction]
        path = prefix + branch.tokens
        if path[: len(committed)] != committed:
            continue
        # A later rejection cut retains the blind mismatch. When a scheduled
        # chain is shortened, branches are generated for that actual width.
        offset = len(committed) - len(prefix)
        if offset < 0:
            continue
        tail = []
        survival = 1.0
        expected = 0.0
        for token, prob in zip(
            branch.tokens[offset : offset + limit],
            branch.confidence[offset : offset + limit],
            strict=True,
        ):
            tail.append(token)
            survival *= prob
            expected += survival
            if token in stops:
                break
        if tail:
            if audit:
                matching_rows.append(i)
            key = tuple(tail)
            if key not in hits or expected > hits[key][0]:
                hits[key] = (expected, branch, offset)
        else:
            reason = "empty"
    if not hits:
        return CacheMatch([], 0, reason)
    winner = max(hits, key=lambda key: hits[key][0])
    _, branch, offset = hits[winner]
    odds = None if branch.log_odds is None else branch.log_odds[offset : offset + len(winner)]
    alternatives = tuple(hits) if audit and len(hits) > 1 else ()
    return CacheMatch(list(winner), len(hits), "hit", branch.cut, odds, alternatives, tuple(matching_rows))


def choose_successor(proposal, committed, candidates, limit, stops):
    match = match_successor(proposal, committed, candidates, limit, stops)
    return match.tokens, match.hits, match.reason
