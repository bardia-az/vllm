# SPDX-License-Identifier: Apache-2.0
"""DFlex revealed-prefix proposal policy and packed token trees."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


class TokenTree:
    """Rows include the anchor at index zero. Children share their parent's history."""

    def __init__(self, anchor: int):
        self.tokens = [anchor]
        self.parents = [-1]
        self.depths = [0]
        self.children: list[dict[int, int]] = [{}]

    def append(self, parent: int, token: int) -> int:
        child = self.children[parent].get(token)
        if child is None:
            child = len(self.tokens)
            self.children[parent][token] = child
            self.tokens.append(token)
            self.parents.append(parent)
            self.depths.append(self.depths[parent] + 1)
            self.children.append({})
        return child

    def path(self, row: int) -> list[int]:
        chain = []
        while row >= 0:
            chain.append(row)
            row = self.parents[row]
        return chain[::-1]

    def accept(self, predictions: Sequence[int], rows: int) -> list[int]:
        """Return the anchor and matched rows in logical order."""
        path = [0]
        while (child := self.children[path[-1]].get(predictions[path[-1]])) is not None:
            if child >= rows:
                break
            path.append(child)
        return path

    def matching_depth(self, tokens: Iterable[int]) -> int:
        row = 0
        for token in tokens:
            child = self.children[row].get(token)
            if child is None:
                break
            row = child
        return self.depths[row]


def verification_tree(anchor, paths, budget, original=()):
    """Reserve an optional original, then grow by depth and candidate rank."""
    tree = TokenTree(anchor)
    node = 0
    for token in original[:budget]:
        node = tree.append(node, token)
    cursors = [0] * len(paths)
    for i in range(max(map(len, paths), default=0)):
        for j, path in enumerate(paths):
            if i >= len(path):
                continue
            if len(tree.tokens) - 1 >= budget:
                return tree
            cursors[j] = tree.append(cursors[j], path[i])
    return tree


def rejection_log_odds(logits, blind):
    """FP32 log(P(other) / P(blind)), including when P(blind) rounds to one."""
    import torch

    alternatives = logits.to(dtype=torch.float32, copy=True)
    ids = blind.long().unsqueeze(1)
    match = alternatives.gather(1, ids).squeeze(1)
    alternatives.scatter_(1, ids, -torch.inf)
    return torch.logsumexp(alternatives, dim=1) - match


def rank_event_tensor(
    logits,
    blind,
    cut_count,
    correction_count,
    *,
    rank_full,
    skip_original,
    blind_log_odds=None,
):
    """Rank first-rejection events and optionally attach AR correction tokens."""
    import torch
    from torch.nn import functional as F

    delta = blind_log_odds
    if delta is None:
        delta = rejection_log_odds(logits, blind)
    log_match = -F.softplus(delta)
    log_miss = -F.softplus(-delta)
    survival = torch.cat((log_match.new_zeros(1), log_match.cumsum(0)))
    scores = survival[:-1] + log_miss
    if rank_full:
        scores = torch.cat((scores, survival[-1:]))
    order = torch.argsort(scores, descending=True, stable=True)[:cut_count]
    if correction_count == 0:
        return order[:, None]
    positions = order.clamp_max(len(blind) - 1)
    candidates = logits[positions]
    if correction_count > candidates.size(1) - int(skip_original):
        raise ValueError("DFlex correction count exceeds the available vocabulary")
    if skip_original:
        candidates.scatter_(1, blind[positions, None].long(), -torch.inf)
    # argmax returns the lowest token ID on a tie. Only materialize selected rows.
    ranked = []
    for _ in range(correction_count):
        best = candidates.argmax(1, keepdim=True)
        ranked.append(best.masked_fill(candidates.gather(1, best).isneginf(), -1))
        candidates.scatter_(1, best, -torch.inf)
    return torch.cat((order[:, None], *ranked), dim=1)


def rank_events(*args, **kwargs):
    return rank_event_tensor(*args, **kwargs).tolist()


@dataclass
class Refill:
    prefix: list[int]
    rows: list[int]


def refill_tree(anchor, blind, events, mask_id, block_size, depth, stop_ids):
    tree = TokenTree(anchor)
    refills = []
    for cut, *tokens in events:
        full = cut == len(blind)
        if not tokens and cut == 0:
            # Masking the whole suffix recreates the original blind pass.
            refills.append(Refill(blind, []))
            continue
        if full or not tokens:
            prefixes = [blind[:cut]]
        else:
            prefixes = [blind[:cut] + [token] for token in tokens if token >= 0]
        for prefix in prefixes:
            prefix = truncate_at_stop(prefix, stop_ids)
            node = 0
            remaining = min(block_size, depth - len(prefix))
            rows = []
            if remaining > 0 and prefix[-1] not in stop_ids:
                for token in prefix:
                    node = tree.append(node, token)
                rows.append(node)
                for _ in range(remaining - 1):
                    # A masked input and a real token with the same ID have
                    # the same embedding for these causal DFlex checkpoints.
                    node = tree.append(node, mask_id)
                    rows.append(node)
            refills.append(Refill(prefix, rows))
    return tree, refills


def truncate_at_stop(tokens: Sequence[int], stop_ids: Iterable[int]) -> list[int]:
    end = next(
        (i + 1 for i, token in enumerate(tokens) if token in stop_ids), len(tokens)
    )
    return list(tokens[:end])
