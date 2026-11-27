"""Explanation Arena statistics: win-rates and Bradley–Terry strengths from pairwise votes."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def arena_stats(votes: list[tuple[str, str, str]], iters: int = 200) -> list[dict]:
    """``votes`` = [(method_a, method_b, winner)] where winner ∈ {a's name, b's name, 'tie'}."""
    wins: dict[str, float] = defaultdict(float)
    games: dict[str, int] = defaultdict(int)
    pair: dict[tuple[str, str], float] = defaultdict(float)
    methods: set[str] = set()
    for a, b, w in votes:
        methods |= {a, b}
        games[a] += 1
        games[b] += 1
        if w == "tie":
            wins[a] += 0.5
            wins[b] += 0.5
            pair[(a, b)] += 0.5
            pair[(b, a)] += 0.5
        elif w in (a, b):
            wins[w] += 1
            pair[(w, b if w == a else a)] += 1
    ms = sorted(methods)
    if not ms:
        return []
    # Bradley–Terry via the MM algorithm (Hunter 2004)
    s = {m: 1.0 for m in ms}
    n_ij = defaultdict(float)
    for a, b, _ in votes:
        n_ij[(a, b)] += 1
        n_ij[(b, a)] += 1
    for _ in range(iters):
        new = {}
        for i in ms:
            den = sum(n_ij[(i, j)] / (s[i] + s[j]) for j in ms if j != i and n_ij[(i, j)] > 0)
            new[i] = (wins[i] + 0.1) / den if den > 0 else s[i]
        tot = sum(new.values())
        s = {m: v * len(ms) / tot for m, v in new.items()}
    return sorted([{"method": m, "win_rate": wins[m] / games[m] if games[m] else float("nan"), "n_votes": games[m],
                    "bt_strength": float(np.log(s[m]))} for m in ms], key=lambda d: -d["bt_strength"])
