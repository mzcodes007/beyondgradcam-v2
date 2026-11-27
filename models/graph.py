"""8-neighbour grid graph helpers (dense neighbour tables, batched-friendly)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

OFFSETS = [(0, 0)] + [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


@lru_cache(maxsize=8)
def _tables(G: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = G * G
    nbr = np.zeros((N, 9), dtype=np.int64)
    mask = np.zeros((N, 9), dtype=bool)
    for i in range(N):
        r, c = divmod(i, G)
        for k, (dr, dc) in enumerate(OFFSETS):
            rr, cc = r + dr, c + dc
            if 0 <= rr < G and 0 <= cc < G:
                nbr[i, k] = rr * G + cc
                mask[i, k] = True
            else:
                nbr[i, k] = i
    edges = np.array([(i, j) for i in range(N) for k, j in enumerate(nbr[i]) if k > 0 and mask[i, k] and i < j],
                     dtype=np.int64)
    return nbr, mask, edges


def grid_size(n: int) -> int:
    g = int(round(n ** 0.5))
    if g * g != n:
        raise ValueError(f"bag of {n} patches is not a square grid")
    return g


def neighbour_table(G: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """``nbr[N,9]`` (column 0 = self) and boolean ``mask[N,9]`` for valid neighbours."""
    nbr, mask, _ = _tables(G)
    return torch.as_tensor(nbr, device=device), torch.as_tensor(mask, device=device)


def edge_list(G: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Unique undirected 8-neighbour edges ``[E,2]`` with i<j."""
    return torch.as_tensor(_tables(G)[2], device=device)


def edge_list_np(G: int) -> np.ndarray:
    return _tables(G)[2]
