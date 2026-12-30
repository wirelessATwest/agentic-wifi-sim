"""Multi-link rate abstraction (Shannon capacity with link overlap interference).

For AP i with link-selection vector ``l_i`` (binary, length L)::

    rate_i [Mbps] = |l_i| * W * log2(1 + P_i / (N0 + I_i))
    I_i           = sum_{j != i} P_{STA i <- AP j} * (l_i . l_j)

with ``W`` the per-link width in MHz, powers in mW. This is an abstraction of
multi-link aggregation, not an IEEE 802.11 MAC/PHY model: there is no
contention, backoff, retransmission or rate adaptation.

``radio.interference_scaling = "nesxr"`` reproduces the NESXR 2026 code, which
multiplies interference (but not noise) by ``W`` in MHz: P_i / (N0 + W * I_i).
The NESXR presets use it so their logs can be reproduced. See docs/MODEL.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RadioConfig
from .topology import Topology


def dbm_to_mw(p_dbm: np.ndarray | float) -> np.ndarray:
    return 10.0 ** (np.asarray(p_dbm, dtype=float) / 10.0)


def action_set(num_links: int) -> np.ndarray:
    """All non-empty link subsets, shape (2^L - 1, L).

    Ordered from all-ones down to ``0...01`` (MATLAB ``dec2bin(2^L-1:-1:1)``),
    so action index ``a`` encodes the integer ``2^L - 1 - a``.
    """
    vals = np.arange(2**num_links - 1, 0, -1)
    shifts = np.arange(num_links - 1, -1, -1)
    return ((vals[:, None] >> shifts[None, :]) & 1).astype(int)


def action_index(links: np.ndarray) -> np.ndarray:
    """Inverse of :func:`action_set` for a (N, L) array of link vectors."""
    links = np.asarray(links, dtype=int)
    num_links = links.shape[-1]
    weights = 1 << np.arange(num_links - 1, -1, -1)
    return (2**num_links - 1) - links @ weights


@dataclass(frozen=True)
class PhyOutcome:
    rate_mbps: np.ndarray  # (N,)
    interference_mw: np.ndarray  # (N,) overlap-weighted interference power
    num_interferers: np.ndarray  # (N,) APs sharing at least one link
    max_rate_mbps: np.ndarray  # (N,) all links, no interference


class PhyModel:
    """Pre-computes per-topology powers; ``step`` is called every time step."""

    def __init__(self, topo: Topology, radio: RadioConfig) -> None:
        self.radio = radio
        self.n = topo.num_aps
        self.signal_mw = dbm_to_mw(topo.signal_dbm())
        self.cross_mw = dbm_to_mw(topo.ap_to_sta_dbm())  # [i, j] at STA i from AP j
        self.noise_mw = float(dbm_to_mw(radio.noise_power_dbm))
        w = radio.link_width_mhz
        self.max_rate_mbps = (radio.num_links * w) * np.log2(1.0 + self.signal_mw / self.noise_mw)
        # (N, L) interference per link from transmitters outside the managed network
        self.external_mw: np.ndarray | None = None

    def step(self, links: np.ndarray) -> PhyOutcome:
        links = np.asarray(links, dtype=int)
        n, w = self.n, self.radio.link_width_mhz
        overlap = (links @ links.T).astype(float)
        np.fill_diagonal(overlap, 0.0)
        contrib = self.cross_mw * overlap
        # accumulate over interferers in index order (keeps results bit-identical
        # to the original per-AP loops)
        interference = np.zeros(n)
        for j in range(n):
            interference += contrib[:, j]
        num_interferers = np.count_nonzero(overlap, axis=1)
        if self.external_mw is not None:
            interference = interference + (links * self.external_mw).sum(axis=1)
        bw = links.sum(axis=1).astype(float)
        scale = w if self.radio.interference_scaling == "nesxr" else 1.0
        sinr = self.signal_mw / (self.noise_mw + scale * interference)
        rate = (bw * w) * np.log2(1.0 + sinr)
        return PhyOutcome(
            rate_mbps=rate,
            interference_mw=interference,
            num_interferers=num_interferers,
            max_rate_mbps=self.max_rate_mbps,
        )
