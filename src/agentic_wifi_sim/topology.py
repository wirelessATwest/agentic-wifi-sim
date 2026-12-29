"""AP/STA placement and the received-power matrix.

One AP serves one multi-link STA. STA i is placed ``sta_offset_y_m`` from AP i.
Received powers come from the TMB indoor path-loss model used in the NESXR code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MAX_APS_PER_LAYOUT, RadioConfig, SimConfig


@dataclass(frozen=True)
class Topology:
    """Positions and received powers for one realization.

    ``rx_power_dbm[i, j]`` is the power (dBm) received at node ``i`` from node
    ``j``. Nodes ``0..N-1`` are APs and ``N..2N-1`` are STAs (STA i belongs to AP i).
    """

    ap_xy_m: np.ndarray  # (N, 2)
    sta_xy_m: np.ndarray  # (N, 2)
    rx_power_dbm: np.ndarray  # (2N, 2N)

    @property
    def num_aps(self) -> int:
        return self.ap_xy_m.shape[0]

    def signal_dbm(self) -> np.ndarray:
        """Power at STA i from its own AP i, shape (N,)."""
        n = self.num_aps
        return self.rx_power_dbm[np.arange(n), n + np.arange(n)]

    def ap_to_sta_dbm(self) -> np.ndarray:
        """``[i, j]`` = power at STA i from AP j, shape (N, N)."""
        n = self.num_aps
        return self.rx_power_dbm[n:, :n]

    def ap_to_ap_dbm(self) -> np.ndarray:
        """``[i, j]`` = power at AP i from AP j, shape (N, N)."""
        n = self.num_aps
        return self.rx_power_dbm[:n, :n]

    def neighbour_mask(self, threshold_dbm: float) -> np.ndarray:
        """Boolean (N, N) mask of each AP's neighbourhood, always including itself.

        AP j is a neighbour of AP i when the power at AP i from AP j is at least
        ``threshold_dbm``.
        """
        mask = self.ap_to_ap_dbm() >= threshold_dbm
        np.fill_diagonal(mask, True)
        return mask


def generate_layouts(num_realizations: int, seed: int, radio: RadioConfig) -> np.ndarray:
    """AP positions for every realization, shape (R, 16, 2).

    Reproduces the NESXR ``generate_xyCord``: one ``RandomState(seed)`` draws 16
    x-coordinates then 16 y-coordinates per realization, in order. A network
    with N APs uses the first N positions, so realization r is the same
    placement whatever the total number of realizations.
    """
    rng = np.random.RandomState(seed)
    out = np.empty((num_realizations, MAX_APS_PER_LAYOUT, 2), dtype=float)
    for r in range(num_realizations):
        out[r, :, 0] = rng.uniform(0, radio.area_x_m, size=MAX_APS_PER_LAYOUT)
        out[r, :, 1] = rng.uniform(0, radio.area_y_m, size=MAX_APS_PER_LAYOUT)
    return out


def path_loss_db(distance_m: np.ndarray, radio: RadioConfig) -> np.ndarray:
    d = np.maximum(distance_m, 1e-6)  # clamp so co-located nodes stay finite
    return radio.pl0_db + 10.0 * radio.pl_gamma * np.log10(d) + radio.pl_k * radio.pl_w * d


def build_topology(ap_xy_m: np.ndarray, radio: RadioConfig, sta_xy_m: np.ndarray | None = None) -> Topology:
    ap_xy_m = np.asarray(ap_xy_m, dtype=float)
    if sta_xy_m is None:
        sta_xy_m = ap_xy_m + np.array([0.0, radio.sta_offset_y_m])
    sta_xy_m = np.asarray(sta_xy_m, dtype=float)
    nodes = np.vstack([ap_xy_m, sta_xy_m])
    diff = nodes[:, None, :] - nodes[None, :, :]
    dist = np.sqrt(diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1])
    rx = radio.tx_power_dbm - path_loss_db(dist, radio)
    rx[~np.isfinite(rx)] = 0.0
    return Topology(ap_xy_m=ap_xy_m, sta_xy_m=sta_xy_m, rx_power_dbm=rx)


def rx_power_dbm_at(points_xy_m: np.ndarray, tx_xy_m: np.ndarray, radio: RadioConfig) -> np.ndarray:
    """``[i, f]`` = power (dBm) at point i from a transmitter at ``tx_xy_m[f]``."""
    diff = np.asarray(points_xy_m, float)[:, None, :] - np.asarray(tx_xy_m, float)[None, :, :]
    return radio.tx_power_dbm - path_loss_db(np.sqrt((diff ** 2).sum(axis=-1)), radio)


def topology_for(cfg: SimConfig, layouts: np.ndarray, realization: int) -> Topology:
    return build_topology(layouts[realization, : cfg.num_aps], cfg.radio)
