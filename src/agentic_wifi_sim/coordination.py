"""Layer 2: neighbour messaging with a privacy policy and an audit log.

AP agents never read each other's state directly. Anything that crosses an
AP boundary goes through :class:`MessageBus`, which

* only delivers message kinds listed in the policy (``AgentConfig.allowed_messages``),
  so raw traces and per-user measurements stay local by default;
* only delivers to neighbours in the interference/collaboration graph;
* logs every delivered or refused message (step, sender, receiver, kind, bytes),
  which makes collaboration and privacy claims auditable.

This is *data minimisation*, not a formal privacy guarantee: model updates can
still leak information. Secure aggregation or differential privacy would be
added on top as separately testable mechanisms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Message:
    step: int
    sender: int
    receiver: int
    kind: str
    payload: object
    size_bytes: int


@dataclass
class MessageBus:
    neighbour_mask: np.ndarray  # (N, N) bool, diagonal True
    allowed_kinds: tuple[str, ...]
    log: list[tuple[int, int, int, str, int, bool]] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.neighbour_mask.shape[0]
        self.n = n
        self.inbox: list[list[Message]] = [[] for _ in range(n)]
        self.bytes_sent = np.zeros(n)
        self.refused = 0

    def send(self, step: int, sender: int, receiver: int, kind: str, payload, size_bytes: int) -> bool:
        ok = (
            kind in self.allowed_kinds
            and sender != receiver
            and bool(self.neighbour_mask[sender, receiver])
        )
        self.log.append((step, sender, receiver, kind, int(size_bytes), ok))
        if not ok:
            self.refused += 1
            return False
        self.inbox[receiver].append(Message(step, sender, receiver, kind, payload, int(size_bytes)))
        self.bytes_sent[sender] += size_bytes
        return True

    def broadcast(self, step: int, sender: int, kind: str, payload, size_bytes: int) -> int:
        """Send to every neighbour; returns how many were delivered."""
        delivered = 0
        for j in np.flatnonzero(self.neighbour_mask[sender]):
            if j != sender:
                delivered += self.send(step, sender, int(j), kind, payload, size_bytes)
        return delivered

    def collect(self, receiver: int, kind: str) -> list[Message]:
        """Remove and return the receiver's messages of one kind."""
        keep, out = [], []
        for m in self.inbox[receiver]:
            (out if m.kind == kind else keep).append(m)
        self.inbox[receiver] = keep
        return out

    def audit(self) -> dict[str, float]:
        delivered = [e for e in self.log if e[5]]
        kinds = sorted(set(self.allowed_kinds) | {e[3] for e in self.log})
        out: dict[str, float] = {
            "messages_delivered": float(len(delivered)),
            "messages_refused": float(self.refused),
            "bytes_delivered": float(sum(e[4] for e in delivered)),
        }
        for k in kinds:
            out[f"bytes_{k}"] = float(sum(e[4] for e in delivered if e[3] == k))
        return out


def fedavg(weights: list[np.ndarray], counts: list[float]) -> np.ndarray:
    """Sample-count-weighted average of parameter arrays (FedAvg)."""
    c = np.asarray(counts, dtype=float)
    if c.sum() <= 0:
        c = np.ones_like(c)
    c = c / c.sum()
    return sum(ci * w for ci, w in zip(c, weights))
