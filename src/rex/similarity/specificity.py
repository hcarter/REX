"""Cell-state specificity (Information Content) calculations for regulators."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

from ..io.sce2g import RegulatoryEvidence


@dataclass
class RegulatorSpecificity:
    """Cell-state activity profiles and Information Content IC(r) for each regulator."""

    cell_states: list[str]
    state_weights: Dict[str, float]
    # regulator -> {cell_state: p[r, c] in [0, 1]}
    activity_profile: Dict[str, Dict[str, float]]
    # regulator -> pi(r) in (0, 1]
    breadth: Dict[str, float]
    # regulator -> IC(r) = -log(pi(r)) + epsilon_0
    ic: Dict[str, float]
    epsilon_0: float = 0.25


def compute_regulator_specificity(
    evidence: Sequence[RegulatoryEvidence],
    cell_states: Sequence[str],
    state_weights: Optional[Mapping[str, float]] = None,
    epsilon_0: float = 0.25,
    min_state_signal: float = 0.05,
) -> RegulatorSpecificity:
    """Compute cell-state activity p[r, c] and Information Content IC(r) per regulator.

    Regulator activity in state `c` is estimated from total composed `FiNeMo x scE2G`
    regulatory support in state `c`, normalized by the regulator's peak state so that
    `p[r, c] in [0, 1]`. Effective breadth is `pi(r) = sum_c w_c * p[r, c]`, and
    `IC(r) = -log(pi(r)) + epsilon_0`.
    """
    states = list(cell_states)
    if not states:
        raise ValueError("cell_states must be non-empty")

    if state_weights is None:
        w = {c: 1.0 / len(states) for c in states}
    else:
        total_w = sum(max(0.0, float(state_weights.get(c, 0.0))) for c in states)
        if total_w <= 0.0:
            raise ValueError("state_weights must have positive total weight")
        w = {c: max(0.0, float(state_weights.get(c, 0.0))) / total_w for c in states}

    # Aggregate total path probability per (regulator, cell_state)
    raw_mass: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for ev in evidence:
        if ev.cell_state in w:
            raw_mass[ev.regulator][ev.cell_state] += ev.path_prob

    activity_profile: Dict[str, Dict[str, float]] = {}
    breadth: Dict[str, float] = {}
    ic: Dict[str, float] = {}

    for reg, per_state in raw_mass.items():
        peak = max(per_state.values()) if per_state else 0.0
        if peak <= 0.0:
            continue
        prof: Dict[str, float] = {}
        for c in states:
            val = per_state.get(c, 0.0) / peak
            prof[c] = val if val >= min_state_signal else 0.0

        pi_r = sum(w[c] * prof[c] for c in states)
        pi_r = max(min(pi_r, 1.0), 1e-9)
        activity_profile[reg] = prof
        breadth[reg] = pi_r
        ic[reg] = -math.log(pi_r) + epsilon_0

    return RegulatorSpecificity(
        cell_states=states,
        state_weights=w,
        activity_profile=activity_profile,
        breadth=breadth,
        ic=ic,
        epsilon_0=epsilon_0,
    )


def jensen_shannon_divergence(
    prof_a: Mapping[str, float],
    prof_b: Mapping[str, float],
    cell_states: Sequence[str],
) -> float:
    """Normalized Jensen-Shannon divergence in [0, 1] between two cell-state profiles."""
    eps = 1e-12
    va = [max(0.0, float(prof_a.get(c, 0.0))) for c in cell_states]
    vb = [max(0.0, float(prof_b.get(c, 0.0))) for c in cell_states]
    sa, sb = sum(va), sum(vb)
    if sa <= eps or sb <= eps:
        return 0.0
    pa = [x / sa for x in va]
    pb = [x / sb for x in vb]
    pm = [0.5 * (a + b) for a, b in zip(pa, pb)]

    def _kl(p: list[float], q: list[float]) -> float:
        total = 0.0
        for pi, qi in zip(p, q):
            if pi > eps and qi > eps:
                total += pi * math.log(pi / qi)
        return total

    jsd = 0.5 * _kl(pa, pm) + 0.5 * _kl(pb, pm)
    return min(1.0, max(0.0, jsd / math.log(2.0)))
