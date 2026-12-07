"""The force module ("module B") of the end-to-end grasp: Astra's estimate -> belief -> finger forces.

Version 2 (task grasp-I). Task H's version solved risk_mvp/allocator.Allocator on the fingertip contacts measured at
first touch and failed in the simulator for three reasons of its own: its slip margin (mu_hat 0.5 x 2) was about
k = 3-4 of the sufficient-force rule, where task G measured that k = 8 is needed; its 8 N cap cannot hold the soup
can; and on noisy first-touch contacts it put single fingers at the 0.1 N floor, which then lost contact. This
version keeps the same inputs and the same belief, and allocates along the finger set's own ratio:

  hold    thumb >= K_SLIP * m_hat * g / (2 * MU_HAT), the other fingers in the finger set's ratio (2:1:1, 1:1): the
          sufficient-force rule of task G (k = 8) with Astra's mass instead of the true one and a fixed friction
          estimate instead of the layout's (the simulator draws 0.6-1.0 per layout; the module never sees it)
  belief  damage threshold under one fingertip, log-normal: median = geometric mean of Astra's safe_force_N range,
          log-sd SIGMA; the largest force with damage probability <= EPS is cap = median * exp(z_EPS * SIGMA)
  forces  scale the hold forces down so the strongest finger is <= cap (crushing is not undone; a light grip may
          still hold, k = 8 has margin), every finger >= MIN_N (keeps contact), <= FMAX_N
No privileged information: mass and strength come from Astra (or, for the reference run of task I, from the truth
file astra_props.py truth writes). Nothing here reads CensorFormer / CensorBayes.
"""
from __future__ import annotations

from statistics import NormalDist
from typing import Sequence

import numpy as np

G = 9.81
K_SLIP = 8.
MU_HAT = .8
SIGMA = .5
EPS = .05
MIN_N = .3
FMAX_N = 25.


def belief_cap(safe_force_N: Sequence[float], eps: float = EPS, sigma: float = SIGMA) -> float:
    lo, hi = (max(float(x), 1e-3) for x in safe_force_N)
    return float(np.sqrt(lo*hi)*np.exp(NormalDist().inv_cdf(eps)*sigma))


def finger_forces(ratio: dict, astra: dict) -> dict:
    """ratio: the finger set's default targets (thumb first). Returns forces and how they were chosen."""
    need = K_SLIP*float(astra['mass_kg'])*G/(2*MU_HAT)
    hold = {f: need*v/ratio['thumb'] for f, v in ratio.items()}
    cap = belief_cap(astra['safe_force_N'])
    s = min(1., cap/max(hold.values()))
    forces = {f: round(float(np.clip(v*s, MIN_N, FMAX_N)), 3) for f, v in hold.items()}
    return dict(forces=forces, need_thumb_N=round(need, 3), cap_N=round(cap, 3), limited_by_damage=bool(s < 1))
