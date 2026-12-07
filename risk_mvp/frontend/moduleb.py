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
Closed loop (task grasp-J, SlipLoop): start from these forces; during the lift and the hold, whenever the object moves
relative to the hand (slip: in the simulator read as the object's position in the wrist frame, which tactile or
vision would measure on the robot) faster than SLIP_MM_S, raise all finger forces by GROW per tick, keeping the
ratio, up to cap_hi = the belief median (damage probability 50 %; the open-loop cap is the 5 % force) or the
open-loop force if larger, and <= FMAX_N. Forces never go down.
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


# ---------------------------------------------------------------- closed loop (task grasp-J)
SLIP_MM_S = 3.          # object speed relative to the hand that counts as slipping (mm/s)
SLIP_WINDOW = 3         # ticks over which the speed is measured
GROW = 1.05             # force factor per slipping tick (x2.7 in 20 ticks)
EPS_HI = .5             # closed-loop force limit: the belief's damage probability
TICK_S = 1/60


def belief_cap_hi(safe_force_N) -> float:
    return belief_cap(safe_force_N, eps=EPS_HI)


class SlipLoop:
    """Raises the force targets of envs `envs` while the object slips in the hand (lift and hold phases).
    targets: finger -> (E,) arrays the episode reads (edited in place); start: the open-loop forces; cap_hi: limit."""

    def __init__(self, fingers, targets, envs, start: dict, cap_hi: float):
        self.fingers, self.targets = tuple(fingers), targets
        self.envs = np.asarray(sorted(envs), int)
        thumb0 = float(start['thumb'])
        self.limit = float(min(FMAX_N, max(cap_hi, thumb0)))     # on the thumb (largest share)
        self.hist = []
        E = len(next(iter(targets.values())))
        self.grows = np.zeros(E, int)
        self.slip_ticks = np.zeros(E, int)
        self.first_slip = np.full(E, -1)
        self.n = 0

    def update(self, phase: str, rel_pos: np.ndarray):
        """rel_pos (E,3): object position in the wrist frame (m)."""
        self.n += 1
        if phase not in ('lift', 'hold'):
            self.hist = []
            return
        self.hist.append(np.asarray(rel_pos, float).copy())
        if len(self.hist) <= SLIP_WINDOW:
            return
        v = np.linalg.norm(self.hist[-1]-self.hist[-1-SLIP_WINDOW], axis=1)/(SLIP_WINDOW*TICK_S)*1000
        slipping = np.zeros(len(v), bool)
        slipping[self.envs] = v[self.envs] > SLIP_MM_S
        self.slip_ticks += slipping
        self.first_slip[(self.first_slip < 0) & slipping] = self.n
        for e in np.flatnonzero(slipping):
            th = self.targets['thumb'][e]
            k = min(GROW, self.limit/max(th, 1e-6))
            if k > 1+1e-9:
                for f in self.fingers:
                    self.targets[f][e] *= k
                self.grows[e] += 1

    def summary(self, e: int) -> dict:
        return dict(loop_limit_thumb_N=round(self.limit, 3), slip_ticks=int(self.slip_ticks[e]),
                    grows=int(self.grows[e]), at_limit=bool(self.targets['thumb'][e] >= self.limit-1e-3),
                    final_forces={f: round(float(self.targets[f][e]), 3) for f in self.fingers})
