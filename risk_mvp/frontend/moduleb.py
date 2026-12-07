"""The force module ("module B") inside a grasp episode: Astra's estimate -> belief -> force allocator.

No privileged information: the object's mass and strength come from Astra's answer about the object (photos and the
measured size, astra_props.py), the friction is the allocator's fixed lower estimate mu_hat, and the contact points
and normals are what the fingertips measure once every pressing finger touches.

  belief     the object's damage threshold under one fingertip, log-normal: median = geometric mean of Astra's
             safe_force_N range, log-sd SIGMA (the 'Astra prior' of the risk line's data collection, risk_mvp/collect.py
             --sigma 0.5); one region per pressing finger, all with the object's belief (no regions: task grasp-H)
  allocator  risk_mvp/allocator.Allocator in 'risk' mode, the risk line's settings (episode.TrialConfig): every
             ALLOC_EVERY ticks it re-solves with the current object orientation: hold the weight within the friction
             cone at mu_hat (slip margin x SAFETY, soft), keep the damage probability <= EPS, each finger <= FMAX_N;
             minimum total force. Contacts and the problem are fixed when every pressing finger first touches.
Nothing here reads CensorFormer / CensorBayes.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from risk_mvp.allocator import Allocator, Contacts, gravity_wrench
from risk_mvp.prior import lognormal_hazard

SIGMA = .5
MU_HAT = .5
SAFETY = 2.
EPS = .05
FMAX_N = 8.
MARGIN_N = .1
MASS_MARGIN = .1
ALLOC_EVERY = 4


def belief_hazard(safe_force_N: Sequence[float], k: int) -> np.ndarray:
    lo, hi = (float(x) for x in safe_force_N)
    med = np.sqrt(max(lo, 1e-3)*max(hi, 1e-3))
    return lognormal_hazard(np.full(k, med), np.full(k, SIGMA))


def contacts_obj(c: dict, fingers, center: np.ndarray, R: np.ndarray, e: int) -> Contacts:
    """Fingertip contact points (relative to the object frame origin) and inward normals, object frame, env e."""
    pos = np.array([R[e].T@(c[f]['point'][e]-center[e]) for f in fingers])
    nrm = np.array([R[e].T@c[f]['normal'][e] for f in fingers])
    for i, p in enumerate(pos):                       # degenerate normal: point at the object's vertical axis
        if not np.all(np.isfinite(nrm[i])) or np.linalg.norm(nrm[i]) < .5:
            d = -p.copy()
            d[2] = 0.
            nrm[i] = d/max(np.linalg.norm(d), 1e-9)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return Contacts(pos, nrm, np.arange(len(fingers)), list(fingers))


class ForceModule:
    """on_tick part of the force module for one finger set over E envs. astra: {'mass_kg', 'safe_force_N'}.
    targets: finger -> (E,) array the episode reads; only envs in `envs` are changed."""

    def __init__(self, fingers: Sequence[str], astra: dict, envs: Sequence[int], targets: Dict[str, np.ndarray],
                 com_obj=None):
        self.fingers = tuple(fingers)
        self.mass_hat = float(astra['mass_kg'])
        self.H = belief_hazard(astra['safe_force_N'], len(self.fingers))
        self.envs = set(int(e) for e in envs)
        self.targets = targets
        self.com = None if com_obj is None else np.asarray(com_obj, float)
        self.alloc: Dict[int, Allocator] = {}
        self.n = 0
        self.reports: Dict[int, list] = {}

    def solve(self, e: int, R_e: np.ndarray) -> dict:
        w = gravity_wrench(self.mass_hat*(1+MASS_MARGIN), R_e, com=self.com)
        rep = self.alloc[e].solve(w, mu=MU_HAT, fmax=FMAX_N, margin=MARGIN_N, hazard=self.H, eps=EPS, safety=SAFETY)
        for f in self.fingers:
            v = rep['finger_normal'][f]
            if np.isfinite(v):
                self.targets[f][e] = float(np.clip(v, .1, FMAX_N))
        self.reports.setdefault(e, []).append(dict(feasible=bool(rep['feasible']),
                                                   p_damage=float(rep.get('damage_prob_bound', np.nan)),
                                                   **{f: round(float(rep['finger_normal'][f]), 3) for f in self.fingers}))
        return rep

    def on_tick(self, c: dict, center: np.ndarray, R: np.ndarray, all_touch_tick: np.ndarray):
        for e in self.envs:
            if all_touch_tick[e] < 0:
                continue
            if e not in self.alloc:
                self.alloc[e] = Allocator(contacts_obj(c, self.fingers, center, R, e), len(self.fingers), mode='risk')
                self.solve(e, R[e])
            elif self.n % ALLOC_EVERY == 0:
                self.solve(e, R[e])
        self.n += 1

    def summary(self, e: int) -> dict:
        r = self.reports.get(e) or []
        if not r:
            return dict(allocated=False)
        return dict(allocated=True, feasible_frac=float(np.mean([x['feasible'] for x in r])),
                    last={f: r[-1][f] for f in self.fingers}, p_damage_last=r[-1]['p_damage'])
