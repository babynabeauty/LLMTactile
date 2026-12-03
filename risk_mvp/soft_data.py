"""Risk-model samples from soft_collect.py (the same dicts as collect_data.build, so train_risk.py, the model and
the censored loss are unchanged).

Damage on a soft object is a strain limit per region; the risk model and the allocator work in force. Strain held
in a region grows monotonically with the force of the finger pressing it, so a region's strain limit is a force
limit for that finger, and the archive rows are censored in force exactly as on rigid objects:
  held, region strain <= its limit  ->  survived at F     (F = the finger's mean normal force in the hold)
  held, region strain >  its limit  ->  broke in (0, F]
Grasps that did not hold give no label (the hold never happened). The *true* force threshold of a region (used
only to score predictions, never as a label) is the force where a straight-line fit of held strain vs force over
the instance's grasps crosses the strain limit.

Regions (k = 2): 0 = the cap the index presses, 1 = the rest of the ball, pressed hardest by the thumb.
Region cards: no VLM answer (a plain ball shows nothing; label normal, confidence 0), fixed geometry per region,
and touch features from the squeeze BEFORE the grasp's force is reached (the first CUE_S after all three fingers
touch, at the ramp's low forces), so the outcome of the grasp does not leak into its own card:
  [log felt stiffness of the region's finger (N/mm), log(that finger / the other finger) (index vs middle), contact fraction]
Force history: the region finger's normal force over the same window.
Conditions map onto the rigid names: plain -> plain, felt -> visible (the cue reveals the risk), hidden, decoy.

  python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect --out outputs/risk_mvp/risk_soft
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from risk_mvp.collect_data import archive_row, prior_features, resample, with_summary
from risk_mvp.risk_model import HIST_LEN, N_LABELS, TACT_DIM, RiskConfig

K = 2
CONDITION = dict(plain='plain', felt='visible', hidden='hidden', decoy='decoy')
REGION_FINGER = {0: 1, 1: 0}          # region -> finger column (thumb 0, index 1, middle 2)
CUE_FINGER = {0: (1, 2), 1: (2, 1)}   # region -> (its finger, comparison finger) for the touch features
CUE_S = .3
TICK_HZ = 60
# geometry rows (regions.Partition.features layout: area cm^2, flatness, normal xyz, centroid cm xyz), ball frame
R_BALL = 3.35
GEOM = np.array([[2*np.pi*R_BALL**2*(1-np.cos(np.radians(22))), 0., -1., 0., 0., -R_BALL, 0., 0.],
                 [4*np.pi*R_BALL**2*(1-.04), 0., 1., 0., 0., R_BALL*.2, 0., 0.]], np.float32)
assert TACT_DIM == 3


def true_force_threshold(F, s, ok, limit):
    """Force where held strain (straight-line fit vs force) reaches the strain limit."""
    F, s = np.asarray(F)[ok], np.asarray(s)[ok]
    if len(F) >= 2 and np.ptp(F) > 1e-6:
        b, a = np.polyfit(F, s, 1)
        if b > 1e-4:
            return float(np.clip((limit-a)/b, .05, 30.))
    # flat or too few points: above every held force if all safe, below every held force if all broke
    if len(F) == 0:
        return np.nan
    return float(F.max()*1.5) if (s <= limit).all() else float(F.min()*.5) if (s > limit).all() else float(np.median(F))


def touch_window(npz, e):
    """Tick indices of the cue window of env e: CUE_S from the first tick all three fingers touch."""
    has = npz['has'][:, e].astype(bool)
    allt = np.flatnonzero(has.all(1))
    if len(allt) == 0:
        return None
    t0 = allt[0]
    return np.arange(t0, min(t0+int(CUE_S*TICK_HZ), len(has)))


def grasp_features(npz, e):
    """(tact (K, 3), {region: force history}) for env e."""
    tact = np.zeros((K, TACT_DIM), np.float32)
    hist = {r: np.zeros(HIST_LEN) for r in range(K)}
    w = touch_window(npz, e)
    if w is None:
        return tact, hist
    fn, dent, has = npz['fn'][w, e], npz['dent'][w, e]*1000, npz['has'][w, e].astype(bool)

    def stiff(i):
        m = has[:, i] & (dent[:, i] > .02) & (fn[:, i] > .05)
        return float(np.median(fn[m, i]/dent[m, i])) if m.sum() >= 3 else np.nan
    k = [stiff(i) for i in range(3)]
    for r in range(K):
        i, j = CUE_FINGER[r]
        own = np.log(k[i]) if np.isfinite(k[i]) else 0.
        rel = np.log(k[i]/k[j]) if np.isfinite(k[i]) and np.isfinite(k[j]) else 0.
        tact[r] = [own, rel, has[:, REGION_FINGER[r]].mean()]
        hist[r] = resample(fn[:, REGION_FINGER[r]], HIST_LEN)
    return tact, hist


def load_instances(soft_dir: Path):
    """[(instance dict, env summaries, npz)] for every finished instance."""
    out = []
    for f in sorted(Path(soft_dir).glob('inst*/instance.json')):
        d = f.parent
        npzs = sorted(d.glob('grasp_E*.npz'))
        if not npzs:
            continue
        S = json.loads((d/'summary.json').read_text())
        envs = [e for r in S['runs'] for e in r.get('envs', [])]
        out.append((json.loads(f.read_text()), envs, dict(np.load(npzs[0], allow_pickle=True))))
    return out


def instance_record(inst, envs):
    """Region strain limits, force per region per grasp, outcomes, and the true force thresholds."""
    held = np.array([e['success'] for e in envs])
    Fr = np.array([[e['hold_fn_N'][REGION_FINGER[r]] for r in range(K)] for e in envs])       # (G, K)
    strain = np.array([[e['strain_hold_weak'], e['strain_hold_rest']] for e in envs])           # (G, K)
    limit = np.array([inst['thr_weak'], inst['thr_rest']])
    thr = np.array([true_force_threshold(Fr[:, r], strain[:, r], held, limit[r]) for r in range(K)])
    return held, Fr, strain, limit, thr


def build(soft_dir: Path, appearance=None, cfg: RiskConfig = RiskConfig(), max_rot_deg: float = 20.,
          val_frac: float = .2, seed: int = 0, n_archive=None, sigma: float = .5, val_objects=None,
          no_vlm: bool = True, keep_novlm: bool = False):
    """Same return as collect_data.build: (train samples, val samples, info). Split by instance."""
    insts = load_instances(soft_dir)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(insts))
    val_ids = {insts[i][0]['instance'] for i in perm[:int(round(val_frac*len(insts)))]}
    label = np.full(K, 1)                       # 'normal', confidence 0: no VLM answer for a plain ball
    conf = np.zeros(K)
    vlm_part = np.concatenate([np.eye(N_LABELS)[label], conf[:, None], np.zeros((K, cfg.text_dim))], 1)
    train, val, skipped = [], [], 0
    counts = defaultdict(int)
    for inst, envs, npz in insts:
        held, Fr, strain, limit, thr = instance_record(inst, envs)
        if not np.isfinite(thr).all():
            skipped += 1
            continue
        obj = dict(thr=thr, label=label, conf=conf, condition=CONDITION[inst['condition']], oid='soft_ball',
                   instance=inst['instance'], variant=inst['condition'], vlm={}, vlm_object={},
                   E=inst['E'], strain_limit=limit)
        # handwritten-prior columns as collect_data, here from the class prior only (no VLM answer); summary after
        extra_base = prior_features(obj, K, sigma) if cfg.extra_dim else np.zeros((K, 0))
        rows_of, cards_of = [], []
        for g, e in enumerate(envs):
            tact, hist = grasp_features(npz, e['env'])
            cards_of.append(np.concatenate([vlm_part, GEOM, tact, extra_base], 1).astype(np.float32))
            rows = []
            if held[g]:
                for r in range(K):
                    broke = bool(strain[g, r] > limit[r])
                    F = max(float(Fr[g, r]), 1e-3)
                    rows.append(dict(region=r, broke=broke, lower=1e-3 if broke else F, upper=F if broke else np.inf,
                                     max_force=F, hist=hist[r]))
                    counts['broke' if broke else 'survived'] += 1
            rows_of.append(rows)
        for g in range(len(envs)):
            if not rows_of[g]:
                continue
            pool = [row for h, rows in enumerate(rows_of) if h != g for row in rows]
            n = rng.integers(0, min(10, len(pool))+1) if n_archive is None else min(n_archive, len(pool))
            pick = rng.choice(len(pool), size=n, replace=False) if n else []
            s = dict(obj=obj, cards=with_summary(cards_of[g], [pool[j] for j in pick], cfg), cards_base=cards_of[g],
                     rows=rows_of[g], archive=[archive_row(GEOM, label, conf, pool[j]) for j in pick],
                     policy='sweep', scale=float(envs[g]['force_N']),
                     pool=[archive_row(GEOM, label, conf, row) for row in pool], pool_rows=pool)
            (val if inst['instance'] in val_ids else train).append(s)
    info = dict(instances=len(insts), skipped_no_threshold=skipped, val_instances=len(val_ids),
                train_samples=len(train), val_samples=len(val), labels=dict(counts))
    return train, val, info
