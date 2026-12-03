"""Risk-model samples from soft_collect.py (deformable objects), as the same dicts as collect_data.build, so
train_risk.py, the model and the censored loss are unchanged.

Each instance is one object with one damage threshold: the force on the hardest-pressing finger (the thumb) at which it
fails (F_thr, drawn by soft_collect.py; the true threshold, used only for scoring). Damage is judged as on the rigid
objects (soft_collect.sustained_damage): the thumb force sustained over 3 ticks exceeds F_thr. Every grasp that touched
gives an exactly censored row, held or not: survived -> threshold >= max sustained force; broke -> in (lower, upper].
The handwritten prior is the population prior of F_thr (soft_collect.POP_PRIOR), as no VLM answer exists yet.

One region card per grasp (k = 1, the object):
  VLM part    none yet (label normal, confidence 0)
  geometry    (8): surface area cm^2 / 10, volume cm^3 / 100, extents x y z (cm), 0, 0, 0
  touch       (3): from the first CUE_S after all three fingers touch (before the grasp's force is reached, so the
              outcome does not leak): log median felt stiffness over the fingers (N/mm), log spread (max / min), contact
              fraction
  history     the thumb's normal force over the same window
Validation = the held-out objects (soft_collect.HELD_OUT) unless --val-objects names others.

  python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect --out outputs/risk_mvp/risk_soft
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from risk_mvp.collect_data import archive_row, prior_features, resample, with_summary
from risk_mvp.risk_model import HIST_LEN, N_LABELS, TACT_DIM, RiskConfig

K = 1
CUE_S = .3
TICK_HZ = 60
assert TACT_DIM == 3


def geometry(d: Path):
    import trimesh
    objs = [p for p in d.glob('*.obj')]
    if not objs:
        return np.zeros((K, 8), np.float32)
    m = trimesh.load(objs[0], force='mesh')
    e = m.extents*100
    return np.array([[m.area*1e4/10, m.volume*1e6/100, *e, 0., 0., 0.]], np.float32)


def touch_window(npz, e):
    has = npz['has'][:, e].astype(bool)
    allt = np.flatnonzero(has.all(1))
    if len(allt) == 0:
        return None
    return np.arange(allt[0], min(allt[0]+int(CUE_S*TICK_HZ), len(has)))


def grasp_features(npz, e):
    tact = np.zeros((K, TACT_DIM), np.float32)
    w = touch_window(npz, e)
    if w is None:
        return tact, np.zeros(HIST_LEN)
    fn, dent, has = npz['fn'][w, e], npz['dent'][w, e]*1000, npz['has'][w, e].astype(bool)
    k = []
    for i in range(3):
        m = has[:, i] & (dent[:, i] > .02) & (fn[:, i] > .05)
        if m.sum() >= 3:
            k.append(float(np.median(fn[m, i]/dent[m, i])))
    if k:
        tact[0] = [np.log(np.median(k)), np.log(max(k)/min(k)), has.mean()]
    return tact, resample(fn[:, 0], HIST_LEN)


def load_instances(soft_dir: Path):
    out = []
    for f in sorted(Path(soft_dir).glob('inst*/instance.json')):
        d = f.parent
        npzs = sorted(d.glob('grasp_E*.npz'))
        if not npzs:
            continue
        S = json.loads((d/'summary.json').read_text())
        envs = [e for r in S['runs'] for e in r.get('envs', [])]
        out.append((json.loads(f.read_text()), envs, dict(np.load(npzs[0], allow_pickle=True)), geometry(d)))
    return out


def build(soft_dir: Path, appearance=None, cfg: RiskConfig = RiskConfig(), max_rot_deg: float = 20.,
          val_frac: float = .2, seed: int = 0, n_archive=None, sigma: float = .5, val_objects=None,
          no_vlm: bool = True, keep_novlm: bool = False):
    """Same return as collect_data.build: (train samples, val samples, info)."""
    from risk_mvp.soft_collect import HELD_OUT, POP_PRIOR, sustained_damage
    val_objs = set(val_objects or HELD_OUT)
    insts = load_instances(soft_dir)
    rng = np.random.default_rng(seed)
    label, conf = np.full(K, 1), np.zeros(K)
    vlm_part = np.concatenate([np.eye(N_LABELS)[label], conf[:, None], np.zeros((K, cfg.text_dim))], 1)
    train, val = [], []
    counts = dict(survived=0, broke=0, dropped=0)
    for inst, envs, npz, G in insts:
        obj = dict(thr=np.array([inst['F_thr']]), label=label, conf=conf, condition='deformable', oid=inst['object'],
                   instance=inst['instance'], variant='plain', vlm={}, vlm_object={}, E=inst['E'],
                   prior_median_N=POP_PRIOR['median_N'], prior_sigma=POP_PRIOR['sigma'])
        extra = prior_features(obj, K, sigma) if cfg.extra_dim else np.zeros((K, 0))
        rows_of, cards_of = [], []
        for e in envs:
            tact, hist = grasp_features(npz, e['env'])
            cards_of.append(np.concatenate([vlm_part, G, tact, extra], 1).astype(np.float32))
            rows = []
            broke, lo, up, fmax = sustained_damage(npz['fn'][:, e['env'], 0], inst['F_thr'])
            if fmax > .05:                                   # the thumb touched: an exactly censored row
                rows.append(dict(region=0, broke=broke, lower=max(lo, 1e-3), upper=up if broke else np.inf,
                                 max_force=fmax, hist=hist))
                counts['broke' if broke else 'survived'] += 1
            if not e['success']:
                counts['dropped'] += 1
            rows_of.append(rows)
        for g in range(len(envs)):
            if not rows_of[g]:
                continue
            pool = [row for h, rows in enumerate(rows_of) if h != g for row in rows]
            n = rng.integers(0, min(10, len(pool))+1) if n_archive is None else min(n_archive, len(pool))
            pick = rng.choice(len(pool), size=n, replace=False) if n else []
            s = dict(obj=obj, cards=with_summary(cards_of[g], [pool[j] for j in pick], cfg), cards_base=cards_of[g],
                     rows=rows_of[g], archive=[archive_row(G, label, conf, pool[j]) for j in pick],
                     policy='sweep', scale=float(envs[g]['force_N']),
                     pool=[archive_row(G, label, conf, row) for row in pool], pool_rows=pool)
            (val if inst['object'] in val_objs else train).append(s)
    info = dict(instances=len(insts), val_objects=sorted(val_objs), train_samples=len(train), val_samples=len(val),
                grasps=counts)
    return train, val, info
