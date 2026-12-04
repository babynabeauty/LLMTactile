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

from risk_mvp.collect_data import _prefix, archive_row, prior_features, resample, with_summary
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
          no_vlm: bool = False, keep_novlm: bool = False, objects=None, group_prefix=None):
    """Same return as collect_data.build: (train samples, val samples, info)."""
    from risk_mvp.soft_collect import HELD_OUT, POP_PRIOR, sustained_damage
    val_objs = set(val_objects or HELD_OUT)
    insts = load_instances(soft_dir)
    rng = np.random.default_rng(seed)
    train, val = [], []
    counts = dict(survived=0, broke=0, dropped=0)
    for inst, envs, npz, G in insts:
        if objects is not None and inst['object'] not in objects:
            continue
        obj, vlm_part = soft_object(inst, cfg, no_vlm)
        label, conf = obj['label'], obj['conf']
        extra = prior_features(obj, K, sigma) if cfg.extra_dim else np.zeros((K, 0))
        extra = _prefix(extra, group_prefix)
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
                     pool=[archive_row(G, label, conf, row) for row in pool], pool_rows=pool,
                     arc_rows=[pool[j] for j in pick])
            (val if inst['object'] in val_objs else train).append(s)
    info = dict(instances=len(insts), val_objects=sorted(val_objs), train_samples=len(train), val_samples=len(val),
                grasps=counts)
    return train, val, info




VLM_LABELS = Path(__file__).resolve().parents[1]/'outputs/risk_mvp/vlm_soft/labels.json'


def soft_object(inst, cfg, no_vlm=False, labels=None):
    """(obj dict, VLM part of the region card) for one instance. With Astra's answer for the object
    (soft_appearance.py + vlm_query.py --hints, labels.json at VLM_LABELS) the card and the Bayes / handwritten prior
    use it, as for the rigid objects; without it (or no_vlm) the prior is the population prior of F_thr."""
    from risk_mvp.collect_data import LABEL_ID, text_embedding
    from risk_mvp.soft_collect import POP_PRIOR
    if labels is None and not no_vlm and VLM_LABELS.exists():
        labels = json.loads(VLM_LABELS.read_text())
    lab = None if no_vlm or not labels else labels.get(f"{inst['object']}/plain")
    base = dict(thr=np.array([inst['F_thr']]), condition='deformable', oid=inst['object'], instance=inst['instance'],
                variant='plain', E=inst['E'])
    if lab and lab.get('regions'):
        r0 = lab['regions'].get('0') or next(iter(lab['regions'].values()))
        label, conf = np.array([LABEL_ID[r0['label']]]), np.array([float(r0['confidence'])])
        text = text_embedding(r0.get('reason', ''), cfg.text_dim)[None]
        obj = dict(base, label=label, conf=conf, vlm={'0': r0}, vlm_object=lab.get('object', {}), bayes_kw={})
    else:
        kw = bayes_kw()
        label, conf, text = np.full(K, 1), np.zeros(K), np.zeros((K, cfg.text_dim))
        obj = dict(base, label=label, conf=conf, vlm=kw['vlm'], vlm_object=kw['vlm_object'],
                   bayes_kw=dict(sigma_obj=kw['sigma_obj'], sigma_region=kw['sigma_region']),
                   prior_median_N=POP_PRIOR['median_N'], prior_sigma=POP_PRIOR['sigma'])
    return obj, np.concatenate([np.eye(N_LABELS)[label], conf[:, None], text], 1)


def bayes_kw():
    """Arguments that make bayes_prior's prior the soft population prior (one region, no VLM answer)."""
    from risk_mvp.soft_collect import POP_PRIOR
    return dict(vlm={}, vlm_object={'safe_force_N': [POP_PRIOR['median_N']]*2, 'confidence': 1.},
                sigma_obj=POP_PRIOR['sigma'], sigma_region=.02)


def build_sequential(soft_dir: Path, appearance=None, cfg: RiskConfig = RiskConfig(), max_rot_deg: float = 20.,
                     val_frac: float = .2, seed: int = 0, sigma: float = .5, val_objects=None,
                     no_vlm: bool = False, keep_novlm: bool = False, max_cards: int = 10, objects=None,
                     group_prefix=None):
    """Samples for the residual (Bayes-backbone) model, as collect_data.build_sequential: the grasps of an
    instance in a random order, grasp g sees grasps 0..g-1 as its archive and their exact Bayes posterior under the
    population prior (sample['base']); sample['arc_rows'] keeps them for the Bayes comparison."""
    from risk_mvp import bayes_prior as B
    from risk_mvp.soft_collect import HELD_OUT, POP_PRIOR, sustained_damage
    val_objs = set(val_objects or HELD_OUT)
    rng = np.random.default_rng(seed)
    train, val = [], []
    counts = dict(survived=0, broke=0, dropped=0)
    for inst, envs, npz, G in load_instances(soft_dir):
        if objects is not None and inst['object'] not in objects:
            continue
        obj, vlm_part = soft_object(inst, cfg, no_vlm)
        label, conf = obj['label'], obj['conf']
        extra = prior_features(obj, K, sigma) if cfg.extra_dim else np.zeros((K, 0))
        extra = _prefix(extra, group_prefix)
        prev = []
        for g, j in enumerate(rng.permutation(len(envs))):
            e = envs[j]
            tact, hist = grasp_features(npz, e['env'])
            broke, lo, up, fmax = sustained_damage(npz['fn'][:, e['env'], 0], inst['F_thr'])
            rows = []
            if fmax > .05:
                rows.append(dict(region=0, broke=broke, lower=max(lo, 1e-3), upper=up if broke else np.inf,
                                 max_force=fmax, hist=hist))
                counts['broke' if broke else 'survived'] += 1
            counts['dropped'] += int(not e['success'])
            arc = prev[-max_cards:]
            base = B.posterior_stats(obj['vlm'], obj['vlm_object'], K, prev, **obj['bayes_kw'])
            cards = with_summary(np.concatenate([vlm_part, G, tact, extra], 1).astype(np.float32), arc, cfg)
            if rows:
                s = dict(obj=obj, rows=rows, cards=cards, base=base, archive=[archive_row(G, label, conf, r) for r in arc],
                         policy='sweep', scale=float(e['force_N']), grasp=g, arc_rows=list(prev))
                (val if inst['object'] in val_objs else train).append(s)
            prev = prev+rows
    info = dict(val_objects=sorted(val_objs), train_samples=len(train), val_samples=len(val), grasps=counts)
    return train, val, info
