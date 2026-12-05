"""The four object groups in one risk-model dataset (one CensorFormer trained on all of them, tested per group).

  group       objects (train | held out)                                  data
  local       strawberry, peach, lemon | plum                             collect.py   (outputs/risk_mvp/collect)
  fragile     paper cup, glass tumbler, teacup | light bulb              collect.py   (outputs/risk_mvp/collect_v2)
  hard        tennis ball, foam brick, tomato soup can | goose egg (lying)  collect.py   (outputs/risk_mvp/collect_v2)
  deformable  breads: cinnamon roll, braid, kaiser | sesame ring         soft_collect (outputs/risk_mvp/soft_collect_b1)

Every sample's region cards carry the group's one-hot in front of the extra features: the touch features and the
geometry mean different things in the rigid and the soft data (tangential/normal ratio vs felt stiffness; region
partition vs whole-object size), and the group tells the model which. Validation = the held-out objects of every
group, so the report is "how well does the belief generalise to an unseen object of this kind".

  python risk_mvp/train_risk.py --data multi --out outputs/risk_mvp/risk_multi            (--residual: Bayes backbone)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from risk_mvp.collect_data import EXTRA_DIM
from risk_mvp.risk_model import RiskConfig

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('local', 'fragile', 'hard', 'deformable')
SPLIT = {
    'local': dict(train=['012_strawberry', '015_peach', '014_lemon'], heldout=['018_plum'], source='collect'),
    'fragile': dict(train=['paper_cup', 'glass_cup', 'teacup'], heldout=['lightbulb'], source='collect2'),
    'hard': dict(train=['056_tennis_ball', '061_foam_brick', '005_tomato_soup_can'], heldout=['goose_egg_lying'],
                 source='collect2'),
    'deformable': dict(train=['bread_cinnamon_roll', 'bread_braid', 'bread_kaiser'],
                       heldout=['bread_sesame_ring'], source='soft'),
}
DIRS = dict(collect=ROOT/'outputs/risk_mvp/collect', collect2=ROOT/'outputs/risk_mvp/collect_v2',
            soft=ROOT/'outputs/risk_mvp/soft_collect_b1')


def multi_config(**kw) -> RiskConfig:
    return RiskConfig(extra_dim=EXTRA_DIM+len(GROUPS), **kw)


def _build(sequential, appearance, cfg, dirs=None, seed=0, no_group=False, probe_rho=None, **kw):
    from risk_mvp import collect_data as CD
    from risk_mvp import soft_data as SD
    dirs = {**DIRS, **(dirs or {})}
    train, val, info = [], [], {}
    for gi, g in enumerate(GROUPS):
        sp = SPLIT[g]
        onehot = np.zeros(len(GROUPS)) if no_group else np.eye(len(GROUPS))[gi]   # no_group: ablation
        if not Path(dirs[sp['source']]).exists():
            info[g] = f"missing {dirs[sp['source']]}"
            continue
        if sp['source'] == 'soft':
            fn = SD.build_sequential if sequential else SD.build
            tr, va, inf = fn(dirs['soft'], None, cfg, seed=seed, val_objects=sp['heldout'],
                             objects=sp['train']+sp['heldout'], group_prefix=onehot, **kw)
        else:
            fn = CD.build_sequential if sequential else CD.build
            tr, va, inf = fn(dirs[sp['source']], appearance, cfg, seed=seed, val_objects=sp['heldout'],
                             objects=sp['train']+sp['heldout'], group_prefix=onehot, probe_rho=probe_rho, **kw)
        for s in tr+va:
            s['obj']['group'] = g
        train += tr
        val += va
        info[g] = dict(train_samples=len(tr), val_samples=len(va), heldout=sp['heldout'])
    return train, val, info


def build(collect_dir=None, appearance=ROOT/'outputs/risk_mvp/appearance', cfg: RiskConfig = None, seed: int = 0,
          dirs=None, max_rot_deg: float = 20., n_archive=None, val_objects=None, no_vlm: bool = False,
          keep_novlm: bool = False, no_group: bool = False, probe_rho=None, **_):
    return _build(False, appearance, cfg or multi_config(), dirs, seed, no_group, probe_rho, max_rot_deg=max_rot_deg, n_archive=n_archive,
                  no_vlm=no_vlm, keep_novlm=keep_novlm)


def build_sequential(collect_dir=None, appearance=ROOT/'outputs/risk_mvp/appearance', cfg: RiskConfig = None,
                     seed: int = 0, dirs=None, max_rot_deg: float = 20., val_objects=None, no_vlm: bool = False,
                     keep_novlm: bool = False, no_group: bool = False, probe_rho=None, **_):
    return _build(True, appearance, cfg or multi_config(residual=True), dirs, seed, no_group, probe_rho, max_rot_deg=max_rot_deg,
                  no_vlm=no_vlm, keep_novlm=keep_novlm)
