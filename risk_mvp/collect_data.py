"""Risk-model samples from collect.py episodes (same dicts as synthetic.World.samples, so synthetic.collate,
the model and the loss are unchanged).

Per episode (one grasp of one instance), the query is every region of the object:
  region card   Astra's label for the variant this instance shows (one-hot) and confidence (0 where the
                region was not visible or not answered), a fixed hashed bag-of-words embedding of Astra's
                reason, the region geometry (Partition.features from the appearance manifest), and tactile
                features of the finger on that region during the settle phase (tangential/normal ratio,
                fraction of ticks in contact, 0)
  force history the region force during the settle phase (0.25 s at the start force, never judged, the same
                for every data policy), resampled to HIST_LEN. Deliberately not the allocation targets: the
                oracle's targets are the thresholds minus a margin and would leak the answer.
  labels        the episode's archive rows (touched regions): survived above L, or broke in (L, U]
  archive cards rows from OTHER grasps of the same instance (random subset of 0..10, or a fixed number)

Episodes whose object turned more than --max-rot-deg in the hand are dropped: their fingers no longer sit on
the snapshot regions the forces are booked to. Train / validation split by instance.
"""
from __future__ import annotations

import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from risk_mvp import probe as PR
from risk_mvp.risk_model import GEOM_DIM, HIST_LEN, N_LABELS, TACT_DIM, RiskConfig

PRIOR_DIM = 6      # object strength one-hot (3), log object median, log prior median of the region, prior sigma
SUMMARY_DIM = 5    # this region's own archive: any survival, log max survived force, any break, log min break
                   # upper bound, log max break lower bound
EXTRA_DIM = PRIOR_DIM+SUMMARY_DIM


def collect_config(**kw) -> RiskConfig:
    return RiskConfig(extra_dim=EXTRA_DIM, **kw)


def archive_summary(rows, k: int) -> np.ndarray:
    """(k, SUMMARY_DIM) per-region digest of the archive rows. The archive cards carry only the region's
    geometry, so the model had to match cards to regions by geometry; on an unseen object that failed
    (held-out 065-d: 10 breaks of the thumb region at 1.87 N and the model kept pressing 2 N)."""
    S = np.zeros((k, SUMMARY_DIM))
    for row in rows:
        r = row['region']
        if row['broke']:
            lu, ll = np.log(max(row['upper'], 1e-3)), np.log(max(row['lower'], 1e-3))
            S[r, 3] = lu if S[r, 2] == 0 else min(S[r, 3], lu)
            S[r, 4] = ll if S[r, 2] == 0 else max(S[r, 4], ll)
            S[r, 2] = 1.
        else:
            ll = np.log(max(row['lower'], 1e-3))
            S[r, 1] = ll if S[r, 0] == 0 else max(S[r, 1], ll)
            S[r, 0] = 1.
    return S


def with_summary(cards_base: np.ndarray, rows, cfg: RiskConfig) -> np.ndarray:
    """Region cards = base cards + the archive summary (only for configs that have its columns)."""
    if cfg.extra_dim < EXTRA_DIM:
        return cards_base
    return np.concatenate([cards_base, archive_summary(rows, cards_base.shape[0])], 1).astype(np.float32)


def prior_features(obj: dict, k: int, sigma: float = .5) -> np.ndarray:
    """(k, EXTRA_DIM): what the handwritten prior believes, so the model learns a correction to it
    (without it the model had to recover the absolute strength from geometry alone and did worse than the
    prior)."""
    from risk_mvp import prior as P
    if obj.get('prior_median_N'):                  # a fixed population prior (soft objects without a VLM answer)
        m = float(obj['prior_median_N'])
        return np.concatenate([np.tile(np.eye(N_LABELS)[1], (k, 1)), np.full((k, 1), np.log(m)),
                               np.full((k, 1), np.log(m)), np.full((k, 1), obj['prior_sigma'])], 1)
    lab = dict(object=obj['vlm_object'], regions=obj['vlm'])
    med, conf = P.region_medians(lab, k)
    o = obj['vlm_object'] or {}
    rng = o.get('safe_force_N')
    m_obj = float(np.sqrt(rng[0]*rng[1])) if rng and min(rng) > 0 else P.CLASS_MEDIAN_N.get(o.get('strength'), 3.2)
    onehot = np.eye(N_LABELS)[LABEL_ID.get(o.get('strength'), 1)]
    return np.concatenate([np.tile(onehot, (k, 1)), np.full((k, 1), np.log(m_obj)), np.log(med)[:, None],
                           (sigma*(1+(1-conf)))[:, None]], 1)

LABEL_ID = dict(fragile=0, normal=1, strong=2)
FINGERS = ('thumb', 'index', 'middle')
SETTLE_SAMPLES = 8          # collect.py keeps every 2nd tick; settle = 15 ticks


def text_embedding(text: str, dim: int) -> np.ndarray:
    """Fixed hashed bag-of-words vector (a stand-in for a frozen sentence encoder)."""
    words = [w for w in ''.join(c.lower() if c.isalnum() else ' ' for c in text).split() if len(w) > 2]
    if not words:
        return np.zeros(dim)
    v = np.mean([np.random.default_rng(zlib.crc32(w.encode())).normal(0, 1, dim) for w in words], 0)
    return v/max(np.linalg.norm(v), 1e-9)


def region_features(manifest_obj: dict) -> np.ndarray:
    """(K, 8) = regions.Partition.features from the manifest's partition json."""
    r = manifest_obj['regions']
    area = np.array(r['area'])[:, None]*1e4
    return np.concatenate([area, np.array(r['flatness'])[:, None], np.array(r['normal']),
                           np.array(r['centroid'])*100], 1)


def resample(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(n)
    return np.interp(np.linspace(0, len(x)-1, n), np.arange(len(x)), x)


def load_episodes(collect_dir: Path, max_rot_deg: float = 20.):
    collect_dir = Path(collect_dir)
    inst = json.loads((collect_dir/'instances.json').read_text())
    eps, traces = [], {}
    for f in sorted(collect_dir.glob('*.jsonl')):
        oid = f.stem
        tr = np.load(collect_dir/f'{oid}_traces.npz')
        traces[oid] = dict(region_F=tr['region_F'], fn=tr['fn'], ft=tr['ft'])
        for line in open(f):
            e = json.loads(line)
            if e['max_rot_deg'] <= max_rot_deg:
                eps.append(e)
    return eps, inst, traces


def instance_obj(rec: dict, oid: str, cfg: RiskConfig, sigma: float = .5, no_vlm: bool = False):
    """(obj dict, VLM part of the region cards (k, N_LABELS+1+text_dim), extra prior features) for one
    instance record (collect.py instances.json / eval). no_vlm: Astra's answers withheld (label normal,
    confidence 0, no reason, the object-agnostic class prior) - the 'without the VLM' ablation."""
    k = len(rec['thresholds_N'])
    label = np.full(k, LABEL_ID['normal'])
    conf = np.zeros(k)
    text = np.zeros((k, cfg.text_dim))
    vlm, vlm_object = ({}, {}) if no_vlm else (rec['vlm'], rec['vlm_object'])
    for r, v in vlm.items():
        r = int(r)
        label[r], conf[r] = LABEL_ID[v['label']], v['confidence']
        text[r] = text_embedding(v.get('reason', ''), cfg.text_dim)
    obj = dict(thr=np.array(rec['thresholds_N']), label=label, conf=conf, condition=rec['condition'], oid=oid,
               instance=rec.get('instance'), variant=rec['variant'], vlm=vlm, vlm_object=vlm_object)
    extra = prior_features(obj, k, sigma) if cfg.extra_dim else np.zeros((k, 0))   # summary added later
    return obj, np.concatenate([np.eye(N_LABELS)[label], conf[:, None], text], 1), extra


def settle_features(fn, ft, regF, finger_region: dict, k: int, probe: dict = None):
    """(tactile features (k, TACT_DIM), {region: force history}) from the settle phase of one grasp.
    fn, ft (T, 3) per finger and regF (T, K), sampled every 2nd tick from the start. probe: {region: scaled log
    stiffness reading} of the touch probe (probe.py), in the third column (0 without a probe)."""
    tact = np.zeros((k, TACT_DIM))
    for j, f in enumerate(FINGERS):
        r = finger_region[f]
        s_fn, s_ft = fn[:SETTLE_SAMPLES, j], ft[:SETTLE_SAMPLES, j]
        tact[r] = [np.mean(s_ft/np.maximum(s_fn, 1e-3)), np.mean(s_fn > .05), (probe or {}).get(r, 0.)]
    return tact, {r: resample(regF[:SETTLE_SAMPLES, r], HIST_LEN) for r in range(k)}


def archive_rows_of(episode_archive: list, hist: dict) -> list:
    """Label rows (as synthetic.World.grasp) from a DamageJudge archive."""
    rows = []
    for a in episode_archive:
        r = a['region']
        broke = a['outcome'] == 'broke'
        rows.append(dict(region=r, broke=broke, lower=max(a['lower_N'], 1e-3), upper=a['upper_N'] if broke else np.inf,
                         max_force=a['max_force_N'], hist=hist[r]))
    return rows


def _known(eps, inst):
    """Drop episodes whose instance record is missing (e.g. left over from an object whose asset was replaced and
    whose instances were not collected again); says which."""
    def ok(e):
        r = inst.get(e['object'])
        return r is not None and (e['instance'] in r if isinstance(r, dict) else 0 <= e['instance'] < len(r))
    bad = sorted({e['object'] for e in eps if not ok(e)})
    if bad:
        print('collect_data: no instance records, episodes skipped:', ', '.join(bad), flush=True)
    return [e for e in eps if ok(e)]


def build(collect_dir: Path, appearance: Path, cfg: RiskConfig = RiskConfig(), max_rot_deg: float = 20.,
          val_frac: float = .2, seed: int = 0, n_archive=None, sigma: float = .5, val_objects=None,
          no_vlm: bool = False, keep_novlm: bool = False, objects=None, group_prefix=None, probe_rho=None):
    """probe_rho: touch-probe readings (probe.py) with this stiffness-strength coupling (None: no probe).
    Returns (train samples, val samples, info). n_archive None: random 0..10 per sample.
    val_objects: hold these objects out entirely (generalisation to unseen objects) instead of a random
    val_frac of the instances. no_vlm: Astra's answers withheld from every card (ablation). keep_novlm: also
    store the cards and archive pool with Astra withheld (sample['alt']) for VLM dropout in training."""
    eps, inst, traces = load_episodes(collect_dir, max_rot_deg)
    if objects is not None:                       # only these objects (multi_data: one group of a collect dir)
        eps = [e for e in eps if e['object'] in set(objects)]
    eps = _known(eps, inst)
    manifest = json.loads((Path(appearance)/'manifest.json').read_text())
    rng = np.random.default_rng(seed)
    by_inst = defaultdict(list)
    for e in eps:
        by_inst[(e['object'], e['instance'])].append(e)
    keys = sorted(by_inst)
    perm = rng.permutation(len(keys))
    if val_objects:
        val_keys = {k for k in keys if k[0] in set(val_objects)}
    else:
        n_val = int(round(val_frac*len(keys)))
        val_keys = {keys[i] for i in perm[:n_val]}
    geom = {oid: region_features(m) for oid, m in manifest.items()}
    train, val = [], []
    for key in keys:
        oid, i = key
        rec = inst[oid][i]
        k = len(rec['thresholds_N'])
        obj, vlm_part, extra = instance_obj(rec, oid, cfg, sigma, no_vlm)
        if keep_novlm:
            obj_n, vlm_part_n, extra_n = instance_obj(rec, oid, cfg, sigma, True)
            extra_n = _prefix(extra_n, group_prefix)
        extra = _prefix(extra, group_prefix)
        G = geom[oid]
        if G.shape[0] != k:
            raise ValueError(f'{oid}: manifest has {G.shape[0]} regions, instances {k}')
        grasps = by_inst[key]
        rows_of, cards_of, cards_n_of = [], [], []
        for e in grasps:
            tr = traces[oid]
            t = e['trace_index']
            probe = (PR.readings(rec, oid, probe_rho, e['finger_region'].values(), t)
                     if probe_rho is not None else None)
            tact, hist = settle_features(tr['fn'][t].astype(float), tr['ft'][t].astype(float),
                                         tr['region_F'][t].astype(float), e['finger_region'], k, probe)
            cards_of.append(np.concatenate([vlm_part, G, tact, extra], 1).astype(np.float32))
            if keep_novlm:
                cards_n_of.append(np.concatenate([vlm_part_n, G, tact, extra_n], 1).astype(np.float32))
            rows_of.append(archive_rows_of(e['archive'], hist))
        for g in range(len(grasps)):
            pool = [row for h, rows in enumerate(rows_of) if h != g for row in rows]
            n = rng.integers(0, min(10, len(pool))+1) if n_archive is None else min(n_archive, len(pool))
            pick = rng.choice(len(pool), size=n, replace=False) if n else []
            arc = [archive_row(G, obj['label'], obj['conf'], pool[j]) for j in pick]
            s = dict(obj=obj, cards=with_summary(cards_of[g], [pool[j] for j in pick], cfg), cards_base=cards_of[g],
                     rows=rows_of[g], archive=arc, policy=grasps[g]['policy'], scale=grasps[g]['scale'],
                     arc_rows=[pool[j] for j in pick],           # the Bayes baseline sees the same archive
                     pool=[archive_row(G, obj['label'], obj['conf'], row) for row in pool],  # redrawn per batch
                     pool_rows=pool)
            if keep_novlm:
                s['alt'] = dict(cards_base=cards_n_of[g], cards=with_summary(cards_n_of[g], [pool[j] for j in pick], cfg),
                                pool=[archive_row(G, obj_n['label'], obj_n['conf'], row) for row in pool])
            (val if key in val_keys else train).append(s)
    info = dict(episodes=len(eps), instances=len(keys), val_instances=len(val_keys),
                train_samples=len(train), val_samples=len(val))
    return train, val, info


def _prefix(extra, group_prefix):
    """multi_data: the object group's one-hot in front of the extra features (prior, then archive summary)."""
    if group_prefix is None:
        return extra
    return np.concatenate([np.tile(np.asarray(group_prefix, float), (extra.shape[0], 1)), extra], 1)


def archive_row(G, label, conf, row) -> np.ndarray:
    r = row['region']
    up = row['upper'] if row['broke'] else 0.
    return np.concatenate([G[r], np.eye(N_LABELS)[label[r]],
                           [conf[r], row['max_force']/10, float(row['broke']), np.log(max(row['lower'], 1e-3)),
                            np.log(up) if up else 0., float(not row['broke'])]]).astype(np.float32)


def prior_hazard(obj: dict, k: int, sigma: float = .5) -> np.ndarray:
    """The handwritten log-normal belief (prior.py) for this instance's variant, on the model's grid."""
    from risk_mvp import prior as P
    if obj.get('prior_median_N'):                  # a fixed population prior (soft objects without a VLM answer)
        return P.lognormal_hazard(np.full(k, float(obj['prior_median_N'])), np.full(k, float(obj['prior_sigma'])))
    lab = dict(object=obj['vlm_object'], regions=obj['vlm'])
    return P.hazard_from_label(lab, k, sigma=sigma)


assert GEOM_DIM == 8


def build_sequential(collect_dir: Path, appearance: Path, cfg: RiskConfig, max_rot_deg: float = 20.,
                     val_frac: float = .2, seed: int = 0, sigma: float = .5, val_objects=None,
                     no_vlm: bool = False, keep_novlm: bool = False, max_cards: int = 10, objects=None,
                     group_prefix=None, probe_rho=None):
    """Samples for the residual (Bayes-backbone) model, in closed-loop order: for grasp g of an instance the
    archive is the instance's earlier grasps 0..g-1 (as in eval_seq), the Bayes posterior of every region
    given those outcomes is precomputed (sample['base']), the archive cards are the last max_cards rows.
    sample['arc_rows'] keeps the rows for the Bayes comparison; sample['grasp'] = g."""
    from risk_mvp import bayes_prior as B
    eps, inst, traces = load_episodes(collect_dir, max_rot_deg)
    if objects is not None:
        eps = [e for e in eps if e['object'] in set(objects)]
    eps = _known(eps, inst)
    manifest = json.loads((Path(appearance)/'manifest.json').read_text())
    rng = np.random.default_rng(seed)
    by_inst = defaultdict(list)
    for e in eps:
        by_inst[(e['object'], e['instance'])].append(e)
    keys = sorted(by_inst)
    perm = rng.permutation(len(keys))
    if val_objects:
        val_keys = {k for k in keys if k[0] in set(val_objects)}
    else:
        val_keys = {keys[i] for i in perm[:int(round(val_frac*len(keys)))]}
    geom = {oid: region_features(m) for oid, m in manifest.items()}
    train, val = [], []
    for key in keys:
        oid, i = key
        rec = inst[oid][i]
        k = len(rec['thresholds_N'])
        G = geom[oid]
        variants = [(no_vlm,)] + ([(True,)] if keep_novlm and not no_vlm else [])
        built = {}
        for (nv,) in variants:
            obj, vlm_part, extra = instance_obj(rec, oid, cfg, sigma, nv)
            built[nv] = (obj, vlm_part, _prefix(extra, group_prefix))
        grasps = sorted(by_inst[key], key=lambda e: e['grasp'])
        prev_rows = []
        for g, e in enumerate(grasps):
            tr = traces[oid]
            t = e['trace_index']
            probe = (PR.readings(rec, oid, probe_rho, e['finger_region'].values(), t)
                     if probe_rho is not None else None)
            tact, hist = settle_features(tr['fn'][t].astype(float), tr['ft'][t].astype(float),
                                         tr['region_F'][t].astype(float), e['finger_region'], k, probe)
            rows = archive_rows_of(e['archive'], hist)
            arc = prev_rows[-max_cards:]
            out = {}
            for nv, (obj, vlm_part, extra) in built.items():
                base = B.posterior_stats(obj['vlm'], obj['vlm_object'], k, prev_rows)
                cards = with_summary(np.concatenate([vlm_part, G, tact, extra], 1).astype(np.float32), arc, cfg)
                out[nv] = dict(cards=cards, base=base,
                               archive=[archive_row(G, obj['label'], obj['conf'], r) for r in arc])
            main = out[no_vlm]
            s = dict(obj=built[no_vlm][0], rows=rows, policy=e['policy'], scale=e['scale'], grasp=g,
                     arc_rows=list(prev_rows), **main)
            if keep_novlm and not no_vlm:
                s['alt'] = out[True]
            (val if key in val_keys else train).append(s)
            prev_rows = prev_rows+rows
    info = dict(episodes=len(eps), instances=len(keys), val_instances=len(val_keys),
                train_samples=len(train), val_samples=len(val))
    return train, val, info
