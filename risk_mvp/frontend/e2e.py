"""End to end (task grasp-N, 5090): module A puts the hand on the object, module B (or a fixed force) holds it.

  module A   the grasp program risk_mvp/frontend/policies/agent_G.py (task G): noisy surface points -> finger set and
             wrist pose -> close until every finger touches. `snap` runs it on a few layouts of each object and keeps
             the first layout whose three force-controlled fingers (thumb, index, middle) all touch at the end of the
             close, written in snapshot.py's format (robot joints and targets, object pose, fingertip contacts in the
             object frame and their regions). The regions are the risk line's partition of that object (copied from
             its own snapshot, so Astra's region labels and the appearance manifest still match).
  module B   the risk line, unchanged: eval_seq.py from that snapshot. Each instance (hidden region thresholds, mass,
             friction drawn as in collect.py) is grasped --grasps times in a row by every method, each in its own env:
               fixed   no module B: module A's own forces, thumb 2 N, index and middle 1 N, every grasp
               prior   module B without update: Astra's labels -> log-normal belief -> risk allocator (damage <= 5 %,
                       no slip within mu_hat)
               bayes   module B: the same belief updated exactly (bayes_prior.py) with the censored outcomes of this
                       method's earlier grasps of the instance (broke in (L, U] / survived above F)
             success = lifted 5 cm and held 2 s, not dropped, not broken (episode.run_trial, DamageJudge).
`fixed` is added here, not in the risk line's code: the allocator run_trial builds is wrapped so that the mode
'fixed' returns the constant forces. Nothing of CensorFormer / CensorBayes is used.

  python risk_mvp/frontend/e2e.py snap --out outputs/risk_mvp/frontend_N/snapshots
  python risk_mvp/frontend/e2e.py seq --snapshots outputs/risk_mvp/frontend_N/snapshots --out outputs/risk_mvp/frontend_N/seq
Writes snapshots/<object>.json (+ summary.json); seq/episodes.jsonl, seq/e2e_summary.json, seq/e2e.txt, seq/e2e.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import api, harness as H  # noqa: E402
from risk_mvp.grasp import library as L  # noqa: E402

FINGERS = ('thumb', 'index', 'middle')
OBJECTS = ('012_strawberry', '015_peach', '014_lemon', 'paper_cup', 'glass_cup', 'teacup', '056_tennis_ball',
           '061_foam_brick', '005_tomato_soup_can', '018_plum', 'lightbulb', 'goose_egg_lying')
FIXED_N = dict(thumb=2., index=1., middle=1.)
METHODS = ('fixed', 'prior', 'bayes')


# ---------------------------------------------------------------- module A -> snapshot
def snapshot_from(cap: dict, e: int, oid: str, risk_snap: dict, part, fs: str, layout: int) -> dict:
    from risk_mvp.episode import safe_normal
    contacts = {}
    for f in FINGERS:
        p = np.asarray(cap['point_obj'][f][e], float)
        n = safe_normal(np.asarray(cap['normal_obj'][f][e], float), p)
        contacts[f] = dict(point_obj=p.tolist(), normal_obj=n.tolist(), fn=float(cap['fn'][f][e]),
                           region=int(part.region_of(p[None])[0]))
    return dict(object=oid, source='module A (risk_mvp/frontend/policies/agent_G.py)', finger_set=fs, layout=layout,
                k_regions=risk_snap['k_regions'], partition_seed=risk_snap['partition_seed'],
                partition_separate=risk_snap['partition_separate'],
                q=cap['q'][e].tolist(), target=cap['target'][e].tolist(), kp=cap['kp'][e].tolist(),
                obj_pos_file=cap['obj_pos_file'][e].tolist(), obj_quat=cap['obj_quat'][e].tolist(),
                obj_center=cap['obj_center'][e].tolist(), contacts=contacts,
                touching_after_settle={f: True for f in FINGERS})


def capture(sc) -> dict:
    from risk_mvp.scene import cpu
    c = sc.finger_contacts()
    center, R = sc.object_pose()
    E = sc.E
    return dict(q=sc.q().copy(), target=sc.target.copy(), kp=sc.kp_env.copy(),
                obj_pos_file=cpu(sc.obj.get_pos()).reshape(E, 3), obj_quat=cpu(sc.obj.get_quat()).reshape(E, 4),
                obj_center=center.copy(),
                point_obj={f: np.einsum('eji,ej->ei', R, c[f]['point']-center) for f in FINGERS},
                normal_obj={f: np.einsum('eji,ej->ei', R, c[f]['normal']) for f in FINGERS},
                fn={f: c[f]['fn'].copy() for f in FINGERS},
                touch={f: c[f]['has'] & (c[f]['fn'] > .05) for f in FINGERS})


def cmd_snap(a):
    from risk_mvp.appearance import canonical_partition
    policy = H.load_policy(a.policy)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for oid in a.objects:
        split = 'train' if oid in H.SPLITS['train'] else 'holdout' if oid in H.SPLITS['holdout'] else 'extra'
        seed = H.SPLIT_SEED[split]
        risk_path = a.risk_snapshots/f'{oid}.json'
        if not risk_path.exists():
            summary[oid] = dict(error=f'no risk-line snapshot {risk_path} (its partition is needed)')
            print(oid, summary[oid], flush=True)
            continue
        risk_snap = json.loads(risk_path.read_text())
        part, pinfo = canonical_partition(oid, a.risk_snapshots)
        lays = H.layouts(oid, a.layouts, seed)
        runner = H.SimRunner(oid, lays, backend=a.backend, hold='plan')
        plans = {}
        for l in lays:
            e = l['layout']
            obs = api.observe(runner.centers[e], L.world_verts(runner.hull, l['yaw_deg']),
                              H.rng_for(seed, oid, e, 'obs', 0), attempt=0)
            p, err = api.validate(policy.plan(obs))
            if p is not None:
                p['center_meas'] = obs['center']
                plans[e] = p
        caps = {}

        def hook(fs, envs, phase):
            if phase == 'close':
                caps[fs] = (envs, capture(runner.sc))
        rows = runner.run(plans, on_phase_end=hook)
        chosen = None
        for e in sorted(plans):
            fs = plans[e]['finger_set']
            envs, cap = caps.get(fs, ([], None))
            if cap is None or e not in envs or rows[e].get('pre_touch'):
                continue
            if all(cap['touch'][f][e] for f in FINGERS):
                chosen = snapshot_from(cap, e, oid, risk_snap, part, fs, e)
                chosen['module_a_outcome_at_plan_force'] = H.outcome_of(rows[e])
                chosen['partition_fingerprint'] = pinfo['fingerprint']
                break
        if chosen is None:
            summary[oid] = dict(error=f'no layout of {a.layouts} ended the close with thumb, index and middle touching')
        else:
            (a.out/f'{oid}.json').write_text(json.dumps(chosen, indent=1)+'\n')
            summary[oid] = dict(layout=chosen['layout'], finger_set=chosen['finger_set'],
                                regions={f: chosen['contacts'][f]['region'] for f in FINGERS},
                                touch_N={f: round(chosen['contacts'][f]['fn'], 3) for f in FINGERS},
                                module_a_outcome_at_plan_force=chosen['module_a_outcome_at_plan_force'])
        print(oid, json.dumps(summary[oid]), flush=True)
        (a.out/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
        del runner
    print('WROTE', a.out)


# ---------------------------------------------------------------- module B (risk line) from the snapshots
class FixedAllocator:
    """Stands in for allocator.Allocator in mode 'fixed': module A's own forces, whatever the load."""

    def solve(self, **kw):
        return dict(finger_normal=dict(FIXED_N), feasible=True, eq_slack=0., risk_slack=0.)


def install_fixed():
    from risk_mvp import episode as EP
    if getattr(EP, '_e2e_fixed', False):
        return
    real = EP.Allocator

    def make(contacts, n_regions, mode='risk', **kw):
        return FixedAllocator() if mode == 'fixed' else real(contacts, n_regions, mode=mode, **kw)
    EP.Allocator = make
    EP._e2e_fixed = True


def summarise(rows, methods):
    G = max(r['grasp'] for r in rows)+1
    objs = list(dict.fromkeys(r['object'] for r in rows))
    S = dict(n=len(rows), grasps=G, objects=objs, methods={})
    for m in methods:
        rm = [r for r in rows if r['method'] == m]
        S['methods'][m] = dict(
            overall={k: float(np.mean([r[k] for r in rm])) for k in ('success', 'broke', 'dropped')},
            by_grasp={k: [float(np.mean([r[k] for r in rm if r['grasp'] == g])) for g in range(G)]
                      for k in ('success', 'broke', 'dropped')},
            by_object={o: {k: float(np.mean([r[k] for r in rm if r['object'] == o])) for k in ('success', 'broke', 'dropped')}
                       for o in objs},
            by_object_first_last={o: dict(first=float(np.mean([r['success'] for r in rm if r['object'] == o and r['grasp'] == 0])),
                                          last=float(np.mean([r['success'] for r in rm if r['object'] == o and r['grasp'] == G-1])))
                                  for o in objs})
    return S


def report(S) -> str:
    ms = list(S['methods'])
    G = S['grasps']
    out = [f'{len(S["objects"])} objects, {G} grasps per instance; success = held and not broken',
           f'{"":8s} {"success":>8s} {"broke":>7s} {"dropped":>8s} | success by grasp 1..{G}']
    for m in ms:
        d = S['methods'][m]
        out.append(f'{m:8s} {d["overall"]["success"]:8.0%} {d["overall"]["broke"]:7.0%} {d["overall"]["dropped"]:8.0%} | '
                   + ' '.join(f'{v:4.0%}' for v in d['by_grasp']['success']))
    out.append('per object: success (broke, dropped), first grasp -> last grasp success')
    for o in S['objects']:
        out.append(f'  {o:22s} ' + ' | '.join(
            f'{m} {S["methods"][m]["by_object"][o]["success"]:4.0%} ({S["methods"][m]["by_object"][o]["broke"]:.0%}, '
            f'{S["methods"][m]["by_object"][o]["dropped"]:.0%}) {S["methods"][m]["by_object_first_last"][o]["first"]:.0%}'
            f'->{S["methods"][m]["by_object_first_last"][o]["last"]:.0%}' for m in ms))
    return '\n'.join(out)


def plot(S, path):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = dict(fixed='#6b6b6b', equal='#b3b3b3', tactile='#8a5cd1', prior='#f2a600', bayes='#257de0',
               censorbayes='#d03b3b', censorbayes_prior='#f08c8c', oracle='#1d7a46')
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(1, S['grasps']+1)
    for ax, k, t in zip(axs, ('success', 'broke', 'dropped'), ('held and not broken', 'broke', 'dropped')):
        for m, d in S['methods'].items():
            ax.plot(x, d['by_grasp'][k], 'o-', ms=3, lw=1.5, color=col.get(m), label=m)
        ax.set_xlabel('grasp of the same object instance')
        ax.set_title(t, fontsize=9, loc='left')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', color='#e6e6e6')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------- CensorBayes (the risk line's learned risk model)
CB_SIGMA = .5


def cb_train(a):
    """Train CensorBayes as the risk line does (train_risk.py --data multi --no-geometry --model censorbayes, no touch
    probe): base prior = per-group constants fitted to the censored outcomes, M prior networks on top, the familiarity
    fallback. Training objects: multi_data.SPLIT's train objects of the four groups (plum, lightbulb, goose egg and the
    sesame ring held out). --base handwritten: the networks correct the handwritten prior instead (install_hw_base).
    Saves the whole ensemble (torch.save, pickled)."""
    import torch
    from risk_mvp import censor_bayes as CB, multi_data as MD
    from risk_mvp.risk_model import GEOM_DIM, N_LABELS, TACT_DIM
    from risk_mvp.train_risk import DEVICE, drop_geometry
    cfg = MD.multi_config()
    train_s, val_s, info = MD.build(None, a.appearance, cfg, seed=a.seed)
    drop_geometry(train_s, cfg)
    print('data:', json.dumps(info), flush=True)
    tact0 = N_LABELS+1+cfg.text_dim+GEOM_DIM
    prior_col = tact0+TACT_DIM+len(MD.GROUPS)+4
    grp = CB.fit_restricted(train_s, 'grp', tact0, prior_col, seed=a.seed, log=print)
    gp = grp.group_prior_dict()
    print('group priors (censored fit):', json.dumps(gp), flush=True)
    if a.base == 'handwritten':
        install_hw_base()
        gp[HW_BASE] = True
        print('base prior: the handwritten prior (bayes_prior.prior_params) of every sample', flush=True)
    ens = CB.train(train_s, gp, members=a.members, steps=a.steps, seed=a.seed, lam=.01, device=str(DEVICE), log=print)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ensemble=ens, group_priors=gp, data=info, members=a.members, steps=a.steps, seed=a.seed,
                    base=a.base), a.out)
    print(f'familiarity tau {ens.tau:.3f}; WROTE {a.out}')


HW_BASE = '_handwritten_base'      # key in the group-prior dict: correct the handwritten prior, not the group prior
HW_KMAX = 32                       # regions padded to this in the per-sample base vector


def install_hw_base():
    """CensorBayes with the handwritten prior as its starting point (train-cb --base handwritten). The networks learn
    corrections to each sample's handwritten prior (bayes_prior.prior_params: Astra's safe-force range, x.45 on a
    fragile region, x1.4 on a strong one; the soft objects' population prior) instead of to the group prior, and the
    familiarity fallback returns to it, so an untrained or unsure model IS the handwritten 'bayes' method. Patches
    censor_bayes.group_vec / base_params (risk_mvp/censor_bayes.py is not edited); only a group-prior dict carrying
    HW_BASE switches, so models trained with the group prior are unchanged."""
    from risk_mvp import bayes_prior as BP, censor_bayes as CB
    import torch
    if getattr(CB, '_e2e_hw', False):
        return
    real_vec, real_base = CB.group_vec, CB.base_params

    def group_vec(s, gpri):
        if not gpri.get(HW_BASE):
            return real_vec(s, gpri)
        obj = s['obj']
        k = len(obj['label'])
        if k > HW_KMAX:
            raise ValueError(f'{k} regions > HW_KMAX {HW_KMAX}')
        mu_s, sd_s, mu_d, sd_d = BP.prior_params(obj.get('vlm') or {}, obj.get('vlm_object') or {}, k,
                                                 **(obj.get('bayes_kw') or {}))
        if obj.get('prior_median_N'):                     # soft objects: the population prior
            mu_s, sd_s = float(np.log(obj['prior_median_N'])), float(obj['prior_sigma'])
        pad = HW_KMAX-k
        return [float(mu_s), float(sd_s)]+list(np.pad(mu_d, (0, pad)))+list(np.pad(sd_d, (0, pad), constant_values=1.))

    def base_params(gp, K):
        if gp.shape[1] == 3:
            return real_base(gp, K)
        return gp[:, 0], gp[:, 1], gp[:, 2:2+K], gp[:, 2+HW_KMAX:2+HW_KMAX+K]
    CB.group_vec, CB.base_params = group_vec, base_params
    CB._e2e_hw = True


def group_of(oid: str) -> str:
    from risk_mvp import multi_data as MD
    for g, sp in MD.SPLIT.items():
        if oid in sp['train']+sp['heldout']:
            return g
    raise KeyError(f'{oid} is in no multi_data group')


def cb_samples(recs, oid, settle, archives):
    """CensorBayes samples for live instances, built like multi_data / collect_data.build builds the training ones:
    region cards = [Astra labels, geometry (zeroed: --no-geometry), settle touch (no probe), group one-hot + prior
    features, archive summary]; arc_rows = this env's earlier grasps (exact update)."""
    from risk_mvp import collect_data as CD, multi_data as MD
    from risk_mvp.risk_model import GEOM_DIM
    cfg = MD.multi_config()
    g = group_of(oid)
    onehot = np.eye(len(MD.GROUPS))[MD.GROUPS.index(g)]
    out = []
    for rec, (tact, hist, fr), arc in zip(recs, settle, archives):
        obj, vlm_part, extra = CD.instance_obj(rec, oid, cfg, CB_SIGMA)
        obj['group'] = g
        k = vlm_part.shape[0]
        base = np.concatenate([vlm_part, np.zeros((k, GEOM_DIM)), tact, CD._prefix(extra, onehot)], 1).astype(np.float32)
        out.append(dict(obj=obj, cards=CD.with_summary(base, arc, cfg), rows=[], arc_rows=list(arc)))
    return out


NOUPDATE = '#noupdate'
CB_SLOTS = dict(censorbayes='model', censorbayes_prior='model_novlm')     # e2e method -> eval_seq method


DUMP = None        # seq --dump-cards: {'path', 'models': [(name, ensemble)], 'tact_mean': {group: (TACT_DIM,)}}
Z5 = 1.645


def _belief(mu_s, sd_s, mu_d, sd_d):
    """Per-region prior log threshold = s + d_r ~ N(mu_s + mu_d, sd_s^2 + sd_d^2): median, sd, 5% quantile (N)."""
    m = np.asarray(mu_s+mu_d, float)
    sd = np.sqrt(np.asarray(sd_s, float)**2+np.asarray(sd_d, float)**2)
    return dict(median_N=np.exp(m).round(3).tolist(), sd_log=sd.round(3).tolist(), q5_N=np.exp(m-Z5*sd).round(3).tolist())


def dump_cards(model, recs, oid, settle):
    """Task T: the live region cards of the first grasp and what each model believes from them (no update), with
    ablations of the inputs of the first model; appended to DUMP['path'] as one JSON line per instance."""
    import torch
    from risk_mvp import bayes_prior as BP, multi_data as MD
    from risk_mvp.risk_model import GEOM_DIM, N_LABELS, TACT_DIM
    cfg = MD.multi_config()
    t0 = N_LABELS+1+cfg.text_dim+GEOM_DIM
    g = group_of(oid)
    samples = cb_samples(recs, oid, settle, [[] for _ in recs])
    K = samples[0]['cards'].shape[0]

    def ablate(fn):
        out = []
        for smp in samples:
            c = smp['cards'].copy()
            fn(c)
            out.append(dict(smp, cards=c))
        return out

    def no_tact(c):
        c[:, t0:t0+TACT_DIM] = 0.

    def train_tact(c):                        # touched regions get the training group's mean touch reading
        on = c[:, t0+1] > 0
        c[on, t0:t0+TACT_DIM] = DUMP['tact_mean'][g]

    def no_text(c):
        c[:, N_LABELS+1:N_LABELS+1+cfg.text_dim] = 0.
    runs = [(name, ens, samples) for name, ens in [('S', model)]+DUMP['models']]
    runs += [('S_no_touch', model, ablate(no_tact)), ('S_train_touch', model, ablate(train_tact)),
             ('S_no_text', model, ablate(no_text))]
    res = {}
    with torch.device('cpu'):
        for name, ens, smp in runs:
            mu_s, sd_s, mu_d, sd_d, _, w = ens.params(smp, K)
            res[name] = [dict(_belief(mu_s[b].item(), sd_s[b].item(), mu_d[b].numpy(), sd_d[b].numpy()),
                              trust=round(w[b].item(), 3)) for b in range(len(smp))]
    with open(DUMP['path'], 'a') as f:
        for b, (rec, (tact, _, fr)) in enumerate(zip(recs, settle)):
            hw = _belief(*BP.prior_params(rec['vlm'], rec['vlm_object'], K))
            row = dict(object=oid, group=g, env=b, condition=rec.get('condition'), mass_kg=rec.get('mass_kg'),
                       thresholds_N=np.round(rec['thresholds_N'], 3).tolist(), finger_region=fr,
                       vlm=rec['vlm'], vlm_object=rec['vlm_object'], touch=np.round(tact, 4).tolist(),
                       train_touch_mean=np.round(DUMP['tact_mean'][g], 4).tolist(), handwritten=hw,
                       models={name: r[b] for name, r in res.items()})
            f.write(json.dumps(row, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))+'\n')
    print(f'  dumped cards of {oid} ({len(recs)} instances)', flush=True)


def train_touch_stats():
    """{group: mean touch features (TACT_DIM,) of the touched regions in the training cards}, and a summary."""
    from risk_mvp import multi_data as MD
    from risk_mvp.risk_model import GEOM_DIM, N_LABELS, TACT_DIM
    cfg = MD.multi_config()
    train_s, _, _ = MD.build(None, ROOT/'outputs/risk_mvp/appearance', cfg, seed=0)
    t0 = N_LABELS+1+cfg.text_dim+GEOM_DIM
    by = {}
    for smp in train_s:
        c = smp.get('cards_base', smp['cards'])[:, t0:t0+TACT_DIM]
        by.setdefault(smp['obj']['group'], []).append(c[c[:, 1] > 0])
    mean, stats = {}, {}
    for g, cs in by.items():
        c = np.concatenate(cs)
        mean[g] = c.mean(0)
        stats[g] = dict(n=len(c), mean=c.mean(0).round(4).tolist(), std=c.std(0).round(4).tolist(),
                        p5=np.percentile(c, 5, 0).round(4).tolist(), p95=np.percentile(c, 95, 0).round(4).tolist())
    return mean, stats


def convex_hazard(H):
    """The allocator reads a hazard curve as the max of its affine pieces (allocator.pwl_from_hazard), which is right
    only for a convex curve. CensorBayes' curve (censor_bayes.hazard_on_grid) is not convex: it is a staircase on its
    own grid and saturates far out, and a flat saturated piece extended to small forces reads as a ~20 hazard
    everywhere (the allocator then finds no feasible force). Made convex like bayes_prior.hazard: non-decreasing
    slopes, from H(0) = 0; never below the curve, i.e. at least as cautious."""
    from risk_mvp.allocator import GRID_N
    H = np.asarray(H, float)
    dg = np.diff(GRID_N)
    slope = np.maximum.accumulate(np.maximum(np.diff(H, axis=-1), 0)/dg, axis=-1)
    return np.concatenate([np.zeros(H.shape[:-1]+(1,)), np.cumsum(slope*dg, axis=-1)], -1)


def install_censorbayes():
    """eval_seq's method 'model' runs CensorBayes when --model names a train-cb file; its slot 'model_novlm' runs it
    without the update (every grasp from the prior: the earlier grasps are not passed) when --model-novlm names the
    same file with '#noupdate' appended."""
    from risk_mvp import eval_seq as ES
    if getattr(ES, '_e2e_cb', False):
        return
    real_load, real_hazard = ES.load_model, ES.model_hazard

    def load(path):
        import torch
        noupdate = str(path).endswith(NOUPDATE)
        path = Path(str(path)[:-len(NOUPDATE)]) if noupdate else path
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(ck, dict) and 'ensemble' in ck:
            ens = ck['ensemble']
            if ens.gpri.get(HW_BASE):
                install_hw_base()
            # on the CPU (a few dozen samples per grasp); Genesis makes CUDA torch's default device, so hazard()
            # runs under an explicit CPU device context
            ens.device = 'cpu'
            ens.nets = [n.to('cpu').eval() for n in ens.nets]
            ens.F, ens.loo = ens.F.to('cpu'), ens.loo.to('cpu')
            return ens, 'censorbayes_noupdate' if noupdate else 'censorbayes', False
        return real_load(path)

    def hazard(model, cfg, no_vlm, recs, oid, G, settle, archives, sigma):
        if cfg not in ('censorbayes', 'censorbayes_noupdate'):
            return real_hazard(model, cfg, no_vlm, recs, oid, G, settle, archives, sigma)
        if cfg == 'censorbayes_noupdate':
            archives = [[] for _ in recs]
        if DUMP and cfg == 'censorbayes' and not any(archives):
            dump_cards(model, recs, oid, settle)
        import torch
        with torch.device('cpu'):
            H = model.hazard(cb_samples(recs, oid, settle, archives), G.shape[0]).cpu().numpy()
        return convex_hazard(H)
    ES.load_model, ES.model_hazard = load, hazard
    ES._e2e_cb = True


def set_strength(items):
    """items 'category=lo,hi' (N): the damage-threshold range instances of that category are drawn from, for this
    run only (risk_mvp/objects.py is not edited). Returns {category: [old, new]}."""
    from risk_mvp import objects as O
    changed = {}
    for it in items or []:
        cat, rng = it.split('=')
        lo, hi = (float(x) for x in rng.split(','))
        if cat not in O.CATEGORIES:
            raise SystemExit(f'unknown category {cat!r}: {sorted(O.CATEGORIES)}')
        if not 0 < lo < hi:
            raise SystemExit(f'bad range {it!r}')
        changed[cat] = [list(O.CATEGORIES[cat]), [lo, hi]]
        O.CATEGORIES[cat] = (lo, hi)
    return changed


def cmd_seq(a, rest):
    from risk_mvp import eval_seq as ES
    install_fixed()
    strength = set_strength(a.strength)
    for c, (old, new) in strength.items():
        print(f'damage-threshold range of {c}: {old} -> {new} N (this run only)', flush=True)
    ES.summarise = lambda out, max_rot_deg: (_ for _ in ()).throw(SystemExit(0))   # e2e summarises itself
    methods = [CB_SLOTS.get(m, m) for m in a.methods]
    if set(CB_SLOTS) & set(a.methods):
        if not a.censorbayes:
            raise SystemExit('methods censorbayes / censorbayes_prior need --censorbayes <file from e2e.py train-cb>')
        install_censorbayes()
        if a.dump_cards:
            global DUMP
            from risk_mvp import eval_seq as ES_
            mean, stats = train_touch_stats()
            (a.out/'train_touch.json').write_text(json.dumps(stats, indent=1)+'\n')
            DUMP = dict(path=a.out/'cards.jsonl', tact_mean=mean,
                        models=[(Path(p).stem, ES_.load_model(p)[0]) for p in a.dump_compare])
            DUMP['path'].unlink(missing_ok=True)
        if 'censorbayes' in a.methods:
            rest = [*rest, '--model', str(a.censorbayes)]
        if 'censorbayes_prior' in a.methods:
            rest = [*rest, '--model-novlm', str(a.censorbayes)+NOUPDATE]
    argv = ['eval_seq.py', '--snapshots', str(a.snapshots), '--out', str(a.out), '--methods', *methods,
            '--objects', *a.objects, '--instances', str(a.instances), '--grasps', str(a.grasps), *rest]
    old, sys.argv = sys.argv, argv
    try:
        ES.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    finally:
        sys.argv = old
    rows = [json.loads(l) for l in open(a.out/'episodes.jsonl') if l.strip()]
    back = {v: k for k, v in CB_SLOTS.items()}
    for r in rows:
        r['method'] = back.get(r['method'], r['method'])
    S = summarise(rows, [m for m in a.methods if any(r['method'] == m for r in rows)])
    S['skipped'] = sorted(set(a.objects)-set(S['objects']))
    S['strength_override'] = strength
    (a.out/'e2e_summary.json').write_text(json.dumps(S, indent=1)+'\n')
    text = report(S)+(f'\nskipped: {S["skipped"]}' if S['skipped'] else '')
    (a.out/'e2e.txt').write_text(text+'\n')
    print(text)
    plot(S, a.out/'e2e.png')
    print('WROTE', a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snap')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--policy', default=str(ROOT/'risk_mvp/frontend/policies/agent_G.py'))
    s.add_argument('--risk-snapshots', type=Path, default=ROOT/'outputs/risk_mvp/snapshots')
    s.add_argument('--objects', nargs='*', default=list(OBJECTS))
    s.add_argument('--layouts', type=int, default=8)
    s.add_argument('--backend', default='gpu')
    c = sub.add_parser('train-cb', help='train CensorBayes (the risk line\'s learned risk model), no touch probe')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--appearance', type=Path, default=ROOT/'outputs/risk_mvp/appearance')
    c.add_argument('--members', type=int, default=5)
    c.add_argument('--steps', type=int, default=6000)
    c.add_argument('--base', choices=('group', 'handwritten'), default='group',
                   help='prior the networks correct: the group prior (as the risk line) or the handwritten prior')
    c.add_argument('--seed', type=int, default=0)
    q = sub.add_parser('seq', help='extra arguments are passed to eval_seq.py')
    q.add_argument('--snapshots', type=Path, required=True)
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--objects', nargs='*', default=list(OBJECTS))
    q.add_argument('--methods', nargs='*', default=list(METHODS))
    q.add_argument('--instances', type=int, default=8)
    q.add_argument('--grasps', type=int, default=6)
    q.add_argument('--censorbayes', type=Path, default=None, help='file from train-cb (for the method censorbayes)')
    q.add_argument('--dump-cards', action='store_true',
                   help='task T: write the first-grasp region cards and the beliefs from them to OUT/cards.jsonl')
    q.add_argument('--dump-compare', nargs='*', default=[], help='more train-cb files whose beliefs to dump')
    q.add_argument('--strength', nargs='*', default=[], metavar='CATEGORY=LO,HI',
                   help='damage-threshold range (N) of a category for this run, e.g. glass=10,30 porcelain=15,40')
    a, rest = ap.parse_known_args()
    if a.cmd in ('snap', 'train-cb'):
        if rest:
            ap.error(f'unknown arguments {rest}')
        (cmd_snap if a.cmd == 'snap' else cb_train)(a)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        cmd_seq(a, rest)


if __name__ == '__main__':
    main()
