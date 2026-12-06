"""Train the risk model and run the three step-6 self-checks.

  python risk_mvp/train_risk.py --data synthetic --out outputs/risk_mvp/risk_synth   (CPU, minutes)

Self-checks (validation set, labelled regions, error = |log(predicted median threshold / true threshold)|):
  (a) censored training vs open-book training (true thresholds as labels): the gap between them;
  (b) error with an archive of 0, 1, 2, 4, 6, 8, 10 cards;
  (c) objects whose VLM labels are systematically wrong: how much the prediction moves when the query
      region's VLM label is flipped fragile<->strong, with 0 vs 10 archive cards (should shrink with 10).
--data collect: episodes from collect.py (collect_data.py builds the same tensors), split by instance.
  python risk_mvp/train_risk.py --data collect --collect outputs/risk_mvp/collect \
      --appearance outputs/risk_mvp/appearance --out outputs/risk_mvp/risk_collect
  Compares the trained model with the handwritten log-normal prior from Astra's labels (prior.py) on the
  held-out instances: censored NLL and |log(predicted median / true threshold)| on the labelled regions,
  per condition (plain / visible / hidden / decoy) and versus the number of archive cards (0..10).
  Writes report.json and compare.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from risk_mvp.risk_model import RiskConfig, RiskModel, censored_nll, median_threshold, N_LABELS  # noqa: E402
from risk_mvp.synthetic import World, collate  # noqa: E402


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def to_device(batch, device=None):
    return {k: v.to(device or DEVICE) for k, v in batch.items()}


def run_model(model, batch):
    batch = to_device(batch, next(model.parameters()).device)
    return model(batch['region'], batch['hist'], batch['reg_valid'], batch['archive'], batch['arc_valid'],
                 batch.get('base'))


def redraw_archive(s, rng):
    """A fresh random archive (0..10 cards from the sample's pool of other grasps), for samples that carry
    one (collect data): every batch sees a different archive, so the model has to learn to use it."""
    if 'pool' not in s:
        return s
    pool = s['pool']
    n = int(rng.integers(0, min(10, len(pool))+1))
    pick = rng.choice(len(pool), size=n, replace=False) if n else []
    out = dict(s, archive=[pool[j] for j in pick])
    if 'pool_rows' in s and 'cards_base' in s:          # the per-region archive summary follows the redraw
        from risk_mvp.collect_data import with_summary
        out['cards'] = with_summary(s['cards_base'], [s['pool_rows'][j] for j in pick], REDRAW_CFG[0])
    return out


REDRAW_CFG = [RiskConfig()]          # set by train() for with_summary


def train(samples, cfg, epochs, open_book=False, batch_size=128, lr=3e-4, seed=0, log=None, steps=None,
          vlm_dropout=0., res_l2=.01):
    """steps: total optimiser steps (overrides epochs). vlm_dropout: probability per sample and batch of
    using its Astra-withheld cards (sample['alt']), so the model learns both with and without the VLM and
    weighs Astra against geometry and the archive instead of following it."""
    torch.manual_seed(seed)
    REDRAW_CFG[0] = cfg
    model = RiskModel(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    per_epoch = int(np.ceil(len(samples)/batch_size))
    if steps:
        epochs = int(np.ceil(steps/per_epoch))
    steps = epochs*per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        order = rng.permutation(len(samples))
        losses = []
        model.train()
        for i in range(0, len(order), batch_size):
            pick = [samples[j] for j in order[i:i+batch_size]]
            if vlm_dropout:
                pick = [dict(s, **s['alt']) if 'alt' in s and rng.random() < vlm_dropout else s for s in pick]
            b = to_device(collate([redraw_archive(s, rng) for s in pick], cfg))
            H = run_model(model, b)
            if open_book:
                loss = censored_nll(H, None, None, None, b['mask'], exact=b['thr'])
            else:
                loss = censored_nll(H, b['lower'], b['upper'], b['broke'], b['mask'])
            if cfg.residual and model.last_residual is not None:     # stay on the Bayes posterior unless the data say
                valid = b['reg_valid'].unsqueeze(-1).float()
                loss = loss+res_l2*((model.last_residual**2)*valid).sum()/valid.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            sched.step()
            losses.append(loss.item())
        if log and (epochs <= 20 or (ep+1) % max(1, epochs//20) == 0 or ep == epochs-1):
            log(f'{"open-book" if open_book else "censored"} epoch {ep+1}/{epochs} loss {np.mean(losses):.4f}')
    return model.eval()


@torch.no_grad()
def log_error(model, samples, cfg, which='labelled'):
    errs = []
    for i in range(0, len(samples), 256):
        b = to_device(collate(samples[i:i+256], cfg))
        med = median_threshold(run_model(model, b))
        e = torch.abs(torch.log(med.clamp_min(1e-3)/b['thr']))
        m = b['mask'] > 0 if which == 'labelled' else b['reg_valid']
        errs.append(e[m])
    return float(torch.cat(errs).median())


@torch.no_grad()
def label_sensitivity(model, samples, cfg):
    """Median |log ratio| of predicted median when the labelled regions' VLM label is flipped (0<->2)."""
    b = to_device(collate(samples, cfg))
    base = median_threshold(run_model(model, b))
    region = b['region'].clone()
    lab = region[..., :N_LABELS]
    region[..., :N_LABELS] = lab.flip(-1)    # fragile <-> strong, normal stays
    b2 = dict(b, region=region)
    flipped = median_threshold(run_model(model, b2))
    m = (b['mask'] > 0) & (b['vlm'] != 1)
    return float(torch.abs(torch.log(flipped/base))[m].median())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', choices=['synthetic', 'collect', 'soft', 'multi'], default='synthetic')
    ap.add_argument('--out', type=Path, default=Path('outputs/risk_mvp/risk_synth'))
    ap.add_argument('--train-instances', type=int, default=1500)
    ap.add_argument('--val-instances', type=int, default=200)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--collect', type=Path, default=Path('outputs/risk_mvp/collect'))
    ap.add_argument('--appearance', type=Path, default=Path('outputs/risk_mvp/appearance'))
    ap.add_argument('--max-rot-deg', type=float, default=20.)
    ap.add_argument('--steps', type=int, default=4000, help='collect data: optimiser steps')
    ap.add_argument('--seed', type=int, default=0, help='collect data: split and training seed')
    ap.add_argument('--residual', action='store_true',
                    help='collect data: Bayes backbone - the model corrects the censored-Bayes posterior (bayes_prior.py)')
    ap.add_argument('--no-geometry', action='store_true',
                    help='collect / soft / multi: zero the geometry in region and archive cards (ablation)')
    ap.add_argument('--res-l2', type=float, default=.01,
                    help='--residual: L2 weight on the correction (larger = closer to the Bayes posterior)')
    ap.add_argument('--vlm-dropout', type=float, default=0.,
                    help='collect data: probability of training a sample with Astra withheld (e.g. 0.3)')
    ap.add_argument('--no-vlm', action='store_true',
                    help="collect data: withhold Astra's answers from the cards (the without-VLM model)")
    ap.add_argument('--val-objects', nargs='*', default=None,
                    help='collect data: hold these objects out (unseen-object test) instead of random instances')
    ap.add_argument('--model', choices=['censorformer', 'censorbayes'], default='censorformer',
                    help='censorbayes: learned prior x exact censored Bayes (censor_bayes.py)')
    ap.add_argument('--members', type=int, default=5, help='censorbayes: ensemble size')
    ap.add_argument('--cb-lam', type=float, default=.01, help='censorbayes: penalty on the prior corrections')
    ap.add_argument('--cb-base', choices=['cens', 'oracle'], default='cens',
                    help='censorbayes: base prior = the group prior fitted to censored outcomes (fair; default) or '
                         'to the true thresholds (oracle, as in tasks C / D)')
    ap.add_argument('--probe-rho', type=float, default=None,
                    help='touch-probe readings with this stiffness-strength coupling (probe.py; rigid objects)')
    ap.add_argument('--no-group', action='store_true', help='multi data: zero the group one-hot (ablation)')
    ap.add_argument('--no-prior-features', action='store_true',
                    help='collect data: leave the handwritten prior out of the region cards (ablation)')
    a = ap.parse_args()
    if a.data in ('collect', 'soft', 'multi'):
        return main_collect(a)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = RiskConfig()
    t0 = time.time()
    log = lambda m: print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
    world = World(seed=0, cfg=cfg)
    train_s = world.samples(a.train_instances)
    val_world = World(seed=1, cfg=cfg)
    val_s = val_world.samples(a.val_instances)
    log(f'{len(train_s)} train samples, {len(val_s)} val samples')

    cens = train(train_s, cfg, a.epochs, log=log)
    book = train(train_s, cfg, a.epochs, open_book=True, log=log)
    report = dict(config={k: str(v) for k, v in vars(a).items()} | dict(model=cfg.__dict__), checks={})
    report['checks']['a_censored_vs_open_book'] = dict(
        censored_median_abs_log_err=log_error(cens, val_s, cfg), open_book_median_abs_log_err=log_error(book, val_s, cfg))

    curve = {}
    for n in (0, 1, 2, 4, 6, 8, 10):
        s = World(seed=2, cfg=cfg).samples(a.val_instances, n_archive=n)
        curve[n] = log_error(cens, s, cfg)
    report['checks']['b_error_vs_archive_size'] = curve

    bad0 = World(seed=3, cfg=cfg).samples(a.val_instances, n_archive=0, bad=True)
    bad10 = World(seed=3, cfg=cfg).samples(a.val_instances, n_archive=10, bad=True)
    good10 = World(seed=4, cfg=cfg).samples(a.val_instances, n_archive=10, bad=False)
    report['checks']['c_vlm_label_dependence'] = dict(
        wrong_vlm_archive0=label_sensitivity(cens, bad0, cfg), wrong_vlm_archive10=label_sensitivity(cens, bad10, cfg),
        right_vlm_archive10=label_sensitivity(cens, good10, cfg),
        wrong_vlm_err_archive0=log_error(cens, bad0, cfg), wrong_vlm_err_archive10=log_error(cens, bad10, cfg))
    c = report['checks']
    report['pass'] = dict(
        a=c['a_censored_vs_open_book']['censored_median_abs_log_err'] < 1.5*c['a_censored_vs_open_book']['open_book_median_abs_log_err']+.05,
        b=curve[10] < curve[0],
        c=c['c_vlm_label_dependence']['wrong_vlm_archive10'] < c['c_vlm_label_dependence']['wrong_vlm_archive0'])
    torch.save(dict(state={k: v.cpu() for k, v in cens.state_dict().items()}, cfg=cfg.__dict__), a.out/'risk_censored.pt')
    (a.out/'report.json').write_text(json.dumps(report, indent=1)+'\n')
    log(json.dumps(report['checks'], indent=1))
    log(f'pass: {report["pass"]}')


@torch.no_grad()
def group_priors(samples):
    """Per object group, the thresholds of its TRAINING instances as a log-normal prior for Bayes ('bayes_grp': the
    fair baseline when the model is told the group): median, the spread of the instance medians (sigma_obj) and the
    spread of the regions about their instance median (sigma_region; bayes_prior doubles it for unlabelled regions)."""
    seen, by = set(), {}
    for s in samples:
        o = s['obj']
        key = (o['oid'], o.get('instance'), o.get('variant'))
        if key in seen:
            continue
        seen.add(key)
        by.setdefault(o.get('group', 'all'), []).append(np.log(np.asarray(o['thr'], float)))
    out = {}
    for g, ts in by.items():
        meds = np.array([np.median(t) for t in ts])
        dev = np.concatenate([t-np.median(t) for t in ts])
        out[g] = dict(median_N=float(np.exp(np.median(meds))), sigma_obj=float(max(meds.std(), .1)),
                      sigma_region=float(max(dev.std()/2, .02)), n_instances=len(ts))
    return out


def compare(model, samples, cfg, sigma=.5, group_prior=None, lin=None, extra=None):
    """Per labelled region of every sample: model and prior NLL and |log median error|, with the sample's
    condition and archive size. Returns a list of dicts. group_prior (group_priors()): also 'bayes_grp', Bayes from
    the group's training-threshold distribution instead of Astra's answer."""
    from risk_mvp.collect_data import prior_hazard
    from risk_mvp.risk_model import GRID
    out = []
    for i in range(0, len(samples), 256):
        ss = samples[i:i+256]
        b = to_device(collate(ss, cfg))
        if hasattr(model, 'hazard'):            # censor_bayes.Ensemble: learned prior x exact censored Bayes
            H = model.hazard(ss, b['region'].shape[1]).to(b['region'].device)
        else:
            H = run_model(model, b)
        Hp = torch.zeros_like(H)
        for j, s in enumerate(ss):
            k = s['cards'].shape[0]
            Hp[j, :k] = torch.as_tensor(prior_hazard(s['obj'], k, sigma), dtype=H.dtype, device=H.device)
        whos = [('model', H), ('prior', Hp)]
        if 'arc_rows' in ss[0]:
            from risk_mvp import bayes_prior as BP
            Hb = torch.zeros_like(H)
            for j, s in enumerate(ss):
                k = s['cards'].shape[0]
                Hb[j, :k] = torch.as_tensor(BP.hazard(s['obj']['vlm'], s['obj']['vlm_object'], k, s['arc_rows'],
                                                      **s['obj'].get('bayes_kw', {})), dtype=H.dtype, device=H.device)
            whos.append(('bayes', Hb))
            if group_prior:
                Hg = torch.zeros_like(H)
                for j, s in enumerate(ss):
                    k = s['cards'].shape[0]
                    gp = group_prior.get(s['obj'].get('group', 'all'))
                    if gp is None:
                        continue
                    Hg[j, :k] = torch.as_tensor(BP.hazard({}, {'safe_force_N': [gp['median_N']]*2, 'confidence': 1.},
                                                          k, s['arc_rows'], sigma_obj=gp['sigma_obj'],
                                                          sigma_region=gp['sigma_region']), dtype=H.dtype, device=H.device)
                whos.append(('bayes_grp', Hg))
            if lin is not None:                 # per-group linear prior (touch probe + Astra) x exact Bayes
                whos.append(('bayes_lin', lin.hazard(ss, H.shape[1]).to(H.device)))
            for name, hz in (extra or {}).items():     # e.g. the censored-fit baselines (censor_bayes.RestrictedHazard)
                whos.append((name, hz.hazard(ss, H.shape[1]).to(H.device)))
        for name, HH in whos:
            med = median_threshold(HH)
            err = torch.abs(torch.log(med.clamp_min(1e-3)/b['thr']))
            for j, s in enumerate(ss):
                for r in torch.nonzero(b['mask'][j] > 0).flatten().tolist():
                    nll = censored_nll(HH[j:j+1, r:r+1], b['lower'][j:j+1, r:r+1], b['upper'][j:j+1, r:r+1],
                                       b['broke'][j:j+1, r:r+1], b['mask'][j:j+1, r:r+1]).item()
                    out.append(dict(who=name, nll=nll, err=float(err[j, r]), condition=s['obj']['condition'],
                                    group=s['obj'].get('group', 'all'),
                                    archive=len(s['archive']), oid=s['obj']['oid'], grasp=s.get('grasp', -1),
                                    weak=s['obj']['thr'][r] < .7*np.median(s['obj']['thr'])))
    return out


def drop_geometry(samples, cfg):
    """Zero the geometry columns of the region cards and the archive cards (in place). With 2-8 training objects
    per group the geometry is close to an object id, which a model can memorise instead of reading touch, the VLM
    and the archive."""
    from risk_mvp.risk_model import GEOM_DIM
    g0 = N_LABELS+1+cfg.text_dim
    for s in samples:
        for d in (s, s.get('alt') or {}):
            for key in ('cards', 'cards_base'):
                if key in d:
                    d[key] = d[key].copy()
                    d[key][:, g0:g0+GEOM_DIM] = 0.
            for key in ('archive', 'pool'):
                if key in d:
                    d[key] = [np.concatenate([np.zeros(GEOM_DIM, np.float32), a[GEOM_DIM:]]) for a in d[key]]


def summarise_rows(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return {'/'.join(map(str, g)): dict(n=len(v), nll=float(np.mean([x['nll'] for x in v])),
                                         median_log_err=float(np.median([x['err'] for x in v])))
            for g, v in sorted(groups.items())}


def main_collect(a):
    from risk_mvp.collect_data import build, build_sequential, collect_config
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = RiskConfig() if a.no_prior_features else collect_config(residual=a.residual)
    if a.data == 'multi':                      # the four object groups (multi_data.py), group one-hot in the cards
        from risk_mvp.multi_data import build, build_sequential, multi_config
        cfg = multi_config(residual=a.residual)
    t0 = time.time()
    log = lambda m: print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
    split = dict(seed=a.seed, val_objects=a.val_objects, no_vlm=a.no_vlm)
    if a.data == 'multi' and a.no_group:       # ablation: the group one-hot zeroed in every card
        split['no_group'] = True
    if a.probe_rho is not None and a.data in ('multi', 'collect'):   # touch probe (probe.py), rigid objects
        split['probe_rho'] = a.probe_rho
    if a.data == 'soft':                       # soft_collect.py instances (soft_data.py builds the same samples)
        from risk_mvp.soft_data import build, build_sequential
    builder = build_sequential if a.residual else build
    train_s, val_s, info = builder(a.collect, a.appearance, cfg, max_rot_deg=a.max_rot_deg,
                                   keep_novlm=a.vlm_dropout > 0, **split)
    if a.no_geometry:                          # ablation: geometry is near an object id with few objects
        for ss in (train_s, val_s):
            drop_geometry(ss, cfg)
    log(f'data: {info}, device {DEVICE}')
    gp = group_priors(train_s)
    from risk_mvp import censor_bayes as CB
    from risk_mvp.risk_model import GEOM_DIM as _GD, TACT_DIM as _TD
    tact0 = N_LABELS+1+cfg.text_dim+_GD
    prior_col = tact0+_TD+(4 if a.data == 'multi' else 0)+4 if cfg.extra_dim else None   # log Astra region median
    # FAIR baselines: the same censored-Bayes model and loss, prior restricted to per-group constants / linear in
    # (touch, Astra), fitted to the censored outcomes only (bayes_grp / bayes_lin above use the TRUE thresholds)
    fair = dict(bayes_grp_cens=CB.fit_restricted(train_s, 'grp', tact0, prior_col, seed=a.seed, log=log),
                bayes_lin_cens=CB.fit_restricted(train_s, 'lin', tact0, prior_col, seed=a.seed, log=log))
    gp_cens = fair['bayes_grp_cens'].group_prior_dict()
    log(f'censored-fit group priors: {gp_cens}')
    if a.model == 'censorbayes':               # the new design (censor_bayes.py)
        base = gp_cens if a.cb_base == 'cens' else gp
        model = CB.train(train_s, base, members=a.members, steps=a.steps, seed=a.seed, lam=a.cb_lam,
                         device=str(DEVICE), log=log)
        log(f'censorbayes: {a.members} members, familiarity tau {model.tau:.3f}')
    else:
        model = train(train_s, cfg, a.epochs, log=log, steps=a.steps, seed=a.seed, vlm_dropout=a.vlm_dropout,
                      res_l2=a.res_l2)
    report = dict(config={k: str(v) for k, v in vars(a).items()}, data=info)
    if a.model == 'censorbayes':               # how familiar each held-out object looked (1 = like training)
        w = model.trust(val_s).numpy()
        groups = [s['obj'].get('group', 'all') for s in val_s]
        report['familiarity'] = {g: dict(median_w=float(np.median(w[[x == g for x in groups]])),
                                         share_below_half=float(np.mean(w[[x == g for x in groups]] < .5)))
                                 for g in sorted(set(groups))}
        log(f"familiarity of the held-out objects: {report['familiarity']}")
    if a.data != 'multi' and a.model != 'censorbayes':
        gp = None
    report['group_priors'] = gp
    lin = None
    if gp is not None:
        from risk_mvp import censor_bayes as CB
        from risk_mvp.risk_model import GEOM_DIM as _GD
        lin = CB.LinearPrior(train_s, gp, N_LABELS+1+cfg.text_dim+_GD)
    fair_h = {k: CB.RestrictedHazard(v) for k, v in fair.items()}
    report['group_priors_censored_fit'] = gp_cens
    rows = compare(model, val_s, cfg, group_prior=gp, lin=lin, extra=fair_h)
    report['overall'] = summarise_rows(rows, ['who'])
    report['by_condition'] = summarise_rows(rows, ['who', 'condition'])
    report['by_object'] = summarise_rows(rows, ['who', 'oid'])
    report['by_group'] = summarise_rows(rows, ['who', 'group'])
    curve = {}
    if a.residual:          # closed-loop order: error vs the number of earlier grasps of the instance
        for g in range(10):
            rg = [x for x in rows if x['grasp'] == g]
            if not rg:
                continue
            curve[g] = {w: summarise_rows([x for x in rg if x['who'] == w], ['who'])[w] for w in ('model', 'prior', 'bayes')}
            curve[g]['by_group'] = summarise_rows(rg, ['who', 'group'])
            curve[g]['model_by_condition'] = summarise_rows([x for x in rg if x['who'] == 'model'], ['condition'])
            log(f"grasp {g}: model err {curve[g]['model']['median_log_err']:.3f} | bayes err "
                f"{curve[g]['bayes']['median_log_err']:.3f} | prior err {curve[g]['prior']['median_log_err']:.3f}")
    for n in (() if a.residual else (0, 1, 2, 4, 6, 10)):
        _, vs, _ = build(a.collect, a.appearance, cfg, max_rot_deg=a.max_rot_deg, n_archive=n, **split)
        if a.no_geometry:                      # the curve's samples must be built like the training samples
            drop_geometry(vs, cfg)
        r = compare(model, vs, cfg, group_prior=gp, lin=lin, extra=fair_h)
        curve[n] = dict(model=summarise_rows([x for x in r if x['who'] == 'model'], ['who'])['model'],
                        model_by_condition=summarise_rows([x for x in r if x['who'] == 'model'], ['condition']),
                        prior=summarise_rows([x for x in r if x['who'] == 'prior'], ['who'])['prior'],
                        by_group=summarise_rows(r, ['who', 'group']))
        if any(x['who'] == 'bayes' for x in r):
            curve[n]['bayes'] = summarise_rows([x for x in r if x['who'] == 'bayes'], ['who'])['bayes']
        log(f"archive {n:2d}: model err {curve[n]['model']['median_log_err']:.3f} nll {curve[n]['model']['nll']:.3f}"
            f" | prior err {curve[n]['prior']['median_log_err']:.3f} nll {curve[n]['prior']['nll']:.3f}")
    report['archive_curve'] = curve
    if a.model == 'censorbayes':
        torch.save(dict(members=[{k: v.cpu() for k, v in n.state_dict().items()} for n in model.nets], group_priors=gp,
                        tau=model.tau), a.out/'censorbayes.pt')
    else:
        torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, cfg=cfg.__dict__, no_vlm=a.no_vlm),
                   a.out/'risk_collect.pt')
    (a.out/'report.json').write_text(json.dumps(report, indent=1)+'\n')
    whos = ['model', 'prior'] + [w for w in ('bayes', 'bayes_grp', 'bayes_lin', 'bayes_grp_cens', 'bayes_lin_cens')
                                 if w in report['overall']]
    print(f"{'':12s}" + ''.join(f'{w+" err":>11s}' for w in whos) + ''.join(f'{w+" nll":>11s}' for w in whos) + '    n')
    for c in ('plain', 'visible', 'hidden', 'decoy', None):
        key = (lambda w: f'{w}/{c}') if c else (lambda w: w)
        src = report['by_condition'] if c else report['overall']
        if key('model') in src:
            print(f"{c or 'all':12s}" + ''.join(f"{src[key(w)]['median_log_err']:11.3f}" for w in whos)
                  + ''.join(f"{src[key(w)]['nll']:11.3f}" for w in whos) + f"    {src[key('model')]['n']}")
    if a.data == 'multi':                      # per group: overall and after 0 / 1 / 3 / 9 earlier grasps
        from risk_mvp.multi_data import GROUPS
        print(f"\nper group (held-out objects): median |log(pred / true threshold)|, censored NLL")
        print(f"{'group':12s}" + ''.join(f'{w+" err":>11s}' for w in whos) + ''.join(f'{w+" nll":>11s}' for w in whos) + '    n')
        for g in GROUPS:
            src = report['by_group']
            if f'model/{g}' in src:
                print(f"{g:12s}" + ''.join(f"{src[f'{w}/{g}']['median_log_err']:11.3f}" for w in whos)
                      + ''.join(f"{src[f'{w}/{g}']['nll']:11.3f}" for w in whos) + f"    {src[f'model/{g}']['n']}")
        print(('error after n earlier grasps of the same instance' if a.residual else
               'error with n archive cards (earlier grasps of the instance)') +
              ' (model / bayes / bayes_grp* / bayes_lin* / bayes_grp_cens / bayes_lin_cens / prior; * = fitted to TRUE thresholds):')
        if True:
            for g in GROUPS:
                cells = []
                for n in ((0, 1, 3, 9) if a.residual else (0, 1, 4, 10)):
                    bg = curve.get(n, {}).get('by_group', {})
                    if f'model/{g}' in bg:
                        bgp = bg.get(f'bayes_grp/{g}', {}).get('median_log_err', float('nan'))
                        blin = bg.get(f'bayes_lin/{g}', {}).get('median_log_err', float('nan'))
                        gc = bg.get(f'bayes_grp_cens/{g}', {}).get('median_log_err', float('nan'))
                        lc = bg.get(f'bayes_lin_cens/{g}', {}).get('median_log_err', float('nan'))
                        cells.append(f"{n}: {bg[f'model/{g}']['median_log_err']:.2f}/{bg[f'bayes/{g}']['median_log_err']:.2f}/"
                                     f"{bgp:.2f}/{blin:.2f}/{gc:.2f}/{lc:.2f}/{bg[f'prior/{g}']['median_log_err']:.2f}")
                print(f'  {g:12s} ' + '   '.join(cells))
    plot_compare(report, a.out/'compare.png')
    log(f'WROTE {a.out}')


def plot_compare(report, path):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    conds = ['plain', 'visible', 'hidden', 'decoy']
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, lab in ((axs[0], 'median_log_err', 'median |log(pred / true threshold)|'), (axs[1], 'nll', 'censored NLL')):
        x = np.arange(len(conds))
        whos = ['prior'] + (['bayes'] if 'bayes' in report['overall'] else []) + ['model']
        names = dict(prior='handwritten prior (Astra labels)', bayes='handwritten prior + Bayes updates',
                     model='trained model')
        w = .8/len(whos)
        for k, who in enumerate(whos):
            v = [report['by_condition'].get(f'{who}/{c}', {}).get(key, np.nan) for c in conds]
            ax.bar(x+(k-(len(whos)-1)/2)*w, v, w, label=names[who])
        ax.set_xticks(x, conds)
        ax.set_ylabel(lab)
        ax.legend(fontsize=8)
        ax.set_title(f'held-out instances, labelled regions ({lab.split(" ")[0]} lower is better)', fontsize=9)
    ax = axs[2]
    cur = report['archive_curve']
    ns = sorted(int(n) for n in cur)
    for c in conds:
        ax.plot(ns, [cur[n]['model_by_condition'].get(c, {}).get('median_log_err', np.nan) for n in ns], 'o-', label=f'model, {c}')
    ax.plot(ns, [cur[n]['prior']['median_log_err'] for n in ns], 'k--', label='prior (no archive)')
    if 'bayes' in cur[ns[0]]:
        ax.plot(ns, [cur[n]['bayes']['median_log_err'] for n in ns], 'k:', lw=2, label='handwritten prior + Bayes updates')
    ax.set_xlabel('earlier grasps of this instance' if 'bayes' in cur[ns[0]] else 'archive cards (earlier grasps of this instance)')
    ax.set_ylabel('median |log error|')
    ax.set_title('does the model improve with grasps of the same object?', fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    main()
