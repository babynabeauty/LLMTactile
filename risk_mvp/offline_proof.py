"""Offline proof (CPU, no simulator): can CensorFormer beat strong Bayes baselines when the world contains an
observable that carries information about the damage threshold, and how does the gain grow with that information?

Why: in the simulator data so far every instance's threshold was drawn at random within its object's range,
independent of anything observable, so the best possible estimate for a new object is the group's threshold
distribution plus censored Bayes updates (task W: 'bayes_grp' matched or beat CensorFormer everywhere).

World (one damage threshold per object instance, K = 1; materials after the dataset's objects):
  material m: group, typical threshold range, typical stiffness range (N/mm), touch relevance w_m (how much a
              stiffer instance of this material is also a stronger one: paper / fruit / bread high, glass low),
              Astra's systematic bias (log; e.g. it calls bread and egg shells far weaker than they are)
  object  o:  u ~ N(0,1); log median threshold mu_o = centre + (range/3.4) u (range ~ +-1.7 sd);
              log typical stiffness kappa_o = centre + (range/3.4) (c u + sqrt(1-c^2) v), c = rho * w_m
              (within a material a stiffer object is a stronger one: thicker paper cup, firmer bread)
  instance:   z ~ N(0,1); log thr = log mu_o + 0.4 z
              log k   = log kappa_o + 0.3 (c z + sqrt(1-c^2) e),  c = rho * w_m      (stiffer <-> stronger)
              probe reading log k_obs = log k + N(0, 0.05)  (a light squeeze before the grasp)
  Astra:      log mu_hat = log mu_o + bias_m + N(0, 0.5); log kappa_hat = log kappa_o + N(0, 0.3);
              a material description (fixed 30-d embedding per material + noise)
  grasps:     peak force log-uniform in the group's typical threshold x [e^-2.5, e^0.5] (cautious: most grasps
              survive, as in the simulator data); exact censoring
Baselines (all with the exact censored-Bayes update on the same archive, on a log-threshold grid):
  bayes_vlm   prior N(log mu_hat, 1)
  bayes_grp   prior = the group's training-threshold distribution (true group given)
  bayes_lin   prior = per-group linear regression of log thr on [log mu_hat, log kappa_hat, log k_obs]
              (true group given; a strong hand-designed estimator)
  oracle_mat  the same regression per MATERIAL (material given): a reference, not a competitor
CensorFormer sees: Astra label / confidence / [log mu_hat, log kappa_hat, description], the probe reading,
and the archive. Split: held-out objects (new objects of known materials).

  python risk_mvp/offline_proof.py --rho 0 .3 .6 .9 --out outputs/risk_mvp/offline_proof
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risk_mvp.risk_model import GEOM_DIM, HIST_LEN, N_LABELS, TACT_DIM, RiskConfig, median_threshold  # noqa: E402

# name: (group, threshold range N, stiffness range N/mm, touch relevance w_m, Astra bias (log))
MATERIALS = {
    'paper':     ('fragile', (.4, 1.5), (.3, 1.), 1., 0.),
    'glass':     ('fragile', (1.5, 4.), (30., 80.), .2, .9),
    'porcelain': ('fragile', (2., 5.), (50., 120.), .2, 1.),
    'bulb':      ('fragile', (1., 3.), (20., 60.), .2, -.5),
    'rubber':    ('hard', (15., 40.), (2., 6.), .3, -.3),
    'foam':      ('hard', (15., 40.), (.5, 1.5), .3, -1.5),
    'metal':     ('hard', (30., 80.), (100., 300.), .2, -.8),
    'eggshell':  ('hard', (40., 90.), (40., 100.), .6, -2.),
    'bread':     ('soft', (3.5, 11.), (.8, 3.), .9, -1.8),
    'fruit':     ('soft', (.5, 5.), (.8, 4.), .9, 0.),
}
GROUPS = ('fragile', 'hard', 'soft')
WHOS = ('censorbayes_ens', 'censorbayes', 'censorformer', 'bayes_vlm', 'bayes_grp', 'bayes_lin', 'oracle_mat')
SIG_THR, SIG_K, SIG_PROBE, SIG_MU_HAT, SIG_K_HAT = .4, .3, .05, .5, .3
LOG_GRID = np.linspace(np.log(.03), np.log(400.), 800)


class World:
    def __init__(self, rho, seed=0, objects_per_material=40, instances=6, grasps=10, text_dim=32, desc_noise=.2):
        self.rng = rng = np.random.default_rng(seed)
        self.rho, self.inst_n, self.grasp_n, self.desc_noise = rho, instances, grasps, desc_noise
        emb_rng = np.random.default_rng(777)                    # the same descriptions for every rho / seed
        self.emb = {m: emb_rng.normal(0, 1, text_dim-2) for m in MATERIALS}
        self.objects = []
        for m, (g, tr, kr, w, bias) in MATERIALS.items():
            c = rho*w                                   # object level: a stiffer object of this material is a stronger one
            for j in range(objects_per_material):
                u = rng.normal()
                mu = np.mean(np.log(tr))+np.ptp(np.log(tr))/3.4*u
                kap = np.mean(np.log(kr))+np.ptp(np.log(kr))/3.4*(c*u+np.sqrt(max(1-c*c, 0.))*rng.normal())
                self.objects.append(dict(material=m, group=g, mu=mu, kappa=kap, w=w, bias=bias, oid=f'{m}{j}',
                                         mu_hat=mu+bias+rng.normal(0, SIG_MU_HAT), kappa_hat=kap+rng.normal(0, SIG_K_HAT),
                                         # Astra's description of this object: its material's text + per-object wording noise
                                         desc=self.emb[m]+rng.normal(0, desc_noise, text_dim-2)))
        self.group_med = {g: np.exp(np.mean([np.mean(np.log(MATERIALS[m][1])) for m in MATERIALS if MATERIALS[m][0] == g]))
                          for g in GROUPS}

    def instances(self, obj):
        rng = self.rng
        out = []
        for i in range(self.inst_n):
            z = rng.normal()
            c = self.rho*obj['w']
            logk = obj['kappa']+SIG_K*(c*z+np.sqrt(max(1-c*c, 0.))*rng.normal())
            out.append(dict(obj, instance=i, thr=float(np.exp(obj['mu']+SIG_THR*z)), logk_obs=float(logk+rng.normal(0, SIG_PROBE))))
        return out

    def grasp(self, inst):
        peak = self.group_med[inst['group']]*np.exp(self.rng.uniform(-2.5, .5))   # mostly below: grasps rarely break
        hist = np.linspace(0, .3*peak, HIST_LEN)
        if peak >= inst['thr']:
            th = inst['thr']
            return dict(region=0, broke=True, lower=th*(1-self.rng.uniform(0, .05)), upper=th*(1+self.rng.uniform(0, .05)),
                        max_force=th, hist=hist)
        return dict(region=0, broke=False, lower=float(peak), upper=np.inf, max_force=float(peak), hist=hist)

    # ---- model tensors ----
    def card(self, inst):
        mh = inst['mu_hat']
        lab = 0 if mh < np.log(3.) else (2 if mh > np.log(15.) else 1)
        text = np.r_[mh/3, inst['kappa_hat']/3, inst['desc']]
        tact = np.array([inst['logk_obs']/3, 0., 1.])
        return np.concatenate([np.eye(N_LABELS)[lab], [.8], text, np.zeros(GEOM_DIM), tact])[None].astype(np.float32), lab

    @staticmethod
    def archive_row(lab, row):
        up = row['upper'] if row['broke'] else 0.
        return np.concatenate([np.zeros(GEOM_DIM), np.eye(N_LABELS)[lab], [.8, row['max_force']/10, float(row['broke']),
                               np.log(max(row['lower'], 1e-3)), np.log(up) if up else 0., float(not row['broke'])]])

    def samples(self, objs, n_archive=None):
        out = []
        for obj in objs:
            for inst in self.instances(obj):
                rows = [self.grasp(inst) for _ in range(self.grasp_n)]
                card, lab = self.card(inst)
                for g in range(self.grasp_n):
                    pool = [r for h, r in enumerate(rows) if h != g]
                    n = self.rng.integers(0, len(pool)+1) if n_archive is None else n_archive
                    pick = self.rng.choice(len(pool), size=n, replace=False) if n else []
                    out.append(dict(obj=dict(thr=np.array([inst['thr']]), label=np.array([lab]), group=inst['group'],
                                             material=inst['material'], inst=inst),
                                    cards=card, rows=[rows[g]], archive=[self.archive_row(lab, pool[j]) for j in pick],
                                    arc_rows=[pool[j] for j in pick]))
        return out


def bayes_median(mean, sd, rows):
    """Exact censored-Bayes posterior median of the threshold, Gaussian prior on log thr."""
    lp = -.5*((LOG_GRID-mean)/sd)**2
    for r in rows:
        lo = np.log(max(r['lower'], 1e-4))
        if r['broke']:
            lp = lp+np.where((LOG_GRID > lo-.02) & (LOG_GRID <= np.log(r['upper'])+.02), 0., -30.)
        else:
            lp = lp+np.where(LOG_GRID > lo-.02, 0., -30.)
    p = np.exp(lp-lp.max())
    c = np.cumsum(p)/p.sum()
    return float(np.exp(LOG_GRID[np.searchsorted(c, .5)]))


def fit_priors(train_s):
    """Group prior, per-group and per-material linear regressions, from the training instances' true thresholds."""
    seen, by_g, by_m = set(), {}, {}
    for s in train_s:
        i = s['obj']['inst']
        if (i['oid'], i['instance']) in seen:
            continue
        seen.add((i['oid'], i['instance']))
        x = [1., i['mu_hat'], i['kappa_hat'], i['logk_obs']]
        by_g.setdefault(i['group'], []).append((x, np.log(i['thr'])))
        by_m.setdefault(i['material'], []).append((x, np.log(i['thr'])))
    def reg(d):
        X = np.array([a for a, _ in d]); y = np.array([b for _, b in d])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return beta, float(max((y-X@beta).std(), .05))
    grp = {g: (float(np.mean([b for _, b in d])), float(np.std([b for _, b in d]))) for g, d in by_g.items()}
    return grp, {g: reg(d) for g, d in by_g.items()}, {m: reg(d) for m, d in by_m.items()}


# ------------------------------------------------------------------ new design: learned prior x exact Bayes
TGRID = torch.linspace(float(np.log(.03)), float(np.log(400.)), 400)
TAU = .02                     # softness of the interval edges on the log-force grid (differentiable indicators)
BIG = 30.


class PriorNet(torch.nn.Module):
    """Prior network: Astra card + touch probe + group one-hot -> (d_mu, d_log_sigma) relative to the group prior.
    (The offline world has one region per object, so an MLP over the card; the real pipeline keeps the
    transformer over region cards, without the archive tokens.)"""
    def __init__(self, d_in, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.GELU(), torch.nn.Linear(hidden, 2))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)       # untrained = the group prior exactly

    def forward(self, x):
        return self.net(x)


def interval_logw(logL, logU, broke):
    """log weight of each grid point for rows (..., A): survived -> thr > L; broke -> L < thr <= U."""
    g = TGRID
    lo = torch.nn.functional.logsigmoid((g-logL.unsqueeze(-1))/TAU)
    hi = torch.nn.functional.logsigmoid((logU.unsqueeze(-1)-g)/TAU)
    return lo+torch.where(broke.unsqueeze(-1), hi, torch.zeros_like(hi))


def cb_tensors(samples, grp):
    """Card features, group prior, archive rows (A_MAX) and the current grasp's row, as tensors."""
    B = len(samples)
    gi = {g: i for i, g in enumerate(GROUPS)}
    x = np.zeros((B, samples[0]['cards'].shape[1]+len(GROUPS)), np.float32)
    gp = np.zeros((B, 2), np.float32)
    A = max(1, max(len(s['arc_rows']) for s in samples))
    aL = np.zeros((B, A), np.float32); aU = np.full((B, A), BIG, np.float32)
    aB = np.zeros((B, A), bool); aV = np.zeros((B, A), bool)
    tL = np.zeros(B, np.float32); tU = np.full(B, BIG, np.float32); tB = np.zeros(B, bool)
    for b, s in enumerate(samples):
        g = s['obj']['group']
        x[b] = np.r_[s['cards'][0], np.eye(len(GROUPS))[gi[g]]]
        gp[b] = grp[g]
        for i, r in enumerate(s['arc_rows']):
            aL[b, i] = np.log(max(r['lower'], 1e-4)); aB[b, i] = r['broke']; aV[b, i] = True
            if r['broke']:
                aU[b, i] = np.log(r['upper'])
        r = s['rows'][0]
        tL[b] = np.log(max(r['lower'], 1e-4)); tB[b] = r['broke']
        if r['broke']:
            tU[b] = np.log(r['upper'])
    t = torch.as_tensor
    return t(x), t(gp), t(aL), t(aU), t(aB), t(aV), t(tL), t(tU), t(tB)


def cb_posterior(net, x, gp, aL, aU, aB, aV):
    """log posterior over TGRID (B, G) and the prior shifts (B, 2)."""
    d = net(x)
    mu = gp[:, :1]+d[:, :1]
    sd = gp[:, 1:]*torch.exp(d[:, 1:])
    lp = -.5*((TGRID-mu)/sd)**2-torch.log(sd)
    lw = interval_logw(aL, aU, aB)*aV.unsqueeze(-1)          # invalid rows contribute 0
    lp = lp+lw.sum(1)
    return torch.log_softmax(lp, -1), d


def train_censorbayes(train_s, grp, steps=3000, seed=0, lam=.01, batch=256, log=None, bootstrap=False):
    """bootstrap: train on a resample (with replacement) of the training OBJECTS, for ensemble members."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if bootstrap:
        by = {}
        for smp in train_s:
            by.setdefault(smp['obj']['inst']['oid'], []).append(smp)
        oids = sorted(by)
        train_s = [smp for o in rng.choice(oids, size=len(oids), replace=True) for smp in by[o]]
    net = PriorNet(train_s[0]['cards'].shape[1]+len(GROUPS))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for it in range(steps):
        pick = [train_s[j] for j in rng.integers(0, len(train_s), batch)]
        x, gp, aL, aU, aB, aV, tL, tU, tB = cb_tensors(pick, grp)
        lpost, d = cb_posterior(net, x, gp, aL, aU, aB, aV)
        lw = interval_logw(tL, tU, tB)                         # the current grasp's outcome
        nll = -torch.logsumexp(lpost+lw, -1).mean()
        loss = nll+lam*(d**2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if log and (it+1) % 500 == 0:
            log(f'censorbayes step {it+1}/{steps} nll {nll.item():.4f}')
    return net.eval()


@torch.no_grad()
def cb_medians(net, samples, grp):
    out = []
    for i in range(0, len(samples), 1024):
        lpost, _ = cb_posterior(net, *cb_tensors(samples[i:i+1024], grp)[:6])
        c = torch.cumsum(lpost.exp(), -1)
        idx = torch.searchsorted(c, torch.full((c.shape[0], 1), .5)).clamp(max=len(TGRID)-1)[:, 0]
        out.append(torch.exp(TGRID[idx]).numpy())
    return np.concatenate(out)


DESC = slice(N_LABELS+1+2, N_LABELS+1+32)          # the material-description part of the card (text dims 2..31)


class Ensemble:
    """M prior networks (different seeds, bootstrap of the training objects); the learned prior is their mean and
    total variance. Trust w: how familiar Astra's description of this object is - the distance d to the nearest
    TRAINING object's description, against the same leave-one-object-out distance among the training objects
    (tau = 1.5 x its 95th percentile): w = 1 / (1 + (d / tau)^4). Unfamiliar objects fall back to the group prior.
    (Network disagreement alone did not flag unseen materials: the members extrapolated alike.)"""
    def __init__(self, nets, train_s, grp):
        self.nets = nets
        by = {}
        for smp in train_s:
            by.setdefault(smp['obj']['inst']['oid'], []).append(smp['cards'][0, DESC])
        self.oids = sorted(by)
        self.desc = torch.as_tensor(np.stack([np.mean(by[o], 0) for o in self.oids]), dtype=torch.float32)
        dd = torch.cdist(self.desc, self.desc)
        dd.fill_diagonal_(float('inf'))
        self.loo = dd.min(1).values
        self.tau = 1.5*float(torch.quantile(self.loo, .95))

    @torch.no_grad()
    def prior(self, x, gp):
        mus = torch.stack([gp[:, 0]+n(x)[:, 0] for n in self.nets])
        sds = torch.stack([gp[:, 1]*torch.exp(n(x)[:, 1]) for n in self.nets])
        mu_e = mus.mean(0)
        var_e = (sds**2).mean(0)+mus.var(0, unbiased=False)
        d = torch.cdist(x[:, DESC], self.desc).min(1).values
        w = 1/(1+(d/self.tau)**4)
        mu_g, var_g = gp[:, 0], gp[:, 1]**2
        mu = w*mu_e+(1-w)*mu_g
        var = w*var_e+(1-w)*var_g+w*(1-w)*(mu_e-mu_g)**2
        return mu, var.sqrt(), w


@torch.no_grad()
def ens_medians(ens, samples, grp):
    out, ws = [], []
    for i in range(0, len(samples), 1024):
        x, gp, aL, aU, aB, aV = cb_tensors(samples[i:i+1024], grp)[:6]
        mu, sd, w = ens.prior(x, gp)
        lp = -.5*((TGRID-mu[:, None])/sd[:, None])**2-torch.log(sd[:, None])
        lp = lp+(interval_logw(aL, aU, aB)*aV.unsqueeze(-1)).sum(1)
        c = torch.cumsum(torch.softmax(lp, -1), -1)
        idx = torch.searchsorted(c, torch.full((c.shape[0], 1), .5)).clamp(max=len(TGRID)-1)[:, 0]
        out.append(torch.exp(TGRID[idx]).numpy()); ws.append(w.numpy())
    return np.concatenate(out), np.concatenate(ws)


@torch.no_grad()
def evaluate(model, samples, cfg, priors, cb_net=None, ens=None):
    from risk_mvp.synthetic import collate
    from risk_mvp.train_risk import run_model
    grp, lin_g, lin_m = priors
    cb_all = cb_medians(cb_net, samples, grp) if cb_net is not None else None
    ens_all, ens_w = ens_medians(ens, samples, grp) if ens is not None else (None, None)
    out = []
    for i in range(0, len(samples), 512):
        ss = samples[i:i+512]
        med = (median_threshold(run_model(model, collate(ss, cfg))).cpu().numpy()[:, 0] if model is not None
               else np.full(len(ss), np.nan))
        for j, s in enumerate(ss):
            ins, thr = s['obj']['inst'], s['obj']['thr'][0]
            x = np.array([1., ins['mu_hat'], ins['kappa_hat'], ins['logk_obs']])
            g, m = ins['group'], ins['material']
            preds = dict(censorformer=med[j],
                         **({'censorbayes': cb_all[i+j]} if cb_all is not None else {}),
                         **({'censorbayes_ens': ens_all[i+j]} if ens_all is not None else {}),
                         bayes_vlm=bayes_median(ins['mu_hat'], 1., s['arc_rows']),
                         bayes_grp=bayes_median(*grp[g], s['arc_rows']),
                         bayes_lin=bayes_median(float(x@lin_g[g][0]), lin_g[g][1], s['arc_rows']),
                         oracle_mat=bayes_median(float(x@lin_m.get(m, lin_g[g])[0]), lin_m.get(m, lin_g[g])[1], s['arc_rows']))
            for who, p in preds.items():
                out.append(dict(who=who, group=g, material=m, n=len(s['arc_rows']), err=abs(float(np.log(max(p, 1e-3)/thr))),
                                w=float(ens_w[i+j]) if ens_w is not None else None))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rho', type=float, nargs='+', default=[0., .3, .6, .9])
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--desc-noise', type=float, default=.2, help='per-object noise on the material description '
                    '(the description vector has unit scale per dimension)')
    ap.add_argument('--ensemble', type=int, default=5, help='prior networks in the ensemble (0: none)')
    ap.add_argument('--no-old', action='store_true', help='skip the old CensorFormer (slow)')
    ap.add_argument('--holdout-material', nargs='*', default=[], help='whole materials held out (unseen at test)')
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/offline_proof')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from risk_mvp.train_risk import train
    torch.set_num_threads(4)
    cfg = RiskConfig()
    results = {}
    t0 = time.time()
    for rho in a.rho:
        w = World(rho, seed=a.seed, desc_noise=a.desc_noise)
        rng = np.random.default_rng(a.seed+1)
        test_ids = set()
        for m in MATERIALS:                                   # 20 % of each material's objects held out
            ids = [o['oid'] for o in w.objects if o['material'] == m]
            test_ids |= set(ids) if m in a.holdout_material else set(rng.choice(ids, size=len(ids)//5, replace=False))
        tr_objs = [o for o in w.objects if o['oid'] not in test_ids]
        te_objs = [o for o in w.objects if o['oid'] in test_ids]
        train_s = w.samples(tr_objs)
        priors = fit_priors(train_s)
        model = None if a.no_old else train(train_s, cfg, 1, steps=a.steps, seed=a.seed,
                                            log=lambda s: print(f'[{time.time()-t0:5.0f}s] rho {rho}: {s}', flush=True))
        cb_net = train_censorbayes(train_s, priors[0], steps=a.steps, seed=a.seed,
                                   log=lambda s: print(f'[{time.time()-t0:5.0f}s] rho {rho}: {s}', flush=True))
        ens = Ensemble([train_censorbayes(train_s, priors[0], steps=a.steps, seed=a.seed+100+k, bootstrap=True)
                        for k in range(a.ensemble)], train_s, priors[0]) if a.ensemble else None
        if ens is not None:
            print(f'[{time.time()-t0:5.0f}s] rho {rho}: ensemble of {a.ensemble}, description-distance tau {ens.tau:.3f}', flush=True)
        rows = []
        for n in (0, 1, 3, 9):
            rows += evaluate(model, w.samples(te_objs, n_archive=n), cfg, priors, cb_net, ens)
        if ens is not None:
            for g in GROUPS:
                wg = [r['w'] for r in rows if r['who'] == 'censorbayes_ens' and r['group'] == g and r['n'] == 0]
                print(f'    ensemble trust w ({g}): median {np.median(wg):.2f}, share below 0.5: {np.mean(np.array(wg) < .5):.2f}', flush=True)
        res = {}
        for who in WHOS:
            for g in GROUPS+('all',):
                for n in (0, 1, 3, 9):
                    e = [r['err'] for r in rows if r['who'] == who and r['n'] == n and (g == 'all' or r['group'] == g)]
                    res[f'{who}/{g}/{n}'] = float(np.median(e))
        results[str(rho)] = res
        print(f'[{time.time()-t0:5.0f}s] rho {rho}  first grasp (0 earlier) median |log err|, all groups: ' +
              '  '.join(f"{w_}={res.get(f'{w_}/all/0', float('nan')):.3f}" for w_ in ('censorbayes_ens', 'censorbayes', 'censorformer', 'bayes_vlm', 'bayes_grp', 'bayes_lin', 'oracle_mat')),
              flush=True)
        for g in GROUPS:
            print(f'    {g:8s} ' + '   '.join(f"n={n}: " + '/'.join(f"{res.get(f'{w_}/{g}/{n}', float('nan')):.2f}" for w_ in
                  ('censorbayes_ens', 'censorbayes', 'bayes_grp', 'bayes_lin', 'oracle_mat')) for n in (0, 1, 3, 9)) +
                  '   (ens / censorbayes / bayes_grp / bayes_lin / oracle_mat)', flush=True)
        (a.out/'results.json').write_text(json.dumps(results, indent=1)+'\n')
    plot(results, a.out/'offline_proof.png')
    print('WROTE', a.out)


def plot(results, path):
    import os
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rhos = sorted(results, key=float)
    style = dict(censorbayes=('C1', '-', 'new: learned prior x exact Bayes'), censorformer=('C3', '-', 'CensorFormer (old)'), bayes_vlm=('C0', ':', 'Bayes, Astra prior'),
                 bayes_grp=('k', '-', 'Bayes, group prior'), bayes_lin=('C2', '--', 'Bayes, per-group linear (touch + Astra)'),
                 oracle_mat=('grey', '-.', 'reference: per-material linear (material given)'))
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.6))
    for ax, g in zip(axs, GROUPS+('all',)):
        for who, (c, ls, lab) in style.items():
            ax.plot([float(r) for r in rhos], [results[r][f'{who}/{g}/0'] for r in rhos], color=c, ls=ls, marker='o', label=lab)
        ax.set(title=f'{g}: first grasp of a new object', xlabel='rho: how much touch (stiffness) tells about strength',
               ylabel='median |log(pred / true threshold)|')
    axs[0].legend(fontsize=8)
    fig.suptitle('Offline proof: CensorFormer vs Bayes baselines as the touch cue becomes informative (held-out objects)')
    fig.tight_layout()
    fig.savefig(path, dpi=85)


if __name__ == '__main__':
    main()
