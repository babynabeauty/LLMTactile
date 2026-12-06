"""CensorBayes: a learned prior x the exact censored Bayes update (the new design; offline_proof.py tested it).

The hierarchical belief of bayes_prior.py (natural log thresholds):
    log theta_r = s + d_r,   s ~ N(mu_s, sd_s)  (object scale),   d_r ~ N(mu_d_r, sd_d_r)  (region offset)
updated EXACTLY with the censored archive rows (survived at L: theta > L; broke in (L, U]) on a log-force grid.
The object scale is shared, so a break on one region also moves the others.

What is learned: only the prior's parameters, as corrections to the GROUP prior (the threshold distribution of the
group's training instances, train_risk.group_priors):
    mu_s = log m_g + a,     sd_s = sigma_obj_g * e^b,     mu_d_r = c_r,     sd_d_r = 2 sigma_reg_g * e^(e_r)
from the region cards BEFORE the grasp (Astra's answer and text, touch, prior features; the archive-summary
columns are zeroed). The network is a transformer over the region cards with zero-initialised heads, so an
untrained network IS the group-prior Bayes baseline ('bayes_grp'). Training: censored NLL of the current grasp's
rows under the posterior (prior x archive likelihood), gradients through the analytic update, plus
lam * (a^2 + b^2 + mean_r(c_r^2 + e_r^2)).

Ensemble + familiarity fallback: M networks (seeds, bootstrap of the training objects); prior = their mean and
total variance. Trust w = 1 / (1 + (d / tau)^4), d = distance of the object's mean card (standardised) to the
nearest training object, tau = 1.5 x the 95th percentile of the same leave-one-object-out distance; unfamiliar
objects move back to the group prior.

  python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --out outputs/risk_mvp/cb_multi
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from risk_mvp.risk_model import GRID

X = torch.linspace(math.log(.02), math.log(150.), 160)        # log-threshold grid
EDGE = .05                                                      # soft interval edges (log units), as bayes_prior
SUMMARY_DIM = 5                                                 # collect_data.SUMMARY_DIM: last card columns


# ------------------------------------------------------------------ likelihood of censored rows
def rows_loglik(rows_list, K):
    """(B, K, G) log-likelihood of each region's log threshold given each sample's rows."""
    B, G = len(rows_list), len(X)
    out = torch.zeros(B, K, G)
    for b, rows in enumerate(rows_list):
        for row in rows:
            r = int(row['region'])
            if r >= K:
                continue
            lo = math.log(max(row['lower'], 1e-3))
            p = torch.special.ndtr((X-lo)/EDGE)
            if row['broke']:
                up = math.log(max(row['upper'], row['lower']*1.001, 1e-3))
                p = p-torch.special.ndtr((X-up)/EDGE)
            out[b, r] += torch.log(p.clamp_min(1e-12))
    return out


# ------------------------------------------------------------------ exact posterior (differentiable)
def posterior(mu_s, sd_s, mu_d, sd_d, logL, valid):
    """Marginal posterior (B, K, G) over each region's log threshold.
    mu_s, sd_s (B,); mu_d, sd_d (B, K); logL (B, K, G) archive log-likelihood; valid (B, K) bool."""
    Xd = X.to(mu_s.device)
    lps = -.5*((Xd-mu_s[:, None])/sd_s[:, None])**2
    lps = lps-torch.logsumexp(lps, -1, keepdim=True)                       # (B, G) over s
    D = Xd[None, :]-Xd[:, None]                                             # (s, x)
    logK = -.5*((D[None, None]-mu_d[..., None, None])/sd_d[..., None, None])**2
    logK = logK-torch.logsumexp(logK, -1, keepdim=True)                     # (B, K, s, x), normalised over x
    log_ev = torch.logsumexp(logK+logL[:, :, None, :], -1)                  # (B, K, s)
    log_ev = torch.where(valid[..., None], log_ev, torch.zeros_like(log_ev))
    tot = log_ev.sum(1, keepdim=True)                                       # (B, 1, s)
    w = lps[:, None, :]+tot-log_ev                                          # (B, K, s): other regions' evidence
    lpx = torch.logsumexp(w[..., None]+logK, -2)+logL                       # (B, K, x)
    return lpx-torch.logsumexp(lpx, -1, keepdim=True)


def hazard_on_grid(logpost):
    """(B, K, len(GRID)) cumulative hazard -log P(theta > f) on risk_model.GRID (f = 0 -> 0)."""
    post = logpost.exp()
    surv = post.flip(-1).cumsum(-1).flip(-1)                                # P(log theta >= X_j)
    lf = torch.log(GRID.clamp_min(1e-6)).to(post.device)
    idx = torch.searchsorted(X.to(post.device), lf).clamp(max=len(X)-1)
    S = surv[..., idx]
    S[..., GRID.to(post.device) <= 0] = 1.
    return -torch.log(S.clamp(1e-9, 1.))


def median_of(logpost):
    c = logpost.exp().cumsum(-1)
    idx = torch.searchsorted(c.contiguous(), torch.full(c.shape[:-1]+(1,), .5, device=c.device)).clamp(max=len(X)-1)
    return torch.exp(X.to(c.device)[idx[..., 0]])


# ------------------------------------------------------------------ prior network
class PriorNet(nn.Module):
    def __init__(self, card_dim, d_model=128, heads=4, layers=2, dropout=.1):
        super().__init__()
        self.inp = nn.Linear(card_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4*d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.region_head = nn.Linear(d_model, 2)
        self.object_head = nn.Linear(d_model, 2)
        # linear skip paths from the raw cards: near-linear relations (probe stiffness -> strength) are learnt
        # directly instead of through the transformer
        self.region_skip = nn.Linear(card_dim, 2)
        self.object_skip = nn.Linear(card_dim, 2)
        for h in (self.region_head, self.object_head, self.region_skip, self.object_skip):   # untrained = the base prior
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, cards, valid):
        h = self.enc(self.inp(cards), src_key_padding_mask=~valid)
        m = valid[..., None].float()
        pooled = (h*m).sum(1)/m.sum(1).clamp_min(1)
        pooled_in = (cards*m).sum(1)/m.sum(1).clamp_min(1)
        return (self.object_head(pooled)+self.object_skip(pooled_in),
                self.region_head(h)+self.region_skip(cards))                # (B, 2), (B, K, 2)


def base_params(gp, K):
    """Group-prior parameters (B,) / (B, K) from per-sample (log median, sigma_obj, sigma_region)."""
    mu_s0, sd_s0, sr = gp[:, 0], gp[:, 1], gp[:, 2]
    return mu_s0, sd_s0, torch.zeros(len(gp), K, device=gp.device), (2*sr)[:, None].expand(-1, K)


def net_params(net, cards, valid, gp):
    o, r = net(cards, valid)
    K = cards.shape[1]
    mu_s0, sd_s0, mu_d0, sd_d0 = base_params(gp, K)
    corr = (o**2).sum(-1)+((r**2).sum(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    return (mu_s0+o[:, 0], sd_s0*torch.exp(o[:, 1]), mu_d0+r[..., 0], sd_d0*torch.exp(r[..., 1])), corr


# ------------------------------------------------------------------ batches
def prior_cards(s):
    """The sample's region cards with the archive-summary columns (the last SUMMARY_DIM) zeroed: the prior sees only
    pre-grasp information."""
    c = np.array(s['cards'], np.float32)
    c[:, -SUMMARY_DIM:] = 0.
    return c


def group_vec(s, gpri):
    g = gpri[s['obj'].get('group', 'all')]
    return [math.log(g['median_N']), g['sigma_obj'], g['sigma_region']]


def batch(samples, gpri, rng=None, k_max=None):
    """cards (B,K,D), valid (B,K), gp (B,3), archive logL (B,K,G), target logL (B,K,G), target mask (B,K).
    rng: a fresh random archive per sample from its pool (as train_risk.redraw_archive)."""
    K = k_max or max(prior_cards(s).shape[0] for s in samples)
    D = prior_cards(samples[0]).shape[1]
    B = len(samples)
    cards = np.zeros((B, K, D), np.float32)
    valid = np.zeros((B, K), bool)
    arcs, tgt = [], []
    for b, s in enumerate(samples):
        c = prior_cards(s)
        cards[b, :len(c)] = c
        valid[b, :len(c)] = True
        if rng is not None and s.get('pool_rows'):
            pool = s['pool_rows']
            n = int(rng.integers(0, min(10, len(pool))+1))
            arcs.append([pool[j] for j in (rng.choice(len(pool), size=n, replace=False) if n else [])])
        else:
            arcs.append(s.get('arc_rows', []))
        tgt.append(s['rows'])
    tL = rows_loglik(tgt, K)
    tmask = torch.zeros(B, K, dtype=torch.bool)
    for b, rows in enumerate(tgt):
        for row in rows:
            if row['region'] < K:
                tmask[b, row['region']] = True
    return (torch.as_tensor(cards), torch.as_tensor(valid), torch.tensor([group_vec(s, gpri) for s in samples], dtype=torch.float32),
            rows_loglik(arcs, K), tL, tmask)


# ------------------------------------------------------------------ training
def train_one(samples, gpri, steps=3000, seed=0, lam=.01, batch_size=64, lr=5e-4, bootstrap=False, device='cpu',
              log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if bootstrap:                                   # resample the training OBJECTS (ensemble members)
        by = {}
        for s in samples:
            by.setdefault((s['obj']['oid'], s['obj'].get('variant')), []).append(s)
        keys = list(by)
        samples = [s for i in rng.choice(len(keys), size=len(keys), replace=True) for s in by[keys[i]]]
    net = PriorNet(prior_cards(samples[0]).shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for it in range(steps):
        pick = [samples[j] for j in rng.integers(0, len(samples), batch_size)]
        cards, valid, gp, aL, tL, tm = [t.to(device) for t in batch(pick, gpri, rng)]
        (mu_s, sd_s, mu_d, sd_d), corr = net_params(net, cards, valid, gp)
        lp = posterior(mu_s, sd_s, mu_d, sd_d, aL, valid)
        ll = torch.logsumexp(lp+tL, -1)                                      # (B, K) log P(current outcome)
        nll = -(ll*tm).sum()/tm.sum().clamp_min(1)
        loss = nll+lam*corr.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if log and ((it+1) % 500 == 0 or it == 0):
            log(f'censorbayes seed {seed} step {it+1}/{steps} nll {nll.item():.4f}')
    return net.eval()


class Ensemble:
    """M prior networks + the familiarity trust (module docstring). Used by train_risk.compare via .hazard()."""
    def __init__(self, nets, train_samples, gpri, device='cpu'):
        self.nets, self.gpri, self.device = nets, gpri, device
        feats, keys = {}, []
        for s in train_samples:
            key = (s['obj']['oid'], s['obj'].get('variant'))
            feats.setdefault(key, []).append(prior_cards(s).mean(0))
        self.keys = list(feats)
        F = np.stack([np.mean(v, 0) for v in feats.values()])
        self.mu, self.sd = F.mean(0), F.std(0)+1e-6
        self.F = torch.as_tensor((F-self.mu)/self.sd, dtype=torch.float32)
        dd = torch.cdist(self.F, self.F)
        dd.fill_diagonal_(float('inf'))
        self.loo = dd.min(1).values
        self.tau = 1.5*float(torch.quantile(self.loo, .95)) if len(self.loo) > 1 else float('inf')

    def trust(self, samples):
        f = np.stack([(prior_cards(s).mean(0)-self.mu)/self.sd for s in samples]).astype(np.float32)
        d = torch.cdist(torch.as_tensor(f), self.F).min(1).values
        return 1/(1+(d/self.tau)**4)

    @torch.no_grad()
    def params(self, samples, K):
        cards, valid, gp, _, _, _ = batch(samples, self.gpri, None, K)
        cards, valid, gp = cards.to(self.device), valid.to(self.device), gp.to(self.device)
        P = [net_params(n, cards, valid, gp)[0] for n in self.nets]
        mus, sds = torch.stack([p[0] for p in P]), torch.stack([p[1] for p in P])
        mud, sdd = torch.stack([p[2] for p in P]), torch.stack([p[3] for p in P])
        mu_s, var_s = mus.mean(0), (sds**2).mean(0)+mus.var(0, unbiased=False)
        mu_d, var_d = mud.mean(0), (sdd**2).mean(0)+mud.var(0, unbiased=False)
        w = self.trust(samples).to(self.device)
        mu_s0, sd_s0, mu_d0, sd_d0 = base_params(gp, K)
        blend = lambda m, v, m0, v0, w_: (w_*m+(1-w_)*m0, (w_*v+(1-w_)*v0+w_*(1-w_)*(m-m0)**2).sqrt())
        mu_s, sd_s = blend(mu_s, var_s, mu_s0, sd_s0**2, w)
        mu_d, sd_d = blend(mu_d, var_d, mu_d0, sd_d0**2, w[:, None])
        return mu_s, sd_s, mu_d, sd_d, valid, w

    @torch.no_grad()
    def logpost(self, samples, K):
        mu_s, sd_s, mu_d, sd_d, valid, w = self.params(samples, K)
        aL = rows_loglik([s.get('arc_rows', []) for s in samples], K).to(self.device)
        return posterior(mu_s, sd_s, mu_d, sd_d, aL, valid), w

    @torch.no_grad()
    def hazard(self, samples, K):
        """(B, K, len(GRID)) hazard, the same layout as the old model's output (train_risk.compare)."""
        lp, _ = self.logpost(samples, K)
        return hazard_on_grid(lp)


def train(train_samples, gpri, members=5, steps=3000, seed=0, lam=.01, device='cpu', log=None):
    nets = [train_one(train_samples, gpri, steps=steps, seed=seed*100+k, lam=lam, bootstrap=members > 1,
                      device=device, log=log) for k in range(members)]
    return Ensemble(nets, train_samples, gpri, device)


# ------------------------------------------------------------------ hand-designed baseline: linear prior + exact Bayes
def _astra_log_force(obj):
    o = obj.get('vlm_object') or {}
    rng = o.get('safe_force_N')
    if rng and min(rng) > 0:
        return float(np.log(np.sqrt(rng[0]*rng[1])))
    return float(np.log(obj.get('prior_median_N') or 3.2))


class LinearPrior:
    """'bayes_lin': per group, least squares of each region's log threshold on [1, Astra's log safe force, touch-probe
    reading, probe flag] over the training samples; the prior is the hierarchical one of this module (object scale
    = the mean prediction, region offsets = the per-region differences, residual spreads), updated exactly with the
    archive. tact0: index of the first touch column in the region cards."""
    def __init__(self, train_samples, gpri, tact0):
        self.tact0, self.gpri = tact0, gpri
        by = {}
        for s in train_samples:
            g = s['obj'].get('group', 'all')
            X_, y = self._feats(s), np.log(np.asarray(s['obj']['thr'], float))
            by.setdefault(g, []).append((X_, y))
        self.fit = {}
        for g, d in by.items():
            X_ = np.concatenate([a for a, _ in d]); y = np.concatenate([b for _, b in d])
            beta = np.linalg.lstsq(X_, y, rcond=None)[0]
            res_obj = np.array([np.mean(b-a@beta) for a, b in d])
            res_reg = np.concatenate([(b-a@beta)-np.mean(b-a@beta) for a, b in d])
            self.fit[g] = (beta, float(max(res_obj.std(), .05)), float(max(res_reg.std(), .03)))

    def _feats(self, s):
        c = np.asarray(s['cards'], float)
        touch = c[:, self.tact0+1] > 0
        reading = c[:, self.tact0+2]
        has = (touch & (reading != 0)).astype(float)
        return np.stack([np.ones(len(c)), np.full(len(c), _astra_log_force(s['obj'])), reading*has, has], 1)

    @torch.no_grad()
    def hazard(self, samples, K):
        B = len(samples)
        mu_s, sd_s = torch.zeros(B), torch.zeros(B)
        mu_d, sd_d = torch.zeros(B, K), torch.ones(B, K)
        valid = torch.zeros(B, K, dtype=torch.bool)
        for b, s in enumerate(samples):
            beta, so, sr = self.fit.get(s['obj'].get('group', 'all'), next(iter(self.fit.values())))
            pred = self._feats(s)@beta
            k = len(pred)
            mu_s[b], sd_s[b] = float(pred.mean()), so
            mu_d[b, :k] = torch.as_tensor(pred-pred.mean(), dtype=torch.float32)
            sd_d[b, :k] = sr
            valid[b, :k] = True
        aL = rows_loglik([s.get('arc_rows', []) for s in samples], K)
        return hazard_on_grid(posterior(mu_s, sd_s, mu_d, sd_d, aL, valid))


# ------------------------------------------------------------------ FAIR baselines: fitted to the censored outcomes only
class RestrictedPrior(nn.Module):
    """The same censored-Bayes model and the same training loss as CensorBayes, with the prior restricted to
      'grp': per group constants (log median, log sd_obj, log sd_region)   -> bayes_grp_cens
      'lin': per group, region log-median = w . [touch columns (3), log Astra region median, 1]   -> bayes_lin_cens
    fitted to what the robot observes (survived / broke rows), never to the true thresholds."""
    def __init__(self, groups, mode, tact0, prior_col, init_log_median=float(np.log(3.)), init_sd_obj=1.,
                 init_sd_reg=.3):
        super().__init__()
        self.groups, self.mode, self.tact0, self.prior_col = list(groups), mode, tact0, prior_col
        G = len(self.groups)
        self.mu = nn.Parameter(torch.full((G,), init_log_median))
        self.lsd_obj = nn.Parameter(torch.full((G,), float(np.log(init_sd_obj))))
        self.lsd_reg = nn.Parameter(torch.full((G,), float(np.log(init_sd_reg))))
        self.w = nn.Parameter(torch.zeros(G, 4))                           # touch (3) and Astra's region median

    def feats(self, cards):
        f = cards[..., self.tact0:self.tact0+3]
        astra = cards[..., self.prior_col:self.prior_col+1] if self.prior_col is not None else torch.zeros_like(f[..., :1])
        return torch.cat([f, astra], -1)

    def params(self, cards, valid, gi):
        mu = self.mu[gi]
        if self.mode == 'lin':
            pred = mu[:, None]+(self.feats(cards)*self.w[gi][:, None, :]).sum(-1)       # (B, K)
            m = valid.float()
            mu_s = (pred*m).sum(1)/m.sum(1).clamp_min(1)
            mu_d = (pred-mu_s[:, None])*m
        else:
            mu_s, mu_d = mu, torch.zeros_like(valid, dtype=torch.float32)
        K = cards.shape[1]
        return mu_s, torch.exp(self.lsd_obj[gi]), mu_d, torch.exp(self.lsd_reg[gi])[:, None].expand(-1, K)

    def group_prior_dict(self):
        """{group: dict(median_N, sigma_obj, sigma_region)} in the format of train_risk.group_priors (sigma_region =
        half the region spread, as bayes_prior doubles it for unlabelled regions)."""
        with torch.no_grad():
            return {g: dict(median_N=torch.exp(self.mu[i]).item(), sigma_obj=torch.exp(self.lsd_obj[i]).item(),
                            sigma_region=(torch.exp(self.lsd_reg[i])/2).item(), fitted='censored outcomes')
                    for i, g in enumerate(self.groups)}


def fit_restricted(samples, mode, tact0, prior_col, steps=1500, seed=0, batch_size=128, lr=.03, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = sorted({s['obj'].get('group', 'all') for s in samples})
    gidx = {g: i for i, g in enumerate(groups)}
    model = RestrictedPrior(groups, mode, tact0, prior_col)
    dummy = {g: dict(median_N=1., sigma_obj=1., sigma_region=1.) for g in groups}
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for it in range(steps):
        pick = [samples[j] for j in rng.integers(0, len(samples), batch_size)]
        cards, valid, _, aL, tL, tm = batch(pick, dummy, rng)
        gi = torch.tensor([gidx[s['obj'].get('group', 'all')] for s in pick])
        lp = posterior(*model.params(cards, valid, gi), aL, valid)
        nll = -(torch.logsumexp(lp+tL, -1)*tm).sum()/tm.sum().clamp_min(1)
        opt.zero_grad()
        nll.backward()
        opt.step()
        if log and (it+1) % 500 == 0:
            log(f'restricted prior ({mode}) step {it+1}/{steps} nll {nll.item():.4f}')
    model.gidx = gidx
    return model.eval()


class RestrictedHazard:
    """compare()-compatible wrapper (hazard on GRID) for a fitted RestrictedPrior."""
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def hazard(self, samples, K):
        dummy = {g: dict(median_N=1., sigma_obj=1., sigma_region=1.) for g in self.model.groups}
        cards, valid, _, _, _, _ = batch(samples, dummy, None, K)
        gi = torch.tensor([self.model.gidx.get(s['obj'].get('group', 'all'), 0) for s in samples])
        aL = rows_loglik([s.get('arc_rows', []) for s in samples], K)
        return hazard_on_grid(posterior(*self.model.params(cards, valid, gi), aL, valid))
