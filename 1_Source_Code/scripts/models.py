"""Model code shared by all experiments: basic MLP B, M1 fixture-load gate, M2 Dixon-Coles goal head.

Model(kind, head):
  kind  'b'      basic MLP on the 16 form features
        'gated'  B+M1: context encoder fused into the hidden layer by a learned gate
        'concat' context appended to the MLP input (ablation of the gate)
  head  'softmax' three-class logits (cross-entropy)
        'dc'      M2: expected goals + Dixon-Coles low-score correction, trained on score likelihood
        'poisson' M2 without the correction (independent Poisson), the proposal's fallback
Every head exposes class_probs(); score heads also expose score_nll() and the score grid.
"""
import math
import numpy as np
import torch
from torch import nn

MAX_GOALS = 10                    # score grid 0..10 per side; targets above 10 are clipped
RHO_LIMIT = 0.2
_GOALS = torch.arange(MAX_GOALS + 1, dtype=torch.float32)
_LOG_FACT = torch.lgamma(_GOALS + 1)

def poisson_log_pmf(lam):
    """lam: (n,) -> (n, MAX_GOALS+1) log P(k; lam) for k = 0..MAX_GOALS."""
    return _GOALS * torch.log(lam).unsqueeze(1) - lam.unsqueeze(1) - _LOG_FACT

def dc_tau(lam_h, lam_a, rho):
    """Dixon & Coles (1997) correction for 0-0, 1-0, 0-1, 1-1; ones elsewhere. Shape (n, G, G)."""
    n = lam_h.shape[0]
    tau = torch.ones(n, MAX_GOALS + 1, MAX_GOALS + 1)
    tau[:, 0, 0] = 1 - lam_h * lam_a * rho
    tau[:, 0, 1] = 1 + lam_h * rho
    tau[:, 1, 0] = 1 + lam_a * rho
    tau[:, 1, 1] = 1 - rho
    return tau.clamp_min(1e-6)

def score_matrix(lam_h, lam_a, rho=None):
    """P(home goals = i, away goals = j), normalised over the 0..MAX_GOALS grid. Shape (n, G, G)."""
    joint = torch.exp(poisson_log_pmf(lam_h).unsqueeze(2) + poisson_log_pmf(lam_a).unsqueeze(1))
    if rho is not None:
        joint = joint * dc_tau(lam_h, lam_a, rho)
    return joint / joint.sum((1, 2), keepdim=True)

class Diverged(RuntimeError):
    """Training produced a non-finite stop-set loss before any finite one; the caller records the config as diverged."""

def outcome_probs(grid):
    """Score grid -> (n, 3) probabilities in class order H, D, A."""
    home = torch.tril(grid, diagonal=-1).sum((1, 2))         # i > j
    draw = torch.diagonal(grid, dim1=1, dim2=2).sum(1)
    away = torch.triu(grid, diagonal=1).sum((1, 2))
    return torch.stack([home, draw, away], 1)

class Model(nn.Module):
    def __init__(self, kind, form_dim, ctx_dim, mask_cols, head='softmax', dropout=0.3, hidden=32):
        """ctx_dim: inputs per side; mask_cols: per-side coverage-mask columns (M1 ignores context when none is set);
        hidden: width of the shared hidden vector h (trunk 2*hidden -> hidden; default 64 -> 32)."""
        super().__init__()
        self.kind, self.head_kind, self.ctx_dim, self.mask_cols = kind, head, ctx_dim, list(mask_cols)
        in_dim = form_dim + (2 * ctx_dim if kind == 'concat' else 0)
        self.trunk = nn.Sequential(nn.Linear(in_dim, 2 * hidden), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, 3 if head == 'softmax' else 2)
        if head == 'dc':
            self.rho_raw = nn.Parameter(torch.zeros(()))
        if kind == 'gated':
            self.phi = nn.Sequential(nn.Linear(ctx_dim, 16), nn.ReLU(), nn.Linear(16, 16))
            self.fuse = nn.Linear(48, hidden)
            self.gate = nn.Linear(2 * hidden, hidden)
            nn.init.constant_(self.gate.bias, -2.0)                 # start close to B

    def hidden(self, x, c):
        """Hidden vector and the M1 gate (None for 'b' and 'concat')."""
        if self.kind == 'concat':
            return self.trunk(torch.cat([x, c], 1)), None
        h = self.trunk(x)
        if self.kind == 'b':
            return h, None
        d = self.ctx_dim
        ch, ca = self.phi(c[:, :d]), self.phi(c[:, d:])
        # any source observed on either side; not sched_ok alone, or dropping the schedule would also silence absences
        m = c[:, self.mask_cols + [d + k for k in self.mask_cols]].amax(1, keepdim=True)
        ctx = self.fuse(torch.cat([ch, ca, ch - ca], 1)) * m
        g = torch.sigmoid(self.gate(torch.cat([h, ctx], 1)))
        return h + g * ctx, g

    def rho(self):
        return RHO_LIMIT * torch.tanh(self.rho_raw) if self.head_kind == 'dc' else None

    def forward(self, x, c, return_gate=False):
        """softmax head: logits; score heads: (lam_home, lam_away). Optionally also the gate."""
        h, g = self.hidden(x, c)
        out = self.head(h)
        if self.head_kind != 'softmax':
            lam = nn.functional.softplus(out) + 1e-3
            out = (lam[:, 0], lam[:, 1])
        return (out, g) if return_gate else out

    def grid(self, out):
        return score_matrix(out[0], out[1], self.rho())

    def class_probs(self, out):
        if self.head_kind == 'softmax':
            return torch.softmax(out, 1)
        return outcome_probs(self.grid(out))

    def class_log_probs(self, out):
        if self.head_kind == 'softmax':
            return torch.log_softmax(out, 1)
        return torch.log(self.class_probs(out).clamp_min(1e-12))

    def score_nll(self, out, hg, ag):
        """Mean negative log-likelihood of the observed (clipped) score."""
        grid = self.grid(out)
        hg, ag = hg.clamp_max(MAX_GOALS).long(), ag.clamp_max(MAX_GOALS).long()
        return -torch.log(grid[torch.arange(len(hg)), hg, ag].clamp_min(1e-12)).mean()

def make_loss(model, aux_ce=0.0):
    """softmax: cross-entropy on H/D/A. Score heads: score NLL (+ optional cross-entropy weight aux_ce)."""
    def loss(out, y, hg, ag):
        ce = nn.functional.nll_loss(model.class_log_probs(out), y)
        if model.head_kind == 'softmax':
            return ce
        return model.score_nll(out, hg, ag) + (aux_ce * ce if aux_ce else 0.0)
    return loss

def train(model, seed, xs, cs, ys, goals=None, aux_ce=0.0, lr=1e-3, weight_decay=1e-4, max_epochs=300, patience=20):
    """Fit on 'fit', early-stop on the H/D/A log loss of 'stop' (the primary metric, comparable across heads).
    The caller builds the model after seeding (torch.manual_seed(seed)) so initial weights depend on the seed only.
    goals: {split: (n, 2) array of FTHG, FTAG}; required for score heads (never defaulted: zeros would mean 0-0)."""
    if model.head_kind != 'softmax' and goals is None:
        raise ValueError(f"head '{model.head_kind}' trains on score likelihood and needs goals")
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = make_loss(model, aux_ce)
    g = goals if goals is not None else {k: np.zeros((len(ys[k]), 2), np.float32) for k in ys}   # unused by softmax
    t = {k: (torch.tensor(xs[k]), torch.tensor(cs[k]), torch.tensor(ys[k]), torch.tensor(g[k][:, 0]), torch.tensor(g[k][:, 1]))
         for k in xs}
    best, best_state, wait, curve = math.inf, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        xf, cf, yf, hf, af = t['fit']
        for idx in torch.randperm(len(xf)).split(128):
            opt.zero_grad()
            loss_fn(model(xf[idx], cf[idx]), yf[idx], hf[idx], af[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            xs_, cs_, ys_ = t['stop'][:3]
            stop_loss = nn.functional.nll_loss(model.class_log_probs(model(xs_, cs_)), ys_).item()
        curve.append(round(stop_loss, 4))
        if not math.isfinite(stop_loss):
            if best_state is None:
                raise Diverged(f'non-finite stop loss at epoch {epoch + 1}')
            break                                                     # keep the last finite best
        if stop_loss < best - 1e-4:
            best, best_state, wait = stop_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, len(curve), curve

def predict(model, x, c):
    """Class probabilities (n, 3); for score heads also expected goals (n, 2)."""
    with torch.no_grad():
        out = model(torch.tensor(x), torch.tensor(c))
        probs = model.class_probs(out).numpy()
        lam = None if model.head_kind == 'softmax' else torch.stack(out, 1).numpy()
    return probs, lam
