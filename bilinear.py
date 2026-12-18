"""Normalized bilinear predictor, its training loss, and a Gauss-Newton planner.

    z_{t+1} = A z_t + Q(z_t) M a_t + r(z_t, a_t),   Q(z) = orth(B + C z),  r _|_ span(Q M E)

Ported from the bilinear world model's reproduce.py as an alternative to LeWM's
ARPredictor / LeJEPA loss / CEM solver. Nothing here changes the LeWM path:

- predictor: `Residual(Bilinear(...))`, plugged into `jepa.JEPA` with an identity
  action encoder (config/train/model/bilinear.yaml)
- loss: `bilinear_loss`, used by train.py when `objective: bilinear`
  (config/train/experiment/bilinear.yaml)
- planner: `GaussNewtonSolver`, a stable-worldmodel solver (config/eval/solver/gauss_newton.yaml)
"""

import math
import time

import numpy as np
import torch
from torch import nn

GAIN_FLOOR = 0.02  # ridge on the analytic inverse: a = (M^T M + floor^2 I)^-1 M^T Q^T (z' - A z)


# ----------------------------------------------------------------------------- predictor


def chol_qr(U):
    """Q of the reduced QR of U with diag(R) > 0, as Q = U R^-1 with R^T R = U^T U.
    Batched, no host synchronisation; degeneracy handled by a relative ridge and a diagonal floor."""
    with torch.autocast("cuda", enabled=False):
        U = U.float()
        G = U.transpose(-1, -2) @ U
        eye = torch.eye(G.shape[-1], device=G.device, dtype=G.dtype)
        dg = G.diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp_min(1e-12)[..., None, None]
        R = torch.linalg.cholesky_ex(G + 1e-10 * dg * eye, upper=True).L
        d = R.diagonal(dim1=-2, dim2=-1)
        floor = 1e-6 * d.abs().amax(-1, keepdim=True).clamp_min(1e-12)
        R = R - torch.diag_embed(d) + torch.diag_embed(d.abs().clamp_min(floor))
        return torch.nan_to_num(torch.linalg.solve_triangular(R, U, upper=True, left=False))


class Bilinear(nn.Module):
    """z' = A z + Q(z) M a,  Q(z) = orth(B + C z),  M learned (init I).

    get_A returns Q (orthonormal columns), so the action Jacobian is Q M and the
    inverse a = M^-1 Q^T (z' - A z) is an exact left-inverse (ridge GAIN_FLOOR^2).

    action_dim is the flattened action chunk: frameskip * env action dim."""

    def __init__(self, embed_dim, action_dim):
        super().__init__()
        self.embed_dim, self.action_dim = embed_dim, action_dim
        self.A_mat = nn.Parameter(torch.eye(embed_dim))
        self.B = nn.Parameter(torch.randn(embed_dim, action_dim) / math.sqrt(embed_dim))
        self.C = nn.Parameter(torch.zeros(embed_dim, action_dim, embed_dim))
        self.M_raw = nn.Parameter(torch.eye(action_dim))

    def f_auto(self, z):
        return torch.einsum("dk,...k->...d", self.A_mat.to(z.dtype), z)

    def raw_frame(self, z):
        return self.B.to(z.dtype) + torch.einsum("dmk,...k->...dm", self.C.to(z.dtype), z)

    def get_A(self, z):
        return chol_qr(self.raw_frame(z)).to(z.dtype)

    def get_M(self, z=None):
        return self.M_raw.float()

    def forward(self, z, a):
        coords = torch.einsum("ij,...j->...i", self.M_raw.to(a.dtype), a)
        return self.f_auto(z) + torch.einsum("...dm,...m->...d", self.get_A(z), coords)

    def inverse(self, z, z_next):
        coords = torch.einsum("...dm,...d->...m", self.get_A(z), z_next - self.f_auto(z))
        with torch.autocast("cuda", enabled=False):
            c, M = coords.float(), self.get_M()
            I = torch.eye(self.action_dim, device=c.device, dtype=torch.float32)
            flat = c.reshape(-1, M.shape[-1])
            sol = torch.linalg.solve(M.T @ M + GAIN_FLOOR ** 2 * I, (flat @ M).T).T
        return sol.reshape(c.shape).to(coords.dtype)


class Residual(nn.Module):
    """z' = S(z, a) + r(z, a) with r orthogonal to the coherent control directions.

    P(z) = orth(Q(z) M E), E the substep-mean selector. Since P depends on z only,
    P^T dr/da = 0 too, so the analytic inverse and the one-step action Jacobian on
    that subspace are the base model's exactly. Trained on detached latents against
    a detached target: no gradient from the residual reaches the encoder.

    Works as a drop-in `predictor` for `jepa.JEPA`: forward(emb, act) maps
    (B, T, D), (B, T, A) -> (B, T, D), one independent step per time index."""

    def __init__(self, base, dev_steps, hidden_dim=1024, depth=3, init_scale=0.1):
        super().__init__()
        self.base = base
        self.embed_dim, self.action_dim = base.embed_dim, base.action_dim
        self.dev_steps = dev_steps
        self.substep_dim = self.action_dim // dev_steps
        layers = [nn.LayerNorm(self.embed_dim + self.action_dim),
                  nn.Linear(self.embed_dim + self.action_dim, hidden_dim), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, self.embed_dim))
        self.res_net = nn.Sequential(*layers)
        with torch.no_grad():
            self.res_net[-1].weight.mul_(init_scale)
            self.res_net[-1].bias.mul_(init_scale)

    def get_A(self, z):
        return self.base.get_A(z)

    def get_M(self, z=None):
        return self.base.get_M(z)

    def f_auto(self, z):
        return self.base.f_auto(z)

    def inverse(self, z, z_next):
        return self.base.inverse(z, z_next)

    def coherent_basis(self):
        E = torch.zeros(self.action_dim, self.substep_dim, device=self.base.B.device)
        for i in range(self.substep_dim):
            E[i::self.substep_dim, i] = 1.0 / self.dev_steps
        return E

    def proj_basis(self, z):
        A = self.base.get_A(z.detach()).detach()
        with torch.autocast("cuda", enabled=False):
            U = torch.einsum("...dm,mk->...dk", A.float(), self.base.get_M().detach() @ self.coherent_basis())
            Q = torch.linalg.qr(U)[0] if torch.is_grad_enabled() else chol_qr(U)
        return Q.to(A.dtype)

    def project_off(self, v, z):
        P = self.proj_basis(z).to(v.dtype)
        return v - torch.einsum("...dm,...m->...d", P, torch.einsum("...dm,...d->...m", P, v))

    def residual(self, z, a, detach_input=False):
        zin = z.detach() if detach_input else z
        return self.project_off(self.res_net(torch.cat([zin, a.to(zin.dtype)], dim=-1)), z)

    def affine_only(self, z, a):
        return self.base(z, a)

    def forward(self, z, a):
        return self.base(z, a) + self.residual(z, a)


# ----------------------------------------------------------------------------- loss


def bilinear_loss(model, emb, act, inv_weight, inv_target="full", frameskip=5, res_rollout=2):
    """L = ||S(z,a) - z'||^2 + lam * ||a_hat - a||^2 + L_res + L_res_rollout.

    The forward term supervises the AFFINE map; the residual is fitted separately on
    detached latents against the detached leftover, so the encoder's objective is the
    structured model's alone.

    model: a `jepa.JEPA` whose predictor is `Residual`
    emb:   (B, T, D) encoder embeddings,  act: (B, T, A) action chunks (identity-encoded)
    Needs T >= res_rollout + 2."""
    assert emb.size(1) >= res_rollout + 2, (
        f"bilinear loss needs num_steps >= res_rollout + 2 = {res_rollout + 2}, got {emb.size(1)}"
    )
    res = model.predictor
    z0, a0 = emb[:, :1], act[:, :1]
    pred = res.affine_only(z0, a0)
    tgt = emb[:, 1:2]
    losses = {"forward_loss": (pred - tgt).pow(2).mean()}

    with torch.no_grad():
        tgt_r = res.project_off((tgt - pred).detach(), z0.detach())
    r = res.residual(z0.detach(), a0, detach_input=True)
    losses["res_loss"] = (r - tgt_r).pow(2).mean()

    zhat = (pred + r).detach()                        # residual rollout: its own predictions
    roll = 0.0
    for k in range(1, res_rollout + 1):
        ak, ztrue = act[:, k:k + 1], emb[:, k + 1:k + 2].detach()
        with torch.no_grad():
            base = res.affine_only(zhat, ak)
            t = res.project_off(ztrue - base, zhat)
        rk = res.residual(zhat, ak, detach_input=True)
        roll = roll + (rk - t).pow(2).mean()
        zhat = (base + rk).detach()
    losses["res_roll_loss"] = roll / max(res_rollout, 1)

    a_hat, a_true = res.inverse(emb[:, :-1], emb[:, 1:]), act[:, :-1]
    if inv_target == "coherent":                      # the identifiable part of the chunk
        a_hat = a_hat.reshape(*a_hat.shape[:-1], frameskip, -1).mean(-2)
        a_true = a_true.reshape(*a_true.shape[:-1], frameskip, -1).mean(-2)
    elif inv_target != "full":
        raise ValueError(f"inv_target must be 'full' or 'coherent', got {inv_target!r}")
    losses["inverse_loss"] = (a_hat - a_true).pow(2).mean()
    losses["loss"] = (losses["forward_loss"] + losses["res_loss"] + losses["res_roll_loss"]
                      + inv_weight * losses["inverse_loss"])
    return losses


# ----------------------------------------------------------------------------- planner


class GaussNewtonSolver:
    """Damped Gauss-Newton on the stacked action sequence, as a stable-worldmodel solver.

        L = 1/2 ||z_H(a) - z*||^2 + c/2 ||a||^2

    mode "fdcoh": the endpoint Jacobian restricted to the coherent subspace
    (per-step substep-mean action) from ONE batched directional-difference rollout
    through the true model -- residual included, no autodiff.
    mode "exact": reverse-mode Jacobian of the H-step rollout (torch.func).
    Both take a damped Cholesky step and a batched backtracking line search on the
    true nonlinear cost.

    Works in the normalized action space the policy uses (WorldModelPolicy un-normalizes
    the returned actions); pass the action StandardScaler as `action_scaler` so the env's
    action bounds are mapped into that space for clamping."""

    GOAL, ACT, DAMP, EPS, TOL = 1.0, 0.01, 1e-4, 1e-3, 1e-6
    STEPS = (1.0, 0.5, 0.25, 0.125)

    def __init__(self, model, device="cuda", seed=0, action_scaler=None, mode="fdcoh",
                 max_iter=40, n_cands=0, cand_scale=0.5, coh_blocks=0, coh_sub=-1, init_greedy=0.0):
        if mode not in ("fdcoh", "exact"):
            raise ValueError(f"mode must be 'fdcoh' or 'exact', got {mode!r}")
        self.model, self.device, self.seed = model, device, seed
        self.scaler, self.mode, self.max_iter = action_scaler, mode, max_iter
        self.n_cands, self.cand_scale = n_cands, cand_scale
        self.coh_blocks, self.coh_sub, self.init_greedy = coh_blocks, coh_sub, init_greedy
        self.call_log = []

    # -- solver protocol
    def configure(self, *, action_space, n_envs, config):
        low = np.asarray(action_space.low, dtype=np.float32)
        high = np.asarray(action_space.high, dtype=np.float32)
        low, high = (low[0] if low.ndim > 1 else low).reshape(-1), (high[0] if high.ndim > 1 else high).reshape(-1)
        self.raw_dim = low.shape[0]
        if self.scaler is not None:
            low = self.scaler.transform(low.reshape(1, -1))[0]
            high = self.scaler.transform(high.reshape(1, -1))[0]
        k = int(config.action_block)
        self.low = torch.as_tensor(np.tile(low, k), dtype=torch.float32, device=self.device)
        self.high = torch.as_tensor(np.tile(high, k), dtype=torch.float32, device=self.device)
        self._n_envs, self.cfg = int(n_envs), config

    @property
    def n_envs(self):
        return self._n_envs

    @property
    def action_dim(self):
        return self.raw_dim * int(self.cfg.action_block)

    @property
    def horizon(self):
        return self.cfg.horizon

    def __call__(self, *a, **k):
        return self.solve(*a, **k)

    def solve(self, info_dict, init_action=None):
        t0 = time.time()
        with torch.no_grad():
            z0 = self.model.encode({"pixels": info_dict["pixels"].to(self.device)})["emb"][:, -1]
            zg = self.model.encode({"pixels": info_dict["goal"].to(self.device)})["emb"][:, -1]
        a, cost, iters = self._solve(z0.float(), zg.float(), init_action)
        self.call_log.append({"planning_time_ms": (time.time() - t0) * 1e3, "iterations": iters,
                              "cost": float(cost.mean())})
        return {"actions": a.detach().cpu(), "cost": cost.detach().cpu().tolist()}

    # -- internals
    def _predict(self, z, a):
        """One model step on (N, D) latents and (N, action_dim) action chunks."""
        act_emb = self.model.action_encoder(a.unsqueeze(1))
        return self.model.predict(z.unsqueeze(1), act_emb).squeeze(1)

    def _clamp(self, a):
        return torch.clamp(a, self.low, self.high)

    def _init(self, init_action, B):
        H, m = self.horizon, self.action_dim
        a = (torch.zeros(B, 0, m, device=self.device) if init_action is None
             else init_action.to(self.device).float())
        if a.shape[1] < H:
            a = torch.cat([a, torch.zeros(B, H - a.shape[1], m, device=self.device)], 1)
        return self._clamp(a[:, :H])

    def _rollout(self, z0, a):
        z, zs = z0, [z0]
        for t in range(a.shape[1]):
            z = self._predict(z, a[:, t])
            zs.append(z)
        return torch.stack(zs, 1)

    def _cost(self, zs, a, zg):
        return 0.5 * self.GOAL * (zs[:, -1] - zg).pow(2).sum(-1) + 0.5 * self.ACT * a.pow(2).sum((-1, -2))

    def _E(self, H, m, blocks, m_sub):
        E = torch.zeros(H * m, len(blocks) * m_sub, device=self.device)
        nsub = m // m_sub
        for j, t in enumerate(blocks):
            for i in range(m_sub):
                E[t * m + i:(t + 1) * m:m_sub, j * m_sub + i] = 1.0 / nsub
        return E

    def _greedy(self, z0, zg, H):
        """Resolved rate: a = M^-1 Q(z)^T (z* - A z), rolled along the model. One GN step from a = 0."""
        P = self.model.predictor
        M = P.get_M().to(self.device)
        z, out = z0, []
        for _ in range(H):
            d = zg - P.f_auto(z)
            coords = torch.einsum("...dm,...d->...m", P.get_A(z), d)
            a = torch.linalg.solve(M.T @ M + GAIN_FLOOR ** 2 * torch.eye(M.shape[0], device=M.device),
                                   (coords @ M).T).T
            a = self._clamp(a)
            out.append(a)
            z = self._predict(z, a)
        return torch.stack(out, 1)

    def _grad(self, z0, a):
        """C^T e = d/da of 1/2 ||z_H(a) - z*||^2, one reverse pass through the rollout."""
        a = a.detach().requires_grad_(True)
        with torch.enable_grad():
            zH = self._rollout(z0, a)[:, -1]
            return torch.autograd.grad((0.5 * (zH - self._zg).pow(2).sum()), a)[0].reshape(a.shape[0], -1)

    def _candidates(self, z0, zg, a0):
        """Global look before the local solve: warm start, the steepest-descent direction at three
        scales, and random sequences; all scored by ONE batched rollout, per-task best wins."""
        B, H, m = a0.shape
        K = H * m
        cands = [a0]
        d = -self._grad(z0, a0)
        d = d / d.norm(dim=1).clamp_min(1e-8)[:, None] * (self.cand_scale * K ** 0.5)
        cands += [a0 + sc * d.reshape(B, H, m) for sc in (0.25, 0.5, 1.0)]
        g = torch.Generator(device=self.device).manual_seed(self.seed * 7919 + 1)
        n_rnd = max(self.n_cands - len(cands), 0)
        rnd = torch.randn(B, n_rnd, H, m, device=self.device, generator=g) * self.cand_scale
        cands += [a0 + rnd[:, i] for i in range(n_rnd)]
        nc = len(cands)
        C = self._clamp(torch.stack(cands, 1).reshape(B * nc, H, m))
        cost = self._cost(self._rollout(z0.repeat_interleave(nc, 0), C), C,
                          zg.repeat_interleave(nc, 0)).reshape(B, nc)
        return C.reshape(B, nc, H, m)[torch.arange(B, device=self.device), cost.argmin(1)]

    def _jac_exact(self, z0, a):
        B, H, m = a.shape

        def roll(flat, z):
            zz, seq = z, flat.reshape(H, m)
            for t in range(H):
                zz = self._predict(zz[None], seq[t][None])[0]
            return zz
        return torch.func.vmap(torch.func.jacrev(roll))(a.reshape(B, H * m), z0)

    def _solve(self, z0, zg, init_action):
        B = z0.shape[0]                    # the policy may re-plan for a subset of the envs
        H, m = self.horizon, self.action_dim
        K = H * m
        a = self._init(init_action, B)
        self._zg = zg
        if self.init_greedy > 0:
            a = self._clamp(self._greedy(z0, zg, H) * self.init_greedy)
        elif self.n_cands > 0:
            a = self._candidates(z0, zg, a)
        zs = self._rollout(z0, a)
        cost = self._cost(zs, a, zg)
        steps = torch.tensor(self.STEPS, device=self.device)
        iters = 0
        for it in range(self.max_iter):
            iters = it + 1
            flat = a.reshape(B, K)
            if self.mode == "fdcoh":
                m_sub = self.raw_dim if self.coh_sub == 0 else (2 if self.coh_sub < 0 else self.coh_sub)
                nb = self.coh_blocks if 0 < self.coh_blocks < H else H
                E = self._E(H, m, [(it * nb + j) % H for j in range(nb)], m_sub)
                Kc = E.shape[1]
                wide = torch.cat([flat.unsqueeze(1), flat.unsqueeze(1) + self.EPS * E.T.unsqueeze(0)], 1)
                zH = self._rollout(z0.repeat_interleave(Kc + 1, 0),
                                   wide.reshape(B * (Kc + 1), H, m))[:, -1].reshape(B, Kc + 1, -1)
                C = ((zH[:, 1:] - zH[:, :1]) / self.EPS).transpose(1, 2)
                e = zH[:, 0] - zg
                g = self.GOAL * torch.einsum("bnk,bn->bk", C, e) + self.ACT * (flat @ E)
                Hm = self.GOAL * (C.transpose(1, 2) @ C) + (self.ACT + self.DAMP) * torch.eye(Kc, device=self.device)
                L = torch.linalg.cholesky_ex(Hm).L
                delta = torch.nan_to_num(torch.cholesky_solve(-g.unsqueeze(-1), L)).squeeze(-1) @ E.T
            else:
                C = self._jac_exact(z0, a)
                e = zs[:, -1] - zg
                g = self.GOAL * torch.einsum("bnk,bn->bk", C, e) + self.ACT * flat
                Hm = self.GOAL * (C.transpose(1, 2) @ C) + (self.ACT + self.DAMP) * torch.eye(K, device=self.device)
                delta = torch.linalg.solve(Hm, -g.unsqueeze(-1)).squeeze(-1)

            S = len(self.STEPS)
            trial = self._clamp(a.unsqueeze(1) + steps.view(1, S, 1, 1) * delta.reshape(B, H, m).unsqueeze(1))
            zt = self._rollout(z0.repeat_interleave(S, 0), trial.reshape(B * S, H, m))
            ct = self._cost(zt, trial.reshape(B * S, H, m), zg.repeat_interleave(S, 0)).reshape(B, S)
            better = ct < cost.unsqueeze(1)
            ok = better.any(1)
            first = torch.argmax(better.to(torch.int8), 1)
            idx = torch.arange(B, device=self.device)
            a = torch.where(ok.view(B, 1, 1), trial[idx, first], a)
            zs = torch.where(ok.view(B, 1, 1), zt.reshape(B, S, *zt.shape[1:])[idx, first], zs)
            new = torch.where(ok, ct[idx, first], cost)
            gain, cost = cost - new, new
            if not bool(ok.any()) or (gain.max().item() < self.TOL and delta.norm(dim=-1).max().item() < self.TOL):
                break
        return a, cost, iters
