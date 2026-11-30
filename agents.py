"""Our own agent architecture + MAPPO (no RL library).

CropAttentionActor : scores every crop option (token = forecast band, suitability, cost, last-season
                     crowding...) with self-attention across the options, so the farmer compares
                     crops against each other. Shared by all farmers; invalid crops are masked.
MarketSetCritic    : centralised critic. Embeds every farmer, attends across the whole district,
                     and has an auxiliary head that predicts the district's supply ratio per crop
                     (market-impact head). centralised=False gives the IPPO local critic.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class CropAttentionActor(nn.Module):
    def __init__(self, Dc, DT, C1, d=64):
        super().__init__()
        self.Dc, self.DT, self.C1 = Dc, DT, C1
        self.ctx, self.tok = mlp(Dc, d), mlp(DT, d)
        self.emb = nn.Embedding(C1, d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.score = mlp(2 * d, 1)

    def forward(self, obs, mask):
        M = obs.shape[0]
        ctx = self.ctx(obs[:, :self.Dc]).unsqueeze(1)
        tok = obs[:, self.Dc:].reshape(M, self.C1, self.DT)
        h = self.tok(tok) + self.emb.weight + ctx
        h2, _ = self.attn(h, h, h)
        logits = self.score(torch.cat([h, h2], -1)).squeeze(-1)
        return logits.masked_fill(~mask, -1e9)


class MarketSetCritic(nn.Module):
    def __init__(self, D, C, d=64, centralised=True):
        super().__init__()
        self.cen = centralised
        self.enc = mlp(D, d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.head = mlp(2 * d if centralised else d, 1)
        self.aux = mlp(d, C)

    def forward(self, obs):                       # obs (B,N,D)
        e = F.relu(self.enc(obs))
        if not self.cen:
            return self.head(e).squeeze(-1), None
        a, _ = self.attn(e, e, e)
        pooled = a.mean(1, keepdim=True)
        v = self.head(torch.cat([e, pooled.expand_as(e)], -1)).squeeze(-1)
        return v, self.aux(pooled.squeeze(1))


class MAPPO:
    def __init__(self, env, centralised=True, lr=3e-4, gamma=0.95, lam=0.9, clip=0.2, ent=0.01,
                 aux_w=0.1, device="cpu"):
        self.env, self.dev = env, device
        self.actor = CropAttentionActor(env.Dc, env.DT, env.C1).to(device)
        self.critic = MarketSetCritic(env.D, env.C1 - 1, centralised=centralised).to(device)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.g, self.lam, self.clip, self.ent, self.aux_w = gamma, lam, clip, ent, aux_w

    def _t(self, x, dt=torch.float32):
        return torch.as_tensor(x, dtype=dt, device=self.dev)

    def logits(self, obs, mask):                  # obs (B,N,D)
        B, N, D = obs.shape
        return self.actor(obs.reshape(-1, D), mask.reshape(-1, mask.shape[-1])).reshape(B, N, -1)

    @torch.no_grad()
    def act(self, obs, mask, greedy=False):
        lg = self.logits(self._t(obs), self._t(mask, torch.bool))
        if greedy:
            return lg.argmax(-1).cpu().numpy(), None
        d = torch.distributions.Categorical(logits=lg)
        a = d.sample()
        return a.cpu().numpy(), d.log_prob(a).cpu().numpy()

    def collect(self, B):
        env = self.env
        obs, T = env.reset(B), env.T
        buf = {k: [] for k in ("obs", "mask", "act", "logp", "rew", "aux")}
        for _ in range(T):
            m = env.mask()
            a, lp = self.act(obs, m)
            nobs, r, done, info = env.step(a)
            for k, v in zip(buf, (obs, m, a, lp, r, info["aux"])):
                buf[k].append(v)
            obs = nobs
        return {k: np.stack(v) for k, v in buf.items()}          # (T,B,...)

    def update(self, buf, epochs=4, mb=4):
        T, B, N, D = buf["obs"].shape
        obs, mask = self._t(buf["obs"]), self._t(buf["mask"], torch.bool)
        act, oldlp, aux = self._t(buf["act"], torch.long), self._t(buf["logp"]), self._t(buf["aux"])
        rew = self._t(buf["rew"])
        with torch.no_grad():
            v = torch.stack([self.critic(obs[t])[0] for t in range(T)])
            adv, last = torch.zeros_like(rew), 0
            for t in reversed(range(T)):
                nxt = v[t + 1] if t + 1 < T else 0
                delta = rew[t] + self.g * nxt - v[t]
                last = delta + self.g * self.lam * last
                adv[t] = last
            ret = adv + v
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        P = T * B
        o, m, a_, lp0, ad, rt, ax = (x.reshape(P, *x.shape[2:]) for x in (obs, mask, act, oldlp, adv, ret, aux))
        for _ in range(epochs):
            perm = torch.randperm(P)
            for idx in perm.chunk(mb):
                lg = self.logits(o[idx], m[idx])
                dist = torch.distributions.Categorical(logits=lg)
                ratio = (dist.log_prob(a_[idx]) - lp0[idx]).exp()
                pl = -torch.min(ratio * ad[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * ad[idx]).mean()
                val, pred = self.critic(o[idx])
                vl = F.mse_loss(val, rt[idx])
                al = F.mse_loss(pred, ax[idx]) if pred is not None else 0.0
                loss = pl + 0.5 * vl + self.aux_w * al - self.ent * dist.entropy().mean()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 0.5); self.opt.step()
        return dict(pl=pl.item(), vl=vl.item(), ent=dist.entropy().mean().item())

    def parameters(self):
        return list(self.actor.parameters()) + list(self.critic.parameters())

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path):
        s = torch.load(path, map_location=self.dev)
        self.actor.load_state_dict(s["actor"]); self.critic.load_state_dict(s["critic"])
