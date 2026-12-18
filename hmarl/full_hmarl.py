"""Full (learned) hierarchical MARL: three learned policies, no rule-based layer.

Architecture (see docs/FULL_HMARL_DESIGN.md):

    High   π_H(g_H | g_t)                 every K_H steps, 6 macro-goals
    Mid    π_M(g_M | g_t, ρ_i, e(g_H))    every K_M steps, 6 sub-goals per agent
    Low    π_L(a  | o_i, z(g_M))          every step, 19 discrete actions

All three are trained with PPO on the reward accumulated inside their own
segment (FeUdal Networks, Vezhnevets et al. 2017).  Critics are centralised on
the mean-pooled team observation g_t (MAPPO, Yu et al. 2022), which is the
literature-standard answer to credit assignment without hand-crafted per-role
rewards (contrast COMA, Foerster et al. 2018).

g_t is the mean of the eleven 165-dim agent observations: cheap, permutation
invariant, and identical for all agents, so every level sees one team state.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 165
NUM_AGENTS = 11
NUM_ACTIONS = 19
NUM_MACRO = 6
NUM_SUBGOAL = 6
GOAL_EMB = 16
MACRO_EMB = 8
NUM_ROLES = 10
HIDDEN = 256


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = HIDDEN, layers: int = 2):
        super().__init__()
        mods: List[nn.Module] = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        mods += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class HighLevelNet(nn.Module):
    """π_H(g_H | g_t) and V_H(g_t)."""

    def __init__(self, hidden: int = HIDDEN, n_macro: int = NUM_MACRO):
        super().__init__()
        self.trunk = MLP(OBS_DIM, hidden, hidden)
        self.pi = nn.Linear(hidden, n_macro)
        self.v = nn.Linear(hidden, 1)

    def forward(self, g):
        h = self.trunk(g)
        return self.pi(h), self.v(h).squeeze(-1)


class MidLevelNet(nn.Module):
    """π_M(g_M | g_t, ρ_i, e(g_H)) and V_M(g_t)."""

    def __init__(self, hidden: int = HIDDEN, n_sub: int = NUM_SUBGOAL,
                 macro_emb: int = MACRO_EMB, n_roles: int = NUM_ROLES,
                 n_macro: int = NUM_MACRO):
        super().__init__()
        self.role_emb = nn.Embedding(n_roles, 8)
        self.macro_emb = nn.Embedding(n_macro, macro_emb)
        self.trunk = MLP(OBS_DIM + 8 + macro_emb, hidden, hidden)
        self.pi = nn.Linear(hidden, n_sub)
        self.v = nn.Linear(hidden, 1)

    def forward(self, g, role, macro):
        x = torch.cat([g, self.role_emb(role), self.macro_emb(macro)], dim=-1)
        h = self.trunk(x)
        return self.pi(h), self.v(h).squeeze(-1)


class LowLevelNet(nn.Module):
    """π_L(a | o_i, z(g_M)) with a role-conditioned centralised critic.

    2026-12-16: the critic used to be a single MLP over the team state, so every
    agent received the SAME advantage: with an identical team reward the policy
    gradient of the eleven agents pointed in the same direction and cancelled
    (measured: low-level policy loss == -0.0007, entropy stuck at 2.33 of
    ln(19)=2.94).  Conditioning the baseline on the agent's ROLE restores a
    distinct advantage per role, which is the minimal form of per-agent credit
    assignment (cf. agent-specific critics in MAPPO, Yu et al. 2022; COMA,
    Foerster et al. 2018).  It is not a reward hack: no extra reward term is
    introduced, only the baseline is allowed to know who it is estimating for.
    """

    def __init__(self, hidden: int = HIDDEN, n_actions: int = NUM_ACTIONS,
                 goal_emb: int = GOAL_EMB, n_sub: int = NUM_SUBGOAL,
                 n_roles: int = NUM_ROLES):
        super().__init__()
        self.goal_emb = nn.Embedding(n_sub, goal_emb)
        self.trunk = MLP(OBS_DIM + goal_emb, hidden, hidden)
        self.pi = nn.Linear(hidden, n_actions)
        self.role_emb = nn.Embedding(n_roles, 8)
        self.critic = MLP(OBS_DIM + 8, hidden, hidden)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs, goal, g_team, role):
        h = self.trunk(torch.cat([obs, self.goal_emb(goal)], dim=-1))
        logits = self.pi(h)
        hv = self.critic(torch.cat([g_team, self.role_emb(role)], dim=-1))
        return logits, self.v(hv).squeeze(-1)


class FullHMARL(nn.Module):
    """Container for the three learned levels.

    n_macro / n_sub are hyperparameters (defaults 6/6).  They are exposed
    because the "why 6?" question is answered by a sweep, not by argument; see
    scripts/sweep_k.py and docs/FULL_HMARL_DESIGN.md.
    """

    def __init__(self, hidden: int = HIDDEN, n_macro: int = NUM_MACRO,
                 n_sub: int = NUM_SUBGOAL):
        super().__init__()
        self.n_macro = n_macro
        self.n_sub = n_sub
        self.high = HighLevelNet(hidden, n_macro=n_macro)
        self.mid = MidLevelNet(hidden, n_sub=n_sub, n_macro=n_macro)
        self.low = LowLevelNet(hidden, n_sub=n_sub)

    def forward(self, *args, **kwargs):  # pragma: no cover - module container
        raise NotImplementedError("call the level networks directly")


# ---------------------------------------------------------------------------
# Rollout buffer for one decision level
# ---------------------------------------------------------------------------
class LevelBuffer:
    """Stores decisions of one level.

    A level decision can cover several agents at once (mid and low level decide
    for all eleven agents on their clock), so entries are appended one per
    (agent, decision) and `add_reward` credits every entry opened since the last
    `end()`.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.entries: List[Dict] = []
        self._open_idx: List[int] = []

    def begin_many(self, feats_list: List[Dict], actions, logps, values,
                   legal_list: Optional[List[np.ndarray]] = None):
        self._open_idx = []
        for k in range(len(feats_list)):
            self.entries.append({
                'feats': feats_list[k],
                'action': int(actions[k]),
                'logp': float(logps[k]),
                'value': float(values[k]),
                'reward': 0.0,
                'legal': None if legal_list is None else legal_list[k],
            })
            self._open_idx.append(len(self.entries) - 1)

    def begin(self, feats: Dict, action: int, logp: float, value: float,
              legal: Optional[np.ndarray] = None):
        self.begin_many([feats], [action], [logp], [value],
                        None if legal is None else [legal])

    def add_reward(self, r: float):
        for i in self._open_idx:
            self.entries[i]['reward'] += float(r)

    def add_reward_vec(self, vec):
        """Credit one reward per open entry (per-agent reward).

        GRF returns a per-player reward vector (each player's own checkpoint
        events).  Summing it and sharing the total destroys the only
        agent-level attribution the simulator provides, which is why the
        low-level policy loss stayed at zero.
        """
        vec = list(vec)
        for k, i in enumerate(self._open_idx):
            if k < len(vec):
                self.entries[i]['reward'] += float(vec[k])

    def end(self):
        self._open_idx = []

    def __len__(self):
        return len(self.entries)


def ppo_update_level(optimizer, params, buffer: LevelBuffer, forward_fn,
                     gamma: float = 0.99, lam: float = 0.95, epochs: int = 4,
                     minibatch: int = 256, clip: float = 0.2, ent_coef: float = 0.01,
                     vf_coef: float = 0.5, device: str = 'cpu') -> Dict[str, float]:
    """PPO on one level's decision buffer.

    forward_fn(feats, legal) -> (logits, value) with the level's own networks.
    Rewards inside a level are already segment sums, so the level runs on its own
    clock (one decision = one step for that level).
    """
    if len(buffer) == 0:
        return {}
    R = np.zeros(len(buffer), dtype=np.float32)
    adv = np.zeros(len(buffer), dtype=np.float32)
    last = 0.0
    for t in reversed(range(len(buffer))):
        r = buffer.entries[t]['reward']
        v = buffer.entries[t]['value']
        R[t] = r + gamma * last
        last = R[t]
    # GAE on level steps (no terminals inside the rollout)
    gae, nxt = 0.0, 0.0
    for t in reversed(range(len(buffer))):
        v = buffer.entries[t]['value']
        r = buffer.entries[t]['reward']
        delta = r + gamma * nxt - v
        gae = delta + gamma * lam * gae
        adv[t] = gae
        nxt = v

    # 2026-12-17: academy 3v1 run produced NaN logits after ~5 updates.  Guard
    # both the data and the step: a single non-finite reward poisons returns,
    # advantages, and then every weight in the network.
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    adv = np.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(R).all() or not np.isfinite(adv).all():
        return {'skipped': True, 'reason': 'non-finite returns'}

    idx = np.arange(len(buffer))
    stats = {'pi': 0.0, 'v': 0.0, 'ent': 0.0, 'n': 0}
    skipped = 0
    for _ in range(epochs):
        np.random.shuffle(idx)
        for s in range(0, len(buffer), minibatch):
            batch = idx[s:s + minibatch]
            feats = _stack_feats([buffer.entries[i]['feats'] for i in batch], device)
            acts = torch.LongTensor([buffer.entries[i]['action'] for i in batch]).to(device)
            old_lp = torch.FloatTensor([buffer.entries[i]['logp'] for i in batch]).to(device)
            ret = torch.FloatTensor(R[batch]).to(device)
            a = torch.FloatTensor(adv[batch]).to(device)
            a = (a - a.mean()) / (a.std() + 1e-8)
            legal = None
            if buffer.entries[batch[0]]['legal'] is not None:
                legal = torch.BoolTensor(
                    np.stack([buffer.entries[i]['legal'] for i in batch])).to(device)

            logits, value = forward_fn(feats, legal)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(acts)
            entropy = dist.entropy().mean()
            ratio = torch.exp(lp - old_lp)
            s1 = ratio * a
            s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a
            pi_loss = -torch.min(s1, s2).mean()
            v_scale = max(float(ret.std()), 1e-3)
            v_loss = nn.functional.mse_loss(value / v_scale, ret / v_scale)
            loss = pi_loss + vf_coef * v_loss - ent_coef * entropy
            if not torch.isfinite(loss):
                skipped += 1
                continue
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            optimizer.step()
            stats['pi'] += float(pi_loss)
            stats['v'] += float(v_loss)
            stats['ent'] += float(entropy)
            stats['n'] += 1
    n = max(1, stats['n'])
    return {'pi': stats['pi'] / n, 'v': stats['v'] / n, 'ent': stats['ent'] / n,
            'n_decisions': len(buffer), 'skipped': skipped}


def _stack_feats(feats: List[Dict], device: str) -> Dict[str, torch.Tensor]:
    out = {}
    for k in feats[0].keys():
        vals = [f[k] for f in feats]
        if isinstance(vals[0], np.ndarray):
            out[k] = torch.FloatTensor(np.stack(vals)).to(device)
        else:
            out[k] = torch.LongTensor(np.asarray(vals)).to(device)
    return out
