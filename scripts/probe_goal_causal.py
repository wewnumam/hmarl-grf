"""Causal-steering probe for the learned hierarchy.

Question the reviewers will ask: do the high-level macro-goal and the mid-level
sub-goal actually steer the low-level policy, or are they decorative?

Protocol (thresholds fixed before the run, see docs/FULL_HMARL_DESIGN.md):
  * sample K states from a rollout;
  * for each state, recompute the low-level action distribution with (a) the
    original goals, (b) every alternative macro-goal (mid-level re-decided),
    (c) every alternative sub-goal per agent;
  * measure Jensen-Shannon divergence (base 2) between distributions and the
    fraction of agents whose argmax action flips.

Pass criterion used for the thesis claim: mean JSD >= 0.01 and flip >= 10%.

Usage:
  python scripts/probe_goal_causal.py --checkpoint checkpoints_full3m/hmarl_full.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import (
    create_raw_env, extract_game_state, get_action_mask, get_ball_position,
    get_player_position,
)
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_AGENTS, NUM_MACRO, NUM_SUBGOAL, NUM_ROLES
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS

DEVICE = 'cpu'


def jsd(p, q, eps=1e-12):
    p = np.clip(p, eps, 1.0); q = np.clip(q, eps, 1.0)
    p = p / p.sum(); q = q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def low_dist(model, obs_vecs, subgoals, g_t, mask, roles):
    logits, _ = model.low(torch.FloatTensor(obs_vecs),
                          torch.LongTensor(subgoals),
                          torch.FloatTensor(g_t).repeat(NUM_AGENTS, 1),
                          torch.LongTensor(roles))
    logits = logits.masked_fill(~torch.from_numpy(mask), -1e9)
    return torch.softmax(logits, dim=-1).numpy()


@torch.no_grad()
def mid_goals(model, g_t, roles, macro):
    logits, _ = model.mid(torch.FloatTensor(g_t).repeat(NUM_AGENTS, 1),
                          torch.LongTensor(roles),
                          torch.LongTensor([macro] * NUM_AGENTS))
    return logits.argmax(dim=-1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--states', type=int, default=40)
    ap.add_argument('--out', default='probe_goal_causal.json')
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model = FullHMARL()
    model.load_state_dict(ckpt['model'])
    model.eval()

    env = create_raw_env(env_name=args.scenario, rewards='scoring')
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    roles = [min(int(r), NUM_ROLES - 1)
             for r in np.asarray(gs.get('left_team_roles', [0] * 11)).ravel()[:11]]

    macro_jsd, macro_flip, sub_jsd, sub_flip = [], [], [], []
    done, step = False, 0
    sample_every = max(1, EPISODE_MAX_STEPS // args.states)
    while not done and step < EPISODE_MAX_STEPS:
        obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(NUM_AGENTS)])
        g_t = obs_vecs.mean(axis=0)
        mask = get_action_mask(gs)

        logits, _ = model.high(torch.FloatTensor(g_t).unsqueeze(0))
        macro = int(logits.argmax(dim=-1).item())
        subs = mid_goals(model, g_t, roles, macro)
        base = low_dist(model, obs_vecs, subs, g_t, mask, roles)

        if step % sample_every == 0:
            # ---- macro swap: mid-level re-decided under the new macro ----
            for m in range(NUM_MACRO):
                if m == macro:
                    continue
                subs_m = mid_goals(model, g_t, roles, m)
                d = low_dist(model, obs_vecs, subs_m, g_t, mask, roles)
                macro_jsd.append(float(np.mean([jsd(base[i], d[i]) for i in range(NUM_AGENTS)])))
                macro_flip.append(float(np.mean([base[i].argmax() != d[i].argmax()
                                                 for i in range(NUM_AGENTS)])))
            # ---- sub-goal swap: one agent at a time ----
            for i in range(NUM_AGENTS):
                for s_alt in range(NUM_SUBGOAL):
                    if s_alt == subs[i]:
                        continue
                    subs2 = list(subs); subs2[i] = s_alt
                    d = low_dist(model, obs_vecs, subs2, g_t, mask, roles)
                    sub_jsd.append(float(jsd(base[i], d[i])))
                    sub_flip.append(float(base[i].argmax() != d[i].argmax()))

        actions = [int(a) for a in torch.from_numpy(base).argmax(dim=-1)]
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(obs_raw)
        step += 1

    out = {
        'macro_swap': {'mean_jsd': float(np.mean(macro_jsd)) if macro_jsd else 0.0,
                        'mean_flip': float(np.mean(macro_flip)) if macro_flip else 0.0,
                        'n': len(macro_jsd)},
        'subgoal_swap': {'mean_jsd': float(np.mean(sub_jsd)) if sub_jsd else 0.0,
                        'mean_flip': float(np.mean(sub_flip)) if sub_flip else 0.0,
                        'n': len(sub_jsd)},
        'pass_macro': bool(macro_jsd and np.mean(macro_jsd) >= 0.01 and np.mean(macro_flip) >= 0.10),
        'pass_subgoal': bool(sub_jsd and np.mean(sub_jsd) >= 0.01 and np.mean(sub_flip) >= 0.10),
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
