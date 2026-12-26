"""Dump HMARL (full three-level) traces with roles for RCI* cross-policy comparison.

Usage: python3 scripts/hmarl_trace.py --checkpoint ... --out dumps_rci/hmarl_1 --seed 1
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import create_raw_env, extract_game_state, get_action_mask, get_ball_position
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_ROLES
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS

DEVICE = 'cpu'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--num-agents', type=int, default=11)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location=DEVICE)
    model = FullHMARL(n_macro=ck['args'].get('k_macro', 6),
                      n_sub=ck['args'].get('k_sub', 6))
    model.load_state_dict(ck['model'])
    model.eval()

    env = create_raw_env(env_name=args.scenario, num_agents=args.num_agents,
                         rewards='scoring')
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    n = args.num_agents
    roles = [min(int(r), NUM_ROLES - 1)
             for r in list(np.asarray(gs.get('left_team_roles', [])).ravel())[:n]]
    while len(roles) < n:
        roles.append(9)
    macro, subs = 0, [0] * n
    steps = []
    done, step = False, 0
    while not done and step < EPISODE_MAX_STEPS:
        obs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(n)])
        g_t = torch.FloatTensor(obs.mean(axis=0)).unsqueeze(0)
        with torch.no_grad():
            if step % 25 == 0:
                logits, _ = model.high(g_t)
                macro = int(logits.argmax(dim=-1).item())
            if step % 5 == 0:
                logits, _ = model.mid(g_t.repeat(n, 1),
                                      torch.LongTensor(roles),
                                      torch.LongTensor([macro] * n))
                subs = [int(x) for x in logits.argmax(dim=-1).tolist()]
            logits, _ = model.low(torch.FloatTensor(obs),
                                  torch.LongTensor(subs),
                                  g_t.repeat(n, 1),
                                  torch.LongTensor(roles))
            mask = torch.from_numpy(get_action_mask(gs))
            actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
        steps.append({
            't': step,
            'ball': [float(x) for x in list(gs.get('ball', [0.0, 0.0, 0.0]))[:3]],
            'ball_owned_team': int(gs.get('ball_owned_team', -1)),
            'actions': actions,
            'roles': [int(r) for r in roles],
            'left_team': [[float(p[0]), float(p[1])] for p in gs.get('left_team', [])],
        })
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(obs_raw)
        step += 1

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'trace.json'), 'w') as f:
        json.dump(steps, f)
    score = gs.get('score', [0, 0])
    print('steps', len(steps), 'score', list(score))


if __name__ == '__main__':
    main()
