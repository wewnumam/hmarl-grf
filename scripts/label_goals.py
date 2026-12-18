"""Derive the semantics of the learned macro-goals and sub-goals from data.

The goals in the full HMARL are latent indices.  Nothing in training assigns a
name to index 3.  This script labels them empirically: for every macro-goal it
reports the states in which it was chosen (possession state, ball third, lane,
score margin, own numerical advantage), and for every sub-goal it reports which
roles receive it and which action category the agent then takes.

Usage:
  python scripts/label_goals.py --checkpoint checkpoints_full3m2/hmarl_full.pt \
      --episodes 3 --scenario 11_vs_11_easy_stochastic
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import (
    create_raw_env, extract_game_state, get_action_mask, get_ball_position,
    get_player_position, get_action_category,
)
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_AGENTS, NUM_ROLES
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS

DEVICE = 'cpu'
THIRD = ('bertahan', 'tengah', 'menyerang')
LANE = ('kiri', 'tengah', 'kanan')
POSS = ('kita', 'lawan', 'lepas')


def state_tags(gs):
    ball = get_ball_position(gs)
    third = THIRD[min(2, int((ball[0] + 1.0) / (2.0 / 3.0)))]
    lane = LANE[min(2, int((ball[1] + 0.42) / (0.84 / 3.0)))]
    own = gs.get('ball_owned_team', -1)
    poss = POSS[0] if own == 0 else (POSS[1] if own == 1 else POSS[2])
    # numerical advantage near the ball (our players vs theirs within 0.2)
    our = their = 0
    for i in range(NUM_AGENTS):
        if np.linalg.norm(np.asarray(get_player_position(gs, 'left', i)) - np.asarray(ball)) < 0.2:
            our += 1
        if np.linalg.norm(np.asarray(get_player_position(gs, 'right', i)) - np.asarray(ball)) < 0.2:
            their += 1
    adv = 'unggul' if our > their else ('imbang' if our == their else 'kurang')
    return poss, third, lane, adv, our - their


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--out', default='goal_labels.json')
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model = FullHMARL(n_macro=ckpt['args'].get('k_macro', 6),
                      n_sub=ckpt['args'].get('k_sub', 6))
    model.load_state_dict(ckpt['model'])
    model.eval()
    n_macro, n_sub = model.n_macro, model.n_sub

    env = create_raw_env(env_name=args.scenario, rewards='scoring')
    macro_stats = defaultdict(lambda: {'n': 0, 'poss': Counter(), 'third': Counter(),
                                       'lane': Counter(), 'adv': Counter()})
    sub_stats = defaultdict(lambda: {'n': 0, 'role': Counter(), 'action_cat': Counter(),
                                     'ball_dist': []})
    macro_by_episode = []

    for _ in range(args.episodes):
        res = env.reset()
        obs_raw = res[0] if isinstance(res, tuple) else res
        gs = extract_game_state(obs_raw)
        roles = [min(int(r), NUM_ROLES - 1)
                 for r in np.asarray(gs.get('left_team_roles', [0] * 11)).ravel()[:11]]
        macro, subs = 0, [0] * NUM_AGENTS
        ep_macro = Counter()
        done, step = False, 0
        while not done and step < EPISODE_MAX_STEPS:
            obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(NUM_AGENTS)])
            g_t = torch.FloatTensor(obs_vecs.mean(axis=0)).unsqueeze(0)
            with torch.no_grad():
                if step % 50 == 0:
                    logits, _ = model.high(g_t)
                    macro = int(logits.argmax(dim=-1).item())
                    poss, third, lane, adv, _d = state_tags(gs)
                    s = macro_stats[macro]
                    s['n'] += 1
                    s['poss'][poss] += 1
                    s['third'][third] += 1
                    s['lane'][lane] += 1
                    s['adv'][adv] += 1
                    ep_macro[macro] += 1
                if step % 10 == 0:
                    logits, _ = model.mid(g_t.repeat(NUM_AGENTS, 1),
                                          torch.LongTensor(roles),
                                          torch.LongTensor([macro] * NUM_AGENTS))
                    subs = [int(x) for x in logits.argmax(dim=-1).tolist()]
                mask = torch.from_numpy(get_action_mask(gs))
                logits, _ = model.low(torch.FloatTensor(obs_vecs),
                                      torch.LongTensor(subs),
                                      g_t.repeat(NUM_AGENTS, 1),
                                      torch.LongTensor(roles))
                actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]

            ball = np.asarray(get_ball_position(gs))
            for i in range(NUM_AGENTS):
                st = sub_stats[subs[i]]
                st['n'] += 1
                st['role'][roles[i]] += 1
                st['action_cat'][get_action_category(actions[i])] += 1
                st['ball_dist'].append(float(np.linalg.norm(
                    np.asarray(get_player_position(gs, 'left', i)) - ball)))

            r = env.step(actions)
            obs_raw = r[0]
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(obs_raw)
            step += 1
        macro_by_episode.append(dict(ep_macro))
    env.close()

    out = {'macro': {}, 'subgoal': {}, 'macro_per_episode': macro_by_episode}
    for m in range(n_macro):
        s = macro_stats.get(m)
        if not s or s['n'] == 0:
            out['macro'][m] = {'n': 0}
            continue
        out['macro'][m] = {
            'n': s['n'],
            'top_possession': s['poss'].most_common(2),
            'top_third': s['third'].most_common(2),
            'top_lane': s['lane'].most_common(2),
            'top_advantage': s['adv'].most_common(2),
            'label_guess': f"{s['poss'].most_common(1)[0][0]} / {s['third'].most_common(1)[0][0]}",
        }
    for k in range(n_sub):
        s = sub_stats.get(k)
        if not s or s['n'] == 0:
            out['subgoal'][k] = {'n': 0}
            continue
        out['subgoal'][k] = {
            'n': s['n'],
            'top_roles': s['role'].most_common(3),
            'top_action_category': s['action_cat'].most_common(3),
            'mean_ball_distance': float(np.mean(s['ball_dist'])),
        }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
