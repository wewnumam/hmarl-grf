"""Run ONE full (learned 3-level) HMARL episode and write GRF dumps for video.

Same action-selection as scripts/eval_full_compare.py (greedy, legal-action
mask, clock 25/5).  With no --checkpoint the policy is randomly initialised
(= behaviour of "episode 1", before any gradient step).

Usage:
  python3 scripts/render_full_episode.py --checkpoint <ckpt.pt> --out <dir> --seed 0
  python3 scripts/render_full_episode.py --out <dir> --seed 0   # random init
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import ACTION_NAMES, create_raw_env, extract_game_state, get_action_mask
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_ROLES
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--scenario', default=None)
    ap.add_argument('--num-agents', type=int, default=11)
    ap.add_argument('--render', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location='cpu')
        ck_args = ck.get('args', {}) or {}
        model = FullHMARL(n_macro=ck_args.get('k_macro', 6),
                          n_sub=ck_args.get('k_sub', 6))
        model.load_state_dict(ck['model'])
        meta = {k: v for k, v in ck.items() if isinstance(v, (int, float, str))}
        scenario = args.scenario or ck_args.get('scenario') or '11_vs_11_easy_stochastic'
    else:
        torch.manual_seed(args.seed)
        model = FullHMARL()
        ck_args = {}
        meta = {'note': 'random init (no gradient step)', 'episode_count': 1}
        scenario = args.scenario or '11_vs_11_easy_stochastic'
    model.eval()

    n = args.num_agents
    env = create_raw_env(env_name=scenario, num_agents=n, log_dir=args.out,
                         render=args.render, write_dumps=True, rewards='scoring')
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    roles = [min(int(r), NUM_ROLES - 1)
             for r in list(np.asarray(gs.get('left_team_roles', [])).ravel())[:n]]
    while len(roles) < n:
        roles.append(9)
    macro, subs = 0, [0] * n
    macro_hist, sub_hist = np.zeros(6, dtype=int), np.zeros(6, dtype=int)
    done, step, poss_n, action_counts = False, 0, 0, np.zeros(19, dtype=int)
    trace = []
    while not done and step < EPISODE_MAX_STEPS:
        obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(n)])
        g_t = torch.FloatTensor(obs_vecs.mean(axis=0)).unsqueeze(0)
        with torch.no_grad():
            if step % 25 == 0:
                logits, _ = model.high(g_t)
                macro = int(logits.argmax(dim=-1).item())
                macro_hist[macro] += 1
            if step % 5 == 0:
                logits, _ = model.mid(g_t.repeat(n, 1), torch.LongTensor(roles),
                                      torch.LongTensor([macro] * n))
                subs = [int(x) for x in logits.argmax(dim=-1).tolist()]
                for s in subs:
                    sub_hist[s] += 1
            logits, _ = model.low(torch.FloatTensor(obs_vecs), torch.LongTensor(subs),
                                  g_t.repeat(n, 1), torch.LongTensor(roles))
            mask = torch.from_numpy(get_action_mask(gs))
            actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(obs_raw)
        poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
        for a in actions:
            action_counts[a] += 1
        trace.append({
            't': step,
            'macro': macro,
            'subs': subs,
            'actions': actions,
            'action_names': [ACTION_NAMES[a] for a in actions],
            'ball': [float(x) for x in gs.get('ball', [0, 0, 0])],
            'owner': [int(gs.get('ball_owned_team', -1)), int(gs.get('ball_owned_player', -1))],
            'score': [int(x) for x in gs.get('score', [0, 0])],
            'game_mode': int(gs.get('game_mode', -1)),
            'left': [[float(x), float(y)] for x, y in gs.get('left_team', [])],
            'right': [[float(x), float(y)] for x, y in gs.get('right_team', [])],
        })
        step += 1
    env.close()

    s = gs.get('score', [0, 0])
    summary = {
        'checkpoint': args.checkpoint,
        'checkpoint_meta': meta,
        'scenario': scenario,
        'seed': args.seed,
        'steps': step,
        'score': [int(s[0]), int(s[1])],
        'possession': poss_n / max(1, step),
        'dominant_action_pct': float(action_counts.max() / max(1, action_counts.sum()) * 100),
        'action_counts': [int(x) for x in action_counts],
        'macro_hist': [int(x) for x in macro_hist],
        'subgoal_hist': [int(x) for x in sub_hist],
    }
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, 'trace.json'), 'w') as f:
        json.dump({'roles': roles, 'steps': trace}, f)
    print(json.dumps(summary, indent=2))
    print('dumps:', sorted(x for x in os.listdir(args.out) if x.endswith('.dump')))


if __name__ == '__main__':
    main()
