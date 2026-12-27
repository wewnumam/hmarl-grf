"""Matched evaluation for the full (learned) HMARL checkpoints.

Greedy policy vs random policy on the same scenario, same number of episodes,
so goal difference is directly comparable.  Prints and writes a small JSON.

Usage:
  python scripts/eval_full_compare.py --checkpoint checkpoints_acad11b/hmarl_full.pt \
      --episodes 20 --out eval_acad11b.json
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
)
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_ROLES
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS, set_seed

DEVICE = 'cpu'


def run_episode(model, env, n_agents, mode, rng, flat=False, macro_fixed=None,
                random_subgoal=False):
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    roles = [min(int(r), NUM_ROLES - 1)
             for r in list(np.asarray(gs.get('left_team_roles', [])).ravel())[:n_agents]]
    while len(roles) < n_agents:
        roles.append(9)
    macro, subs = 0, [0] * n_agents
    done, step, poss_n, bx = False, 0, 0, 0.0
    while not done and step < EPISODE_MAX_STEPS:
        obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(n_agents)])
        g_t = torch.FloatTensor(obs_vecs.mean(axis=0)).unsqueeze(0)
        if mode == 'random':
            actions = [int(rng.integers(0, 19)) for _ in range(n_agents)]
        else:
            with torch.no_grad():
                if flat:
                    macro, subs = 0, [0] * n_agents
                    logits, _ = model.low(torch.FloatTensor(obs_vecs),
                                          torch.LongTensor(subs),
                                          g_t.repeat(n_agents, 1),
                                          torch.LongTensor(roles))
                    mask = torch.from_numpy(get_action_mask(gs))
                    actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
                    r = env.step(actions)
                    obs_raw = r[0]
                    done = bool(r[2] or (len(r) == 5 and r[3]))
                    gs = extract_game_state(obs_raw)
                    poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
                    bx += float(get_ball_position(gs)[0])
                    step += 1
                    continue
                if step % 25 == 0:
                    logits, _ = model.high(g_t)
                    macro = (macro_fixed if macro_fixed is not None
                             else int(logits.argmax(dim=-1).item()))
                if step % 5 == 0:
                    logits, _ = model.mid(g_t.repeat(n_agents, 1),
                                          torch.LongTensor(roles),
                                          torch.LongTensor([macro] * n_agents))
                    subs = [int(x) for x in logits.argmax(dim=-1).tolist()]
                    if random_subgoal:
                        subs = [int(x) for x in rng.integers(0, model.n_sub, n_agents)]
                logits, _ = model.low(torch.FloatTensor(obs_vecs),
                                      torch.LongTensor(subs),
                                      g_t.repeat(n_agents, 1),
                                      torch.LongTensor(roles))
                mask = torch.from_numpy(get_action_mask(gs))
                actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(obs_raw)
        poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
        bx += float(get_ball_position(gs)[0])
        step += 1
    s = gs.get('score', [0, 0])
    return {'gf': int(s[0]), 'ga': int(s[1]), 'gd': int(s[0]) - int(s[1]),
            'poss': poss_n / max(1, step), 'ball_x': bx / max(1, step)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--num-agents', type=int, default=11)
    ap.add_argument('--modes', default='learned,random')
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=99)
    ap.add_argument('--flat', action='store_true', help='paksa macro=0 dan sub-goal=0 (ablasi)')
    ap.add_argument('--macro-fixed', type=int, default=None,
                    help='bekukan strategi level tinggi pada indeks ini (uji kontribusi H)')
    ap.add_argument('--random-subgoal', action='store_true',
                    help='ganti keluaran level menengah dengan sub-tujuan acak (ablasi)')
    ap.add_argument('--init-random', action='store_true',
                    help='evaluasi bobot inisialisasi, tanpa memuat checkpoint')
    args = ap.parse_args()

    if args.init_random:
        torch.manual_seed(args.seed)
        model = FullHMARL(n_macro=6, n_sub=6)
    else:
        if not args.checkpoint:
            ap.error('--checkpoint wajib kecuali dengan --init-random')
        ck = torch.load(args.checkpoint, map_location=DEVICE)
        model = FullHMARL(n_macro=ck['args'].get('k_macro', 6),
                          n_sub=ck['args'].get('k_sub', 6))
        model.load_state_dict(ck['model'])
    model.eval()
    set_seed(args.seed)   # env reset (GRF) memakai np.random global; tanpa ini episode tidak dapat diulang
    rng = np.random.default_rng(args.seed)

    env = create_raw_env(env_name=args.scenario, num_agents=args.num_agents,
                         rewards='scoring')
    res = {}
    for mode in args.modes.split(','):
        rows = [run_episode(model, env, args.num_agents, mode, rng, flat=args.flat,
                            macro_fixed=args.macro_fixed,
                            random_subgoal=args.random_subgoal)
                for _ in range(args.episodes)]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg['gd_total'] = int(sum(r['gd'] for r in rows))
        agg['ga_total'] = int(sum(r['ga'] for r in rows))
        agg['gf_total'] = int(sum(r['gf'] for r in rows))
        agg['n'] = len(rows)
        agg['per_episode'] = {'gd': [float(r['gd']) for r in rows],
                              'ga': [float(r['ga']) for r in rows],
                              'gf': [float(r['gf']) for r in rows]}
        res[mode] = agg
        print(f"[{mode:8s}] n={len(rows)} GF={agg['gf_total']} GA={agg['ga_total']} "
              f"GD={agg['gd_total']:+d} GD/ep={agg['gd']:+.2f} poss={agg['poss']:.3f} "
              f"ball_x={agg['ball_x']:+.3f}", flush=True)
    env.close()
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'checkpoint': args.checkpoint, 'scenario': args.scenario,
                       'results': res}, f, indent=2)
        print('written', args.out)


if __name__ == '__main__':
    main()
