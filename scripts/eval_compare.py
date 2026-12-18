"""Matched-protocol evaluation: trained HMARL (greedy) vs random policy.

Both modes run on the same scenario with the same number of episodes, so the
goal difference is directly comparable.  This is the protocol used for the
thesis comparison table, and it is the number that answers "does the trained
team concede less / progress more than a random team".

Usage:
  python scripts/eval_compare.py --checkpoint checkpoints_cont3m/hmarl_model.pt \
     --episodes 30 --scenario 11_vs_11_easy_stochastic --out eval_compare_cont3m.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import (
    create_raw_env, extract_game_state, get_action_mask, NUM_AGENTS,
    get_ball_position, get_player_position,
)
from hmarl.policy import HierarchicalController
from hmarl.reward import PassTracker
from hmarl.utils import OBS_DIM, extract_obs_vector, load_hmarl_checkpoint, EPISODE_MAX_STEPS

DEVICE = torch.device("cpu")


def run_episode(policy, sg_emb, controller, env, mode, rng):
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    prev_gs = None
    pt = PassTracker()
    done, step = False, 0
    bx, poss_n, pass_ok = 0.0, 0, 0
    while not done and step < EPISODE_MAX_STEPS:
        if mode == 'random':
            actions = [int(rng.integers(0, 19)) for _ in range(NUM_AGENTS)]
        else:
            macro = controller.get_macro_strategy(gs)
            sub_goals = controller.get_sub_goals(gs, macro)
            mask = torch.from_numpy(get_action_mask(gs)).to(DEVICE)
            actions = []
            for i in range(NUM_AGENTS):
                obs_vec = extract_obs_vector(gs, i, OBS_DIM)
                with torch.no_grad():
                    sg = sg_emb(torch.LongTensor([sub_goals[i]])).cpu().numpy().flatten()
                    logits, _ = policy(
                        torch.FloatTensor(obs_vec).unsqueeze(0).to(DEVICE),
                        torch.FloatTensor(sg).unsqueeze(0).to(DEVICE),
                    )
                    actions.append(int(logits.masked_fill(~mask, -1e9).argmax(dim=-1).item()))
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        prev_gs = gs
        gs = extract_game_state(obs_raw)
        pt.update(gs, prev_gs)
        bx += float(get_ball_position(gs)[0])
        poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
        step += 1
    score = gs.get('score', [0, 0])
    return {
        'gf': int(score[0]), 'ga': int(score[1]),
        'gd': int(score[0]) - int(score[1]),
        'ball_x': bx / max(1, step),
        'poss_frac': poss_n / max(1, step),
        'pass_ok': int(pt.get_stats()['successful']),
        'pass_att': int(pt.get_stats()['attempts']),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--modes', default='learned,random')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    policy, sg_emb, _ = load_hmarl_checkpoint(args.checkpoint, device='cpu')
    policy.eval()
    controller = HierarchicalController()
    rng = np.random.default_rng(args.seed)

    results = {}
    for mode in args.modes.split(','):
        env = create_raw_env(env_name=args.scenario, rewards='scoring')
        eps = [run_episode(policy, sg_emb, controller, env, mode, rng)
               for _ in range(args.episodes)]
        env.close()
        agg = {k: float(np.mean([e[k] for e in eps])) for k in eps[0]}
        agg['gd_sum'] = int(sum(e['gd'] for e in eps))
        agg['gf_sum'] = int(sum(e['gf'] for e in eps))
        agg['ga_sum'] = int(sum(e['ga'] for e in eps))
        agg['episodes'] = len(eps)
        results[mode] = agg
        print(f"[{mode:8s}] n={len(eps)} GF={agg['gf_sum']} GA={agg['ga_sum']} "
              f"GD={agg['gd_sum']:+d} GD/ep={agg['gd']:+.2f} GA/ep={agg['ga']:.2f} "
              f"poss={agg['poss_frac']:.3f} pass_ok/ep={agg['pass_ok']:.2f}", flush=True)

    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'checkpoint': args.checkpoint, 'scenario': args.scenario,
                       'results': results}, f, indent=2)
        print('written', args.out)


if __name__ == '__main__':
    main()
