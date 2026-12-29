"""Matched-protocol evaluation for the old gated HMARL checkpoints (faktorial 2x2).

Protocol follows eval_full_compare.py: scenario 11_vs_11_easy_stochastic, greedy
masked actions, seeded environment, plus the same online coordination metrics.

Usage:
  python scripts/eval_compare.py --checkpoint checkpoints_ckpt3m/hmarl_model.pt \
     --episodes 20 --seed 99 --out eval_ckpt3m_s99.json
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
    get_ball_position,
)
from hmarl.policy import HierarchicalController
from hmarl.utils import OBS_DIM, extract_obs_vector, load_hmarl_checkpoint, \
    EPISODE_MAX_STEPS, set_seed
from scripts.eval_full_compare import _step_metrics, COORD_KEYS

DEVICE = torch.device('cpu')


def run_episode(policy, sg_emb, controller, env, mode, rng):
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    st = {'acc': {k: 0.0 for k in COORD_KEYS}, 'sub_vals': set(),
          'sub_switches': 0, 'sub_blocks': 0, 'prev_subs': None,
          'pass_att': 0, 'pass_ok': 0, 'shots': 0, 'slides': 0,
          'pending': [], 'step': 0, 'rec': [], 'loss_t0': None, 'owned_prev': None}
    done, step, bx, poss_n = False, 0, 0.0, 0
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
        st['step'] = step
        _step_metrics(gs, actions, [], True, st)
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(obs_raw)
        bx += float(get_ball_position(gs)[0])
        poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
        step += 1
    score = gs.get('score', [0, 0])
    n = max(1, step)
    out = {'gf': int(score[0]), 'ga': int(score[1]),
           'gd': int(score[0]) - int(score[1]),
           'poss': poss_n / n, 'ball_x': bx / n}
    out.update({k: st['acc'][k] / n for k in COORD_KEYS})
    out.update({'pass_att': st['pass_att'], 'pass_ok': st['pass_ok'],
                'shots': st['shots'], 'slides': st['slides'],
                'sub_switches': 0, 'sub_blocks': 0, 'sub_block_len': 0.0,
                'sub_unique': 0,
                'rec_events': len(st['rec']),
                'rec_steps_mean': float(np.mean(st['rec'])) if st['rec'] else 0.0})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--modes', default='learned')
    ap.add_argument('--seed', type=int, default=99)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    policy, sg_emb, _ = load_hmarl_checkpoint(args.checkpoint, device='cpu')
    policy.eval()
    controller = HierarchicalController()
    rng = np.random.default_rng(args.seed)

    results = {}
    for mode in args.modes.split(','):
        env = create_raw_env(env_name=args.scenario, rewards='scoring')
        rows = [run_episode(policy, sg_emb, controller, env, mode, rng)
                for _ in range(args.episodes)]
        env.close()
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg['gd_total'] = int(sum(r['gd'] for r in rows))
        agg['ga_total'] = int(sum(r['ga'] for r in rows))
        agg['gf_total'] = int(sum(r['gf'] for r in rows))
        agg['n'] = len(rows)
        agg['per_episode'] = {k: [float(r[k]) for r in rows] for k in rows[0]}
        results[mode] = agg
        print(f"[{mode:8s}] n={len(rows)} GF={agg['gf_total']} GA={agg['ga_total']} "
              f"GD={agg['gd_total']:+d} GD/ep={agg['gd']:+.2f} poss={agg['poss']:.3f} "
              f"ball_x={agg['ball_x']:+.3f}", flush=True)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'checkpoint': args.checkpoint, 'scenario': args.scenario,
                       'results': results}, f, indent=2)
        print('written', args.out)


if __name__ == '__main__':
    main()
