"""Discrimination test for RCI v2 (expert-free), 2026-12-19.

`hmarl/rci_v2.py` estimates the reference action distribution per (role, context)
from the team's OWN play.  Scoring a team against a reference fitted on that same
team is circular, so this script fixes ONE reference arm and scores every arm
against it.  Pre-registered primary analysis:

    reference fitted on the coordinated (formation) arm
    H1  rci_star(formation) > rci_star(random),  Mann-Whitney one-sided p < 0.05
    H2  Cliff's delta >= 0.5

A secondary, cross-fitted reading (reference fitted on the expert arm) is reported
as a robustness check, plus the self-fit diagonal as the control that shows why
the cross-fit is necessary.

Usage:
  PYTHONPATH=. python3 scripts/rci_v2_discrimination.py --episodes 30 \
      --arms formation,random,expert,learned \
      --checkpoint checkpoints_fix2_med/hmarl_model.pt \
      --out eval_rci_v2_discrimination.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from hmarl.env import (  # noqa: E402
    create_raw_env, extract_game_state, NUM_AGENTS, get_player_position,
)
from hmarl.rci_v2 import RoleCoherenceIndexV2, step_record  # noqa: E402
from hmarl.utils import EPISODE_MAX_STEPS  # noqa: E402
from rci_discrimination import (  # noqa: E402
    act_formation, act_random, act_expert, act_learned,
    cliffs_delta, mannwhitney, boot_ci,
)
from hmarl.expert import ExpertPolicyAllAgents  # noqa: E402
from hmarl.policy import HierarchicalController  # noqa: E402
from hmarl.utils import load_hmarl_checkpoint  # noqa: E402

ARM_FN = {'formation': act_formation, 'random': act_random,
          'expert': act_expert, 'learned': act_learned}


def run_arm(arm, scenario, episodes, state, rng):
    """Play `episodes` episodes with `arm`; return per-episode step records."""
    fn = ARM_FN[arm]
    env = create_raw_env(env_name=scenario, rewards='scoring')
    out = []
    for _ in range(episodes):
        res = env.reset()
        gs = extract_game_state(res[0] if isinstance(res, tuple) else res)
        steps, roles = [], None
        done, step = False, 0
        while not done and step < EPISODE_MAX_STEPS:
            roles = [int(r) for r in np.asarray(gs.get('left_team_roles', []))[:NUM_AGENTS]]
            acts = fn(gs, state, rng)
            pos = [get_player_position(gs, 'left', i) for i in range(NUM_AGENTS)]
            steps.append(step_record(gs, acts, list(gs.get('ball', [0, 0, 0]))[:2], pos))
            r = env.step(acts)
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(r[0])
            step += 1
        score = gs.get('score', [0, 0])
        out.append({'steps': steps, 'roles': roles,
                    'gf': int(score[0]), 'ga': int(score[1])})
    env.close()
    return out


def fit_reference(episodes, laplace=1.0):
    ref = RoleCoherenceIndexV2(laplace=laplace)
    for ep in episodes:
        for rec in ep['steps']:
            # add_step wants (game_state, actions, roles); context is already in
            # the record, so feed the counts directly through the same bucket
            c = rec['context']
            for i, a in enumerate(rec['actions']):
                if i >= len(ep['roles']):
                    continue
                r = int(ep['roles'][i])
                if 0 <= r < ref.R and 0 <= int(a) < ref.A:
                    ref.counts[r, c, int(a)] += 1.0
    ref.finalize()
    return ref


def score_arm(ref, episodes):
    vals = []
    for ep in episodes:
        s = ref.score(ep['steps'], ep['roles'], normalize=True)
        vals.append({'rci': s['rci'], 'rci_star': s['rci_star'],
                     'z': s['z'], 'gf': ep['gf'], 'ga': ep['ga']})
    return vals


def summarize(name, vals):
    r = [v['rci_star'] for v in vals]
    lo, hi = boot_ci(r)
    print(f"[{name:9s}] n={len(vals):3d} RCI*={np.mean(r):.3f} [{lo:.3f},{hi:.3f}] "
          f"RCI={np.mean([v['rci'] for v in vals]):.3f} "
          f"z={np.mean([v['z'] for v in vals]):+.2f} "
          f"GD/ep={np.mean([v['gf'] - v['ga'] for v in vals]):+.2f}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='11_vs_11_stochastic')
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--arms', default='formation,random,expert,learned')
    ap.add_argument('--ref-arm', default='formation')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default='eval_rci_v2_discrimination.json')
    args = ap.parse_args()

    state = {'controller': HierarchicalController(), 'expert': ExpertPolicyAllAgents()}
    if 'learned' in args.arms:
        if not args.checkpoint:
            ap.error('--checkpoint required for the learned arm')
        state['policy'], state['sg_emb'], _ = load_hmarl_checkpoint(args.checkpoint, device='cpu')
        state['policy'].eval()

    rng = np.random.default_rng(args.seed)
    data = {}
    for arm in args.arms.split(','):
        data[arm] = run_arm(arm, args.scenario, args.episodes, state, rng)

    results, summary = {}, {}
    for ref_arm in [args.ref_arm] + [a for a in ('expert',) if a in data and a != args.ref_arm]:
        print(f"\n== reference fitted on '{ref_arm}' ==")
        ref = fit_reference(data[ref_arm])
        key = f'ref_{ref_arm}'
        results[key] = {}
        for arm, eps in data.items():
            vals = score_arm(ref, eps)
            results[key][arm] = vals
            summary[f'{key}:{arm}'] = {'mean_rci_star': float(np.mean([v['rci_star'] for v in vals])),
                                       'mean_rci': float(np.mean([v['rci'] for v in vals])),
                                       'n': len(vals)}
            summarize(arm, vals)
        if 'random' in results[key]:
            base = [v['rci_star'] for v in results[key]['random']]
            for arm in results[key]:
                if arm == 'random':
                    continue
                x = [v['rci_star'] for v in results[key][arm]]
                p = mannwhitney(x, base)
                d = cliffs_delta(x, base)
                summary[f'{key}:{arm}_vs_random'] = {
                    'diff': float(np.mean(x) - np.mean(base)),
                    'p_greater': p, 'cliffs_delta': float(d)}
                print(f"  {arm:9s} vs random: diff={np.mean(x)-np.mean(base):+.3f} "
                      f"p={p:.4g} cliff={d:+.2f}")

    # self-fit diagonal: the circular control
    print("\n== self-fit (circular control) ==")
    for arm, eps in data.items():
        ref = fit_reference(eps)
        vals = score_arm(ref, eps)
        results[f'self_{arm}'] = vals
        summarize(f'self-{arm}', vals)

    key = f'ref_{args.ref_arm}'
    f1 = summary.get(f'{key}:formation_vs_random')
    h1 = bool(f1 and f1['p_greater'] < 0.05)
    h2 = bool(f1 and f1['cliffs_delta'] >= 0.5)
    print("\nPRE-REGISTERED (reference = formation):")
    print(f"  H1 formation > random, p<0.05 : {h1}")
    print(f"  H2 cliff >= 0.5               : {h2}")

    with open(args.out, 'w') as fh:
        json.dump({'scenario': args.scenario, 'episodes': args.episodes,
                   'ref_arm': args.ref_arm, 'checkpoint': args.checkpoint,
                   'summary': summary, 'criteria': {'H1': h1, 'H2': h2},
                   'per_episode': {k: v for k, v in results.items()
                                   if k.startswith(('ref_', 'self_'))}},
                  fh, indent=2)
    print('written', args.out)


if __name__ == '__main__':
    main()
