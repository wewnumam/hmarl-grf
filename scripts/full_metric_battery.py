"""Metric + mechanism battery for the FULL (learned three-level) checkpoints.

The manuscript's headline architecture trains all three levels (`hmarl/full_hmarl.py`,
`scripts/train_full.py`).  The RCI v2 and FAI batteries so far were measured on the
rule-based upper levels; this script measures the same instruments on a
full-learned checkpoint, with the RCI reference pinned to a team that is
independent of the scored policy.

Protocol
  reference  action distribution q_{rho,c} fitted from `--ref-episodes` rollouts of
             the hand-written slot-walker (formation) team, then held FIXED for
             every arm scored here, so values are comparable to the rule-based table.
  arms       learned (greedy, K_H=25, K_M=5) and random, same episodes/scenario.
  metrics    RCI* (role-permutation normalised), RCI raw, FAI, GF/GA/possession,
             plus mechanism usage: macro and sub-goal histograms, per-timestep
             sub-goal differentiation entropy.

Usage:
  PYTHONPATH=. python3 scripts/full_metric_battery.py \
      --checkpoint eksperimen_2026-12/checkpoints_full4/hmarl_full.pt \
      --episodes 30 --ref-episodes 8 --scenario 11_vs_11_stochastic \
      --out eval_full4_battery.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hmarl.env import (  # noqa: E402
    create_raw_env, extract_game_state, get_action_mask, get_ball_position,
    get_player_position, NUM_AGENTS,
)
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_ROLES  # noqa: E402
from hmarl.metrics import formation_adherence_index  # noqa: E402
from hmarl.rci_v2 import RoleCoherenceIndexV2, step_record  # noqa: E402
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS  # noqa: E402
from rci_discrimination import (  # noqa: E402
    act_formation, cliffs_delta, mannwhitney, boot_ci,
)
from rci_v2_discrimination import fit_reference  # noqa: E402

DEVICE = 'cpu'
K_H, K_M = 25, 5


def _roles(gs, n):
    r = [int(x) for x in np.asarray(gs.get('left_team_roles', [])).ravel()[:n]]
    while len(r) < n:
        r.append(9)
    return [min(x, NUM_ROLES - 1) for x in r]


def rollout(model, env, mode, n_agents, rng, state, collect_ref=False):
    res = env.reset()
    gs = extract_game_state(res[0] if isinstance(res, tuple) else res)
    steps, gstates = [], []
    macro_hist, sub_hist, sub_entropy = np.zeros(6), np.zeros(6), []
    done, step, poss, bx = False, 0, 0, 0.0
    macro, subs = 0, [0] * n_agents
    while not done and step < EPISODE_MAX_STEPS:
        roles = _roles(gs, n_agents)
        obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(n_agents)])
        g_t = torch.FloatTensor(obs_vecs.mean(axis=0)).unsqueeze(0)

        if mode == 'random':
            actions = [int(rng.integers(0, 19)) for _ in range(n_agents)]
        elif mode == 'formation':
            actions = act_formation(gs, state, rng)
        else:
            with torch.no_grad():
                if step % K_H == 0:
                    logits, _ = model.high(g_t)
                    macro = int(logits.argmax(dim=-1).item())
                if step % K_M == 0:
                    logits, _ = model.mid(g_t.repeat(n_agents, 1),
                                          torch.LongTensor(roles),
                                          torch.LongTensor([macro] * n_agents))
                    subs = [int(x) for x in logits.argmax(dim=-1).tolist()]
                logits, _ = model.low(torch.FloatTensor(obs_vecs),
                                      torch.LongTensor(subs),
                                      g_t.repeat(n_agents, 1),
                                      torch.LongTensor(roles))
                mask = torch.from_numpy(get_action_mask(gs))
                actions = [int(a) for a in
                           logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]

        if mode == 'learned':
            macro_hist[macro] += 1
            for s in subs:
                sub_hist[min(s, 5)] += 1
            c = np.bincount(np.asarray(subs, dtype=int), minlength=6)
            p = c / max(1, c.sum())
            p = p[p > 0]
            sub_entropy.append(float(-(p * np.log(p)).sum() / np.log(6)))

        pos = [get_player_position(gs, 'left', i) for i in range(n_agents)]
        steps.append(step_record(gs, actions, list(gs.get('ball', [0, 0, 0]))[:2], pos))
        gstates.append(gs)

        r = env.step(actions)
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(r[0])
        poss += 1 if gs.get('ball_owned_team', -1) == 0 else 0
        bx += float(get_ball_position(gs)[0])
        step += 1

    s = gs.get('score', [0, 0])
    fai, _ = formation_adherence_index(gstates) if gstates else (0.0, 0.0)
    out = {'steps': steps, 'roles': _roles(gs, n_agents),
           'gf': int(s[0]), 'ga': int(s[1]), 'poss': poss / max(1, step),
           'ball_x': bx / max(1, step), 'fai': float(fai)}
    if mode == 'learned':
        out['macro_share'] = (macro_hist / max(1, macro_hist.sum())).tolist()
        out['sub_share'] = (sub_hist / max(1, sub_hist.sum())).tolist()
        out['sub_entropy'] = float(np.mean(sub_entropy)) if sub_entropy else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--scenario', default='11_vs_11_stochastic')
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--ref-episodes', type=int, default=8)
    ap.add_argument('--num-agents', type=int, default=NUM_AGENTS)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default='eval_full_battery.json')
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location=DEVICE)
    model = FullHMARL(n_macro=ck['args'].get('k_macro', 6),
                      n_sub=ck['args'].get('k_sub', 6))
    model.load_state_dict(ck['model'])
    model.eval()
    print(f"loaded {args.checkpoint} (k_macro={model.n_macro}, k_sub={model.n_sub}, "
          f"step={ck.get('global_step')})", flush=True)

    rng = np.random.default_rng(args.seed)
    state = {}

    # ---- reference team: hand-written slot-walker, independent of the policy ----
    env = create_raw_env(env_name=args.scenario, num_agents=args.num_agents, rewards='scoring')
    ref_eps = [rollout(None, env, 'formation', args.num_agents, rng, state)
               for _ in range(args.ref_episodes)]
    ref = fit_reference([{'steps': e['steps'], 'roles': e['roles']} for e in ref_eps])
    print(f"reference fitted on {len(ref_eps)} formation episodes", flush=True)

    results, scored = {}, {}
    for mode in ('learned', 'random'):
        eps = [rollout(model, env, mode, args.num_agents, rng, state)
               for _ in range(args.episodes)]
        vals = [ref.score(e['steps'], e['roles'], normalize=True) for e in eps]
        rci_star = [v['rci_star'] for v in vals]
        rci = [v['rci'] for v in vals]
        lo, hi = boot_ci(rci_star)
        results[mode] = {
            'n': len(eps),
            'rci_star_mean': float(np.mean(rci_star)), 'rci_star_ci': [lo, hi],
            'rci_mean': float(np.mean(rci)),
            'fai_mean': float(np.mean([e['fai'] for e in eps])),
            'gf_total': int(sum(e['gf'] for e in eps)),
            'ga_total': int(sum(e['ga'] for e in eps)),
            'gd_per_ep': float(np.mean([e['gf'] - e['ga'] for e in eps])),
            'poss': float(np.mean([e['poss'] for e in eps])),
            'ball_x': float(np.mean([e['ball_x'] for e in eps])),
        }
        if mode == 'learned':
            results[mode]['macro_share'] = np.mean([e['macro_share'] for e in eps], axis=0).tolist()
            results[mode]['sub_share'] = np.mean([e['sub_share'] for e in eps], axis=0).tolist()
            results[mode]['sub_entropy'] = float(np.mean([e['sub_entropy'] for e in eps]))
        scored[mode] = rci_star
        r = results[mode]
        print(f"[{mode:8s}] n={r['n']:3d} RCI*={r['rci_star_mean']:.3f} [{lo:.3f},{hi:.3f}] "
              f"RCI={r['rci_mean']:.3f} FAI={r['fai_mean']:.3f} "
              f"GD/ep={r['gd_per_ep']:+.2f} GF={r['gf_total']} GA={r['ga_total']} "
              f"poss={r['poss']:.3f}", flush=True)
    env.close()

    p = mannwhitney(scored['learned'], scored['random'])
    d = cliffs_delta(scored['learned'], scored['random'])
    results['learned_vs_random'] = {
        'diff': results['learned']['rci_star_mean'] - results['random']['rci_star_mean'],
        'p_greater': p, 'cliffs_delta': float(d)}
    print(f"  learned vs random: diff={results['learned_vs_random']['diff']:+.3f} "
          f"p={p:.4g} cliff={d:+.2f}")

    with open(args.out, 'w') as fh:
        json.dump({'checkpoint': args.checkpoint, 'scenario': args.scenario,
                   'episodes': args.episodes, 'ref_episodes': args.ref_episodes,
                   'results': results}, fh, indent=2)
    print('written', args.out)


if __name__ == '__main__':
    main()
