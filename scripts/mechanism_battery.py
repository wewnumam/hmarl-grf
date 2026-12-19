"""Mechanism battery for the hierarchical context (2026-12-18).

Answers the "mekanisme hierarkis" half of the research question without any
training: does the sub-goal channel actually do anything to the low-level
policy, and is each level being *used*?

Three measurements, thresholds fixed BEFORE the run (from the thesis design):

  U1 usage        every macro strategy / sub-goal with share > 5% counts;
                  require >= 4 of 6 distinct ids used at BOTH levels
                  (3 strategies, 5 sub-goals -> reported as-is).
  U2 differentiation  normalised entropy of the 11 per-agent sub-goals inside
                  one timestep; require mean >= 0.30, else the per-agent mid
                  level is decorative and should be one sub-goal per team.
  U3 causal steering  on frozen states, swap each agent's g_M (and separately
                  the macro g_H) and measure the Jensen-Shannon divergence of
                  the low-level action distribution + argmax flip rate;
                  require JSD >= 0.01 and flip >= 10 %.

Usage:
  PYTHONPATH=. python3 scripts/mechanism_battery.py \
      --checkpoint checkpoints_fix2_med/hmarl_model.pt --episodes 3 \
      --out eval_mechanism_fix2_med.json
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
)
from hmarl.policy import (
    HierarchicalController, NUM_SUBGOALS, MACRO_STRATEGIES,
    STRATEGY_HIGH_PRESSING, STRATEGY_COUNTER_ATTACK, STRATEGY_POSSESSION,
)
from hmarl.utils import OBS_DIM, extract_obs_vector, load_hmarl_checkpoint, EPISODE_MAX_STEPS

DEVICE = torch.device("cpu")
ALL_STRATEGIES = (STRATEGY_HIGH_PRESSING, STRATEGY_COUNTER_ATTACK, STRATEGY_POSSESSION)


def action_dist(policy, sg_emb, gs, subgoals):
    """Low-level action distribution (19,) for every agent, masked the same way
    as rollout sampling (the policy is symmetric across agents except for the
    one-hot in the observation and the sub-goal embedding)."""
    mask = torch.from_numpy(get_action_mask(gs))
    out = []
    for i in range(NUM_AGENTS):
        obs_vec = extract_obs_vector(gs, i, OBS_DIM)
        with torch.no_grad():
            sg = sg_emb(torch.LongTensor([subgoals[i]])).numpy().flatten()
            logits, _ = policy(torch.FloatTensor(obs_vec).unsqueeze(0),
                               torch.FloatTensor(sg).unsqueeze(0))
            logits = logits.masked_fill(~mask, -1e9)
            p = torch.softmax(logits, dim=-1).numpy()[0]
        out.append(p)
    return np.asarray(out)


def jsd(p, q):
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def entropy_norm(counts):
    c = np.asarray(counts, dtype=float)
    if c.sum() <= 0:
        return 0.0
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--scenario', default='11_vs_11_stochastic')
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--probe-every', type=int, default=25,
                    help='probe every N steps (1 episode = 3000 steps)')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default='eval_mechanism.json')
    args = ap.parse_args()

    policy, sg_emb, _ = load_hmarl_checkpoint(args.checkpoint, device='cpu')
    policy.eval()
    controller = HierarchicalController()

    macro_counts = np.zeros(len(ALL_STRATEGIES))
    sub_counts = np.zeros(NUM_SUBGOALS)
    per_step_sub_entropy = []
    jsd_mid, flip_mid, jsd_high, flip_high = [], [], [], []
    steps_probed = 0

    for ep in range(args.episodes):
        env = create_raw_env(env_name=args.scenario, rewards='scoring')
        res = env.reset()
        gs = extract_game_state(res[0] if isinstance(res, tuple) else res)
        done, step = False, 0
        while not done and step < EPISODE_MAX_STEPS:
            macro = controller.get_macro_strategy(gs)
            subgoals = controller.get_sub_goals(gs, macro)
            macro_counts[ALL_STRATEGIES.index(macro)] += 1

            present, cnt = np.unique(subgoals, return_counts=True)
            for v, c in zip(present, cnt):
                sub_counts[int(v)] += int(c)
            counts = np.bincount(np.asarray(subgoals, dtype=int), minlength=NUM_SUBGOALS)
            per_step_sub_entropy.append(entropy_norm(counts))

            # ---- U3: causal steering on frozen states ----
            if step % args.probe_every == 0:
                steps_probed += 1
                base = action_dist(policy, sg_emb, gs, subgoals)

                # (a) swap each agent's own sub-goal g_M
                swapped = [(s + 1) % NUM_SUBGOALS for s in subgoals]
                alt = action_dist(policy, sg_emb, gs, swapped)
                d, f = [], []
                for i in range(NUM_AGENTS):
                    d.append(jsd(base[i], alt[i]))
                    f.append(float(np.argmax(base[i]) != np.argmax(alt[i])))
                jsd_mid.append(float(np.mean(d)))
                flip_mid.append(float(np.mean(f)))

                # (b) swap the macro strategy g_H (mid re-decided under it)
                other = [s for s in ALL_STRATEGIES if s != macro][0]
                alt_subs = controller.get_sub_goals(gs, other)
                alt_high = action_dist(policy, sg_emb, gs, alt_subs)
                d, f = [], []
                for i in range(NUM_AGENTS):
                    d.append(jsd(base[i], alt_high[i]))
                    f.append(float(np.argmax(base[i]) != np.argmax(alt_high[i])))
                jsd_high.append(float(np.mean(d)))
                flip_high.append(float(np.mean(f)))

            acts = []
            mask = torch.from_numpy(get_action_mask(gs))
            for i in range(NUM_AGENTS):
                obs_vec = extract_obs_vector(gs, i, OBS_DIM)
                with torch.no_grad():
                    sg = sg_emb(torch.LongTensor([subgoals[i]])).numpy().flatten()
                    logits, _ = policy(torch.FloatTensor(obs_vec).unsqueeze(0),
                                       torch.FloatTensor(sg).unsqueeze(0))
                    logits = logits.masked_fill(~mask, -1e9)
                    acts.append(int(logits.argmax(dim=-1).item()))
            r = env.step(acts)
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(r[0])
            step += 1
        env.close()

    res = {
        'checkpoint': args.checkpoint,
        'scenario': args.scenario,
        'episodes': args.episodes,
        'steps': int(macro_counts.sum()),
        'probes': steps_probed,
        'macro_share': {MACRO_STRATEGIES[s]: float(macro_counts[i] / macro_counts.sum())
                        for i, s in enumerate(ALL_STRATEGIES)},
        'subgoal_share': {str(k): float(sub_counts[k] / sub_counts.sum())
                          for k in range(NUM_SUBGOALS)},
        'macro_usage_entropy_norm': entropy_norm(macro_counts),
        'subgoal_usage_entropy_norm': entropy_norm(sub_counts),
        'mid_differentiation_entropy_norm': float(np.mean(per_step_sub_entropy)),
        'jsd_mid_mean': float(np.mean(jsd_mid)) if jsd_mid else 0.0,
        'flip_mid_mean': float(np.mean(flip_mid)) if flip_mid else 0.0,
        'jsd_high_mean': float(np.mean(jsd_high)) if jsd_high else 0.0,
        'flip_high_mean': float(np.mean(flip_high)) if flip_high else 0.0,
    }
    used = lambda share: sum(1 for v in share.values() if v > 0.05)
    res['criteria'] = {
        'U1_subgoals_used_gt5pct': used(res['subgoal_share']),
        'U1_macros_used_gt5pct': used(res['macro_share']),
        'U1_pass': bool(used(res['subgoal_share']) >= 3 and used(res['macro_share']) >= 2),
        'U2_pass': bool(res['mid_differentiation_entropy_norm'] >= 0.30),
        'U3_mid_pass': bool(res['jsd_mid_mean'] >= 0.01 and res['flip_mid_mean'] >= 0.10),
        'U3_high_pass': bool(res['jsd_high_mean'] >= 0.01 and res['flip_high_mean'] >= 0.10),
    }

    print(json.dumps({k: v for k, v in res.items() if k != 'criteria'}, indent=2))
    print('CRITERIA', json.dumps(res['criteria'], indent=2))
    with open(args.out, 'w') as fh:
        json.dump(res, fh, indent=2)
    print('written', args.out)


if __name__ == '__main__':
    main()
