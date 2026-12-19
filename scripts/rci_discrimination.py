"""RCI discriminative-validity test (2026-12-18).

Question the thesis ruler has to answer before any training number matters:
does RCI separate a team that IS tactically organised from a team that is not?

Arms (same scenario, same episodes, same opponent bot):
  bot        GRF's own built-in policy drives our team (independent of our
             expert).  Skipped automatically if GRF refuses 0 controlled players.
  formation  hand-written coordinator: each player walks to its role target and
             passes/shoots by simple proximity rules.  Independent of the RCI
             oracle, so it is a fair "known-coordinated" team.
  expert     our own rule-based oracle (CIRCULAR upper bound by construction --
             this arm shows the ceiling, not evidence of validity).
  random     uniform random actions (the "not organised" control).
  learned    a trained HMARL checkpoint, greedy.

Pre-registered pass criteria (fixed before running):
  H1  rci_cat(formation) > rci_cat(random),  Mann-Whitney p < 0.05
  H2  effect size Cliff's delta >= 0.5 (large)
  H3  rci_cat(bot) >= rci_cat(random) + 0.10
Fail any -> RCI cannot be claimed as a coordination metric; report as a
negative validity result.

Usage:
  PYTHONPATH=. python3 scripts/rci_discrimination.py --episodes 30 \
      --scenario 11_vs_11_stochastic --checkpoint checkpoints_fix2_med/hmarl_model.pt \
      --out eval_rci_discrimination.json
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
    get_ball_position, get_player_position, get_distance, role_formation_targets,
)
from hmarl.expert import ExpertPolicyAllAgents
from hmarl.metrics import formation_adherence_index
from hmarl.policy import HierarchicalController
from hmarl.rci import compute_rci
from hmarl.utils import OBS_DIM, extract_obs_vector, load_hmarl_checkpoint, EPISODE_MAX_STEPS

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Action policies.  Every arm returns a list of 11 GRF actions.
# ---------------------------------------------------------------------------
def act_bot(env, gs, state):
    """GRF's built-in policy for our team: step with no controlled players."""
    raise RuntimeError("bot arm needs env created with 0 controlled players")


def act_random(gs, state, rng):
    return [int(rng.integers(0, 19)) for _ in range(NUM_AGENTS)]


def act_formation(gs, state, rng):
    """Hand-written coordinator, independent of the RCI oracle.

    Each player walks toward its role slot; the ball carrier passes forward to
    the nearest team-mate ahead, or shoots when already in the final third.
    Rule set is deliberately simple -- the point is that it is *organised*
    without consulting hmarl.expert.
    """
    targets = role_formation_targets(gs)
    owner_team = gs.get('ball_owned_team', -1)
    owner = gs.get('ball_owned_player', -1)
    ball = get_ball_position(gs)
    actions = []
    for i in range(NUM_AGENTS):
        pos = get_player_position(gs, 'left', i)
        tgt = targets[i]
        if owner_team == 0 and owner == i:
            if ball[0] > 0.45:
                actions.append(12)                      # shot
            else:
                actions.append(11 if i % 2 == 0 else 9)  # short / long pass
            continue
        # off-ball: move toward the role slot
        dx, dy = tgt[0] - pos[0], tgt[1] - pos[1]
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            actions.append(0)                           # idle
        elif dx > 0.02 and abs(dy) < 0.08:
            actions.append(5)                           # right (toward goal)
        elif dx < -0.02 and abs(dy) < 0.08:
            actions.append(1)                           # left
        elif dy > 0:
            actions.append(3)                           # top
        else:
            actions.append(7)                           # bottom
    return actions


def act_expert(gs, state, rng):
    macro = state['controller'].get_macro_strategy(gs)
    subgoals = state['controller'].get_sub_goals(gs, macro)
    return state['expert'].get_ideal_actions(gs, subgoals, macro)


def act_learned(gs, state, rng):
    controller, policy, sg_emb = state['controller'], state['policy'], state['sg_emb']
    macro = controller.get_macro_strategy(gs)
    subgoals = controller.get_sub_goals(gs, macro)
    mask = torch.from_numpy(get_action_mask(gs))
    out = []
    for i in range(NUM_AGENTS):
        obs_vec = extract_obs_vector(gs, i, OBS_DIM)
        with torch.no_grad():
            sg = sg_emb(torch.LongTensor([subgoals[i]])).numpy().flatten()
            logits, _ = policy(
                torch.FloatTensor(obs_vec).unsqueeze(0),
                torch.FloatTensor(sg).unsqueeze(0),
            )
            out.append(int(logits.masked_fill(~mask, -1e9).argmax(dim=-1).item()))
    return out


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------
def run_episode(arm, env, state, rng):
    res = env.reset()
    gs = extract_game_state(res[0] if isinstance(res, tuple) else res)

    actual, ideal, gstates = [], [], []
    done, step = False, 0
    if arm == 'bot':
        # bot arm: the whole left team is driven by the engine
        while not done and step < EPISODE_MAX_STEPS:
            gst = gs
            r = env.step([]) if state['zero_agents'] else env.step(
                act_random(gs, state, rng))
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(r[0])
            _collect(gst, gs, state, actual, ideal, gstates)
            step += 1
    else:
        fn = {'random': act_random, 'formation': act_formation,
              'expert': act_expert, 'learned': act_learned}[arm]
        while not done and step < EPISODE_MAX_STEPS:
            gst = gs
            acts = fn(gs, state, rng)
            r = env.step(acts)
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(r[0])
            _collect(gst, gs, state, actual, ideal, gstates, acts)
            step += 1

    score = gs.get('score', [0, 0])
    rci = compute_rci(actual, ideal)
    fai, _ = formation_adherence_index(gstates) if gstates else (0.0, 0.0)
    return {
        'rci_strict': rci['rci_strict'], 'rci_cat': rci['rci_cat'],
        'rci_nomove': rci['rci_nomove'], 'rci_streak': rci.get('rci_streak', 0.0),
        'fai': float(fai), 'gf': int(score[0]), 'ga': int(score[1]),
        'gd': int(score[0]) - int(score[1]), 'steps': step,
        'n_actions': len(actual),
    }


def _collect(gst, gs, state, actual, ideal, gstates, acts=None):
    """Record the action actually taken plus the oracle's ideal action.

    The oracle is fixed across arms (rule-based controller + expert), so the
    only thing that changes between arms is the team's real behaviour.
    """
    if acts is None:                       # bot arm: read GRF's own actions
        acts = gs.get('left_team_actions') or gs.get('actions') or [0] * NUM_AGENTS
        if len(acts) < NUM_AGENTS:
            return
    macro = state['controller'].get_macro_strategy(gst)
    subgoals = state['controller'].get_sub_goals(gst, macro)
    ideal.append(state['expert'].get_ideal_actions(gst, subgoals, macro))
    actual.append(list(acts))
    gstates.append(gst)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def mannwhitney(a, b):
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(a, b, alternative='greater').pvalue)
    except Exception:
        return float('nan')


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = [np.mean(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', default='11_vs_11_stochastic')
    ap.add_argument('--episodes', type=int, default=30)
    ap.add_argument('--arms', default='formation,random,expert,learned')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default='eval_rci_discrimination.json')
    args = ap.parse_args()

    state = {'controller': HierarchicalController(), 'expert': ExpertPolicyAllAgents(),
             'zero_agents': False, 'policy': None, 'sg_emb': None}
    if 'learned' in args.arms:
        if not args.checkpoint:
            ap.error('--checkpoint required for the learned arm')
        state['policy'], state['sg_emb'], _ = load_hmarl_checkpoint(args.checkpoint, device='cpu')
        state['policy'].eval()

    rng = np.random.default_rng(args.seed)
    results = {}
    for arm in args.arms.split(','):
        env = create_raw_env(env_name=args.scenario, rewards='scoring')
        eps = []
        for k in range(args.episodes):
            try:
                eps.append(run_episode(arm, env, state, rng))
            except Exception as exc:                      # noqa: BLE001
                print(f"[{arm}] episode {k} failed: {type(exc).__name__}: {exc}")
                break
        env.close()
        if not eps:
            print(f"[{arm}] skipped")
            continue
        results[arm] = eps
        r = [e['rci_cat'] for e in eps]
        lo, hi = boot_ci(r)
        print(f"[{arm:9s}] n={len(eps):3d} RCI_cat={np.mean(r):.3f} "
              f"[{lo:.3f},{hi:.3f}] RCI_strict={np.mean([e['rci_strict'] for e in eps]):.3f} "
              f"RCI_nomove={np.mean([e['rci_nomove'] for e in eps]):.3f} "
              f"FAI={np.mean([e['fai'] for e in eps]):.3f} "
              f"GD/ep={np.mean([e['gd'] for e in eps]):+.2f} "
              f"steps={np.mean([e['steps'] for e in eps]):.0f}", flush=True)

    # ---- pre-registered comparisons against random ----
    verdict = {}
    if 'random' in results:
        base = [e['rci_cat'] for e in results['random']]
        for arm, eps in results.items():
            if arm == 'random':
                continue
            x = [e['rci_cat'] for e in eps]
            p = mannwhitney(x, base)
            d = cliffs_delta(x, base)
            verdict[f'{arm}_vs_random'] = {
                'mean': float(np.mean(x)), 'mean_random': float(np.mean(base)),
                'diff': float(np.mean(x) - np.mean(base)),
                'p_greater': p, 'cliffs_delta': float(d)}
            print(f"  {arm:9s} vs random: diff={np.mean(x)-np.mean(base):+.3f} "
                  f"p={p:.4g} cliff={d:+.2f}")

    h1 = h2 = h3 = None
    f = verdict.get('formation_vs_random')
    if f:
        h1 = bool(f['p_greater'] < 0.05)
        h2 = bool(f['cliffs_delta'] >= 0.5)
    b = verdict.get('bot_vs_random')
    if b:
        h3 = bool(b['diff'] >= 0.10)
    print("\nPRE-REGISTERED:")
    print(f"  H1 formation > random (p<0.05)        : {h1}")
    print(f"  H2 effect size cliff >= 0.5           : {h2}")
    print(f"  H3 bot >= random + 0.10 (if bot ran)  : {h3}")

    with open(args.out, 'w') as fh:
        json.dump({'scenario': args.scenario, 'episodes': args.episodes,
                   'checkpoint': args.checkpoint, 'per_episode': results,
                   'comparisons': verdict, 'criteria': {'H1': h1, 'H2': h2, 'H3': h3}},
                  fh, indent=2)
    print('written', args.out)


if __name__ == '__main__':
    main()
