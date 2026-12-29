"""Matched evaluation for the full (learned) HMARL checkpoints.

Greedy policy vs random policy on the same scenario, same number of episodes,
so goal difference is directly comparable.  Prints and writes a small JSON.
Also records online coordination metrics per episode (no dumps needed).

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
    role_formation_targets,
)
from hmarl.full_hmarl import FullHMARL, OBS_DIM, NUM_ROLES
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS, set_seed

DEVICE = 'cpu'
PASS_ACTIONS = (4, 7, 12)   # high_pass, long_pass, short_pass
SHOT, SLIDE = 13, 14

COORD_KEYS = (
    'spacing', 'min_spacing', 'spread_x', 'spread_y', 'centroid_ball',
    'centroid_dx', 'hull_area', 'form_dev', 'min_ball_dist',
    'n_opp_half', 'n_final_third', 'n_players_near_ball', 'poss_opp_half',
    'poss_final_third', 'modal_share', 'all_same', 'action_entropy',
    'sub_same_share', 'sub_entropy',
)


def _hull_area(P):
    """Convex hull area (m^2) of 2-D points, monotonic chain."""
    pts = sorted(map(tuple, np.round(P, 6)))
    if len(pts) < 3:
        return 0.0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    h = lower[:-1] + upper[:-1]
    a = 0.0
    for i in range(len(h)):
        x1, y1 = h[i]
        x2, y2 = h[(i + 1) % len(h)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def _pitch(pos):
    """Normalized GRF coords -> pitch metres (x 0..120, y 0..80)."""
    p = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    return p * np.array([60.0, 80.0 / 0.84]) + np.array([60.0, 40.0])


def _step_metrics(gs, actions, subs, flat, st):
    """Accumulate one step of coordination metrics into st['acc']."""
    acc = st['acc']
    pos = gs.get('left_team')
    if pos is not None and len(pos) >= 2:
        P = _pitch(pos)
        d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
        iu = np.triu_indices(len(P), 1)
        acc['spacing'] += float(d[iu].mean())
        acc['min_spacing'] += float(d[iu].min())
        acc['spread_x'] += float(P[:, 0].std())
        acc['spread_y'] += float(P[:, 1].std())
        b = _pitch([get_ball_position(gs)])[0]
        acc['centroid_ball'] += float(np.linalg.norm(P.mean(0) - b))
        acc['centroid_dx'] += float(P.mean(0)[0] - b[0])
        acc['hull_area'] += _hull_area(P)
        acc['min_ball_dist'] += float(np.linalg.norm(P - b, axis=1).min())
        try:
            T = _pitch(role_formation_targets(gs))
            if len(T) == len(P):
                acc['form_dev'] += float(np.linalg.norm(P - T, axis=1).mean())
        except Exception:
            pass
        bx = float(get_ball_position(gs)[0])
        if gs.get('ball_owned_team', -1) == 0:
            if bx > 0.0:
                acc['poss_opp_half'] += 1.0
            if bx > 1.0 / 3.0:
                acc['poss_final_third'] += 1.0
        acc['n_opp_half'] += float((P[:, 0] > 60.0).mean() * len(P))
        acc['n_final_third'] += float((P[:, 0] > 80.0).mean() * len(P))
        acc['n_players_near_ball'] += float((np.linalg.norm(P - b, axis=1) < 10.0).sum())

    a = np.asarray(actions, dtype=int)
    cnt = np.bincount(a, minlength=19)
    p = cnt / max(1, len(a))
    nz = p[p > 0]
    acc['modal_share'] += float(cnt.max() / max(1, len(a)))
    acc['all_same'] += float(cnt.max() == len(a))
    acc['action_entropy'] += float(-(nz * np.log2(nz)).sum())

    if not flat and subs:
        s = np.asarray(subs, dtype=int)
        vals, c = np.unique(s, return_counts=True)
        acc['sub_same_share'] += float(c.max() / len(s))
        pz = c / max(1, len(s))
        acc['sub_entropy'] += float(-(pz * np.log2(pz)).sum())
        st['sub_vals'].update(int(v) for v in vals)

    # pass attempt / completion tracking (window 10 steps)
    owned_team = gs.get('ball_owned_team', -1)
    owned = gs.get('ball_owned_player', -1)
    still = []
    for (t0, passer) in st['pending']:
        if owned_team == 0 and owned is not None and owned >= 0 and owned != passer:
            st['pass_ok'] += 1
        elif owned_team == 1 or st['step'] - t0 > 10:
            continue
        else:
            still.append((t0, passer))
    st['pending'] = still
    if owned_team == 0 and owned is not None and 0 <= owned < len(actions):
        if actions[owned] in PASS_ACTIONS:
            st['pass_att'] += 1
            st['pending'].append((st['step'], int(owned)))
        if actions[owned] == SHOT:
            st['shots'] += 1
        if actions[owned] == SLIDE:
            st['slides'] += 1
    # recovery after turnover: steps from losing possession until regaining it
    prev = st.get('owned_prev')
    if prev == 0 and owned_team != 0:
        st['loss_t0'] = st['step']
    elif prev is not None and prev != 0 and owned_team == 0 and st.get('loss_t0') is not None:
        st['rec'].append(st['step'] - st['loss_t0'])
        st['loss_t0'] = None
    st['owned_prev'] = owned_team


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
    st = {'acc': {k: 0.0 for k in COORD_KEYS}, 'sub_vals': set(),
          'sub_switches': 0, 'sub_blocks': 0, 'prev_subs': None,
          'pass_att': 0, 'pass_ok': 0, 'shots': 0, 'slides': 0,
          'pending': [], 'step': 0, 'rec': [], 'loss_t0': None, 'owned_prev': None}
    while not done and step < EPISODE_MAX_STEPS:
        obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(n_agents)])
        g_t = torch.FloatTensor(obs_vecs.mean(axis=0)).unsqueeze(0)
        if mode == 'random':
            actions = [int(rng.integers(0, 19)) for _ in range(n_agents)]
        elif flat:
            macro, subs = 0, [0] * n_agents
            with torch.no_grad():
                logits, _ = model.low(torch.FloatTensor(obs_vecs),
                                      torch.LongTensor(subs),
                                      g_t.repeat(n_agents, 1),
                                      torch.LongTensor(roles))
                mask = torch.from_numpy(get_action_mask(gs))
                actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
        else:
            with torch.no_grad():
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
                    if st['prev_subs'] is not None:
                        if st['prev_subs'] != list(subs):
                            st['sub_switches'] += 1
                        st['sub_blocks'] += 1
                    st['prev_subs'] = list(subs)
                logits, _ = model.low(torch.FloatTensor(obs_vecs),
                                      torch.LongTensor(subs),
                                      g_t.repeat(n_agents, 1),
                                      torch.LongTensor(roles))
                mask = torch.from_numpy(get_action_mask(gs))
                actions = [int(a) for a in logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
        st['step'] = step
        _step_metrics(gs, actions, subs, flat or mode == 'random', st)
        r = env.step(actions)
        obs_raw = r[0]
        done = bool(r[2] or (len(r) == 5 and r[3]))
        gs = extract_game_state(obs_raw)
        poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
        bx += float(get_ball_position(gs)[0])
        step += 1
    s = gs.get('score', [0, 0])
    n = max(1, step)
    out = {'gf': int(s[0]), 'ga': int(s[1]), 'gd': int(s[0]) - int(s[1]),
           'poss': poss_n / n, 'ball_x': bx / n}
    out.update({k: st['acc'][k] / n for k in COORD_KEYS})
    out.update({'pass_att': st['pass_att'],
                'pass_ok': st['pass_ok'],
                'shots': st['shots'], 'slides': st['slides'],
                'sub_switches': st['sub_switches'],
                'sub_blocks': (st['sub_switches'] + 1) if st['sub_blocks'] else 0,
                'sub_block_len': (st['sub_blocks'] / (st['sub_switches'] + 1)) if st['sub_blocks'] else 0.0,
                'sub_unique': len(st['sub_vals']) if not (flat or mode == 'random') else 0,
                'rec_events': len(st['rec']),
                'rec_steps_mean': float(np.mean(st['rec'])) if st['rec'] else 0.0})
    return out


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
    ap.add_argument('--init-seed', type=int, default=None,
                    help='seed bobot inisialisasi (default: sama dengan --seed)')
    args = ap.parse_args()

    if args.init_random:
        torch.manual_seed(args.init_seed if args.init_seed is not None else args.seed)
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
        agg['per_episode'] = {k: [float(r[k]) for r in rows]
                              for k in rows[0]}
        res[mode] = agg
        print(f"[{mode:8s}] n={len(rows)} GF={agg['gf_total']} GA={agg['ga_total']} "
              f"GD={agg['gd_total']:+d} GD/ep={agg['gd']:+.2f} poss={agg['poss']:.3f} "
              f"ball_x={agg['ball_x']:+.3f} spacing={agg['spacing']:.2f} "
              f"minsp={agg['min_spacing']:.2f} modal={agg['modal_share']:.3f} "
              f"Hact={agg['action_entropy']:.2f}", flush=True)
    env.close()
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'checkpoint': args.checkpoint, 'scenario': args.scenario,
                       'results': res}, f, indent=2)
        print('written', args.out)


if __name__ == '__main__':
    main()
