"""Train the full learned HMARL (no rule-based layer).

Reward: r_t = r_GRF(scoring + checkpoints) + w_pot * (phi(s_{t+1}) - phi(s_t)),
phi = ball x-position (potential-based shaping, Ng et al. 1999), shared by the
whole team (MAPPO, Yu et al. 2022).  Nothing else is added: no possession
bonus, no pass bonus, no goalkeeper penalty, no role-coherence reward.

Usage:
  python scripts/train_full.py --timesteps 3000000 --scenario 11_vs_11_easy_stochastic
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
torch.set_num_threads(1)   # 4 parallel training processes on 4 vCPU; avoid thread thrash

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import (
    create_raw_env, extract_game_state, get_action_mask,
    get_ball_position, get_player_position,
)
from hmarl.full_hmarl import (
    FullHMARL, LevelBuffer, ppo_update_level,
    OBS_DIM, NUM_AGENTS, NUM_ACTIONS, NUM_MACRO, NUM_SUBGOAL, NUM_ROLES,
)
from hmarl.utils import extract_obs_vector, set_seed, EPISODE_MAX_STEPS

DEVICE = 'cpu'


def team_state(obs_vecs: np.ndarray) -> np.ndarray:
    """g_t = mean of the eleven agent observations (permutation invariant)."""
    return obs_vecs.mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--timesteps', type=int, default=3_000_000)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log-dir', default='dumps_full')
    ap.add_argument('--model-dir', default='checkpoints_full')
    ap.add_argument('--k-high', type=int, default=100)
    ap.add_argument('--k-macro', type=int, default=NUM_MACRO,
                    help='jumlah macro-goal (default 6); diuji lewat sweep_k.py')
    ap.add_argument('--k-sub', type=int, default=NUM_SUBGOAL,
                    help='jumlah sub-goal per agen (default 6)')
    ap.add_argument('--k-mid', type=int, default=10)
    ap.add_argument('--ent-high', type=float, default=0.01)
    ap.add_argument('--ent-mid', type=float, default=0.01)
    ap.add_argument('--ent-low', type=float, default=0.01)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--potential-weight', type=float, default=1.0)
    ap.add_argument('--save-freq', type=int, default=25)
    ap.add_argument('--num-agents', type=int, default=NUM_AGENTS,
                    help='jumlah agen yang dikendalikan; academy memakai 1-3, 11v11 memakai 11')
    ap.add_argument('--init-from', type=str, default=None,
                    help='muat bobot model sebelumnya (tahap kurikulum)')
    ap.add_argument('--flat', action='store_true',
                    help='ablasi: hierarki dimatikan (macro=0, sub-goal=0 konstan); '
                         'hanya level rendah yang belajar, reward dan obs identik')
    ap.add_argument('--random-subgoal', action='store_true',
                    help='ganti keluaran level menengah dengan sub-tujuan acak (ablasi)')
    ap.add_argument('--no-termination', action='store_true',
                    help='matikan terminasi option saat penguasaan bola berubah')
    ap.add_argument('--const-macro', type=int, default=-1,
                    help='ablasi: level tinggi konstan (macro dipatok ke indeks ini dan '
                         'level tinggi tidak dilatih)')
    ap.add_argument('--update-every', type=int, default=5,
                    help='accumulate N episode buffers before one PPO update; the high level has only 60 decisions per episode so per-episode updates are too noisy (entropy collapse observed 2026-12-16)')
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    env = create_raw_env(env_name=args.scenario, num_agents=args.num_agents,
                         rewards='scoring,checkpoints')
    model = FullHMARL(n_macro=args.k_macro, n_sub=args.k_sub).to(DEVICE)
    n_macro, n_sub = args.k_macro, args.k_sub
    n_agents = args.num_agents
    if args.init_from:
        ck = torch.load(args.init_from, map_location=DEVICE)
        model.load_state_dict(ck['model'])
        print(f'init weights from {args.init_from}', flush=True)
    opt_h = torch.optim.Adam(model.high.parameters(), lr=args.lr)
    opt_m = torch.optim.Adam(model.mid.parameters(), lr=args.lr)
    opt_l = torch.optim.Adam(model.low.parameters(), lr=args.lr)

    buf_h, buf_m, buf_l = LevelBuffer(), LevelBuffer(), LevelBuffer()

    log = {'n_agents': args.num_agents, 'episode_rewards': [], 'episode_goals_for': [], 'episode_goals_against': [],
           'episode_poss_frac': [], 'episode_pass_ok': [], 'episode_ball_x': [],
           'episode_macro_hist': [], 'episode_subgoal_hist': [],
           'episode_subgoal_diversity': [], 'episode_macro_used': [],
           'episode_subgoal_used': [],
           'update_high': [], 'update_mid': [], 'update_low': [],
           'args': vars(args)}

    def forward_high(feats, legal=None):
        logits, v = model.high(feats['g'])
        return logits, v

    def forward_mid(feats, legal=None):
        logits, v = model.mid(feats['g'], feats['role'], feats['macro'])
        return logits, v

    def forward_low(feats, legal=None):
        logits, v = model.low(feats['obs'], feats['goal'], feats['g'], feats['role'])
        if legal is not None:
            logits = logits.masked_fill(~legal, -1e9)
        return logits, v

    total_steps = 0
    episode = 0
    t_start = time.time()
    while total_steps < args.timesteps:
        episode += 1
        # Buffers accumulate across episodes (--update-every): the high level
        # makes only 60 decisions per episode, so a per-episode update gives a
        # very noisy gradient and the level collapses onto a single goal.
        if (episode - 1) % args.update_every == 0:
            buf_h.clear(); buf_m.clear(); buf_l.clear()
        res = env.reset()
        obs_raw = res[0] if isinstance(res, tuple) else res
        gs = extract_game_state(obs_raw)
        _raw_roles = np.asarray(gs.get('left_team_roles', [])).ravel()
        roles = [min(int(r), NUM_ROLES - 1) for r in list(_raw_roles)[:n_agents]]
        while len(roles) < n_agents:      # academy scenarios expose fewer roles
            roles.append(9)               # pad with CF
        roles = roles[:n_agents]

        ep_reward = 0.0
        step = 0
        prev_phi = get_ball_position(gs)[0]
        macro, macro_lp, macro_v = 0, 0.0, 0.0
        subgoals = [0] * n_agents
        _poss_prev = gs.get('ball_owned_team', -1)
        poss_n = 0
        bx_sum = 0.0
        macro_hist = np.zeros(n_macro)
        sub_hist = np.zeros(n_sub)
        # usage / diversity diagnostics (2026-12-16): a hierarchy whose goals
        # are never differentiated is decorative.  Both are logged per episode
        # so the justification for "6 goals" and "sub-goal per agent" can be
        # checked instead of asserted.
        sub_div_sum = 0.0
        sub_div_n = 0
        macro_div_sum = 0.0
        last_pass_owner = -1
        pass_ok = 0
        done = False

        while not done and step < EPISODE_MAX_STEPS:
            obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(n_agents)])
            g_t = team_state(obs_vecs)
            g_tensor = torch.FloatTensor(g_t).unsqueeze(0).to(DEVICE)

            _poss_now = gs.get('ball_owned_team', -1)
            _poss_changed = (_poss_now != _poss_prev)
            _poss_prev = _poss_now

            # ---- high level decision (clock OR possession change) ----
            # Option termination (Sutton, Precup & Singh 1999): a macro-goal that
            # keeps running while the ball changes hands is conditioning on a
            # state that no longer holds.  Measured 2026-12-16: mean possession
            # spell was 3.6 steps vs K_H=50, i.e. one macro-goal spanned ~15
            # turnovers.
            _need_high = (args.const_macro < 0) and (
                (step % args.k_high == 0) or
                (_poss_changed and not args.no_termination))
            if _need_high and not args.flat:
                if step > 0:
                    buf_h.end()
                with torch.no_grad():
                    logits, v = model.high(g_tensor)
                    dist = torch.distributions.Categorical(logits=logits)
                    macro = int(dist.sample().item())
                    macro_lp = float(dist.log_prob(torch.tensor([macro])).item())
                    macro_v = float(v.item())
                buf_h.begin({'g': g_t.astype(np.float32)}, macro, macro_lp, macro_v)
                macro_hist[macro] += 1

            if args.const_macro >= 0:
                macro = int(args.const_macro)
                macro_hist[macro] += 1
                macro_lp = 0.0

            # ---- mid level decision (clock OR possession change, per agent) ----
            _need_mid = (step % args.k_mid == 0) or (
                _poss_changed and not args.no_termination)
            if _need_mid and not args.flat:
                if step > 0:
                    buf_m.end()
                with torch.no_grad():
                    role_t = torch.LongTensor(roles).to(DEVICE)
                    mac_t = torch.LongTensor([macro] * n_agents).to(DEVICE)
                    g_rep = g_tensor.repeat(n_agents, 1)
                    logits, v = model.mid(g_rep, role_t, mac_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    sub = dist.sample()
                    lp = dist.log_prob(sub)
                    subgoals = [int(s) for s in sub.tolist()]
                    if args.random_subgoal:
                        subgoals = [int(x) for x in
                                    np.random.randint(0, n_sub, size=n_agents)]
                    for s in subgoals:
                        sub_hist[s] += 1
                _cnt = np.bincount(np.asarray(subgoals, dtype=int),
                                   minlength=n_sub).astype(float)
                _p = _cnt / max(1.0, _cnt.sum())
                _h = -np.sum(_p[_p > 0] * np.log(_p[_p > 0]))
                sub_div_sum += float(_h / np.log(max(2, n_sub)))
                sub_div_n += 1
                _feats = [{'g': g_t.astype(np.float32),
                           'role': np.int64(roles[i]),
                           'macro': np.int64(macro)} for i in range(n_agents)]
                buf_m.begin_many(_feats, sub.tolist(), lp.tolist(), v.tolist())

            # ---- low level decision (every step, per agent) ----
            mask = get_action_mask(gs)
            mask_t = torch.from_numpy(mask).to(DEVICE)
            with torch.no_grad():
                obs_t = torch.FloatTensor(obs_vecs).to(DEVICE)
                goal_t = torch.LongTensor(subgoals).to(DEVICE)
                g_rep = g_tensor.repeat(n_agents, 1)
                role_t = torch.LongTensor(roles).to(DEVICE)
                logits, v = model.low(obs_t, goal_t, g_rep, role_t)
                logits = logits.masked_fill(~mask_t, -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                actions = dist.sample()
                lps = dist.log_prob(actions)
            _feats = [{'obs': obs_vecs[i].astype(np.float32),
                       'goal': np.int64(subgoals[i]),
                       'g': g_t.astype(np.float32),
                       'role': np.int64(roles[i])} for i in range(n_agents)]
            buf_l.begin_many(_feats, actions.tolist(), lps.tolist(), v.tolist(),
                             legal_list=[mask] * n_agents)

            # ---- environment step ----
            r = env.step([int(a) for a in actions.tolist()])
            obs_raw = r[0]
            # Per-agent GRF reward: r[1] is a vector with one entry per agent
            # (each agent's own checkpoint events).  Keep it per agent instead of
            # summing it into one team scalar.
            _rv = np.atleast_1d(np.asarray(r[1], dtype=float))
            if _rv.size == 1:
                _rv = np.full(n_agents, float(_rv[0]))
            _rv = _rv[:n_agents]
            grf_r = float(np.sum(_rv))
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(obs_raw)

            phi = get_ball_position(gs)[0]
            f_pot = args.potential_weight * float(np.clip(phi - prev_phi, -0.05, 0.05))
            prev_phi = phi
            r_t = grf_r + f_pot

            ep_reward += r_t
            # low level: per-agent credit (own GRF reward + equal share of the
            # team-level potential term); mid/high: team total
            _per_agent = _rv[:n_agents] + f_pot / n_agents
            buf_l.add_reward_vec(_per_agent)
            buf_m.add_reward(r_t)
            buf_h.add_reward(r_t)

            if gs.get('ball_owned_team', -1) == 0:
                poss_n += 1
                owner = gs.get('ball_owned_player', -1)
                if owner != last_pass_owner and last_pass_owner >= 0:
                    pass_ok += 1
                last_pass_owner = int(owner) if owner is not None else -1
            else:
                last_pass_owner = -1
            bx_sum += phi
            step += 1
            total_steps += 1

        buf_h.end(); buf_m.end(); buf_l.end()
        score = gs.get('score', [0, 0])
        log['episode_rewards'].append(ep_reward)
        log['episode_goals_for'].append(int(score[0]))
        log['episode_goals_against'].append(int(score[1]))
        log['episode_poss_frac'].append(poss_n / max(1, step))
        log['episode_pass_ok'].append(pass_ok)
        log['episode_ball_x'].append(bx_sum / max(1, step))
        log['episode_macro_hist'].append(macro_hist.tolist())
        log['episode_subgoal_hist'].append(sub_hist.tolist())
        log['episode_subgoal_diversity'].append(sub_div_sum / max(1, sub_div_n))
        log.setdefault('episode_macro_used', []).append(
            int(np.sum(macro_hist / max(1, macro_hist.sum()) > 0.05)))
        log.setdefault('episode_subgoal_used', []).append(
            int(np.sum(sub_hist / max(1, sub_hist.sum()) > 0.05)))

        st_h = st_m = st_l = {}
        if episode % args.update_every == 0:
            if args.const_macro < 0 or args.flat:
                st_h = ppo_update_level(opt_h, model.high.parameters(), buf_h, forward_high,
                                        ent_coef=args.ent_high, device=DEVICE)
            else:
                st_h = {}
            st_m = ppo_update_level(opt_m, model.mid.parameters(), buf_m, forward_mid,
                                    ent_coef=args.ent_mid, device=DEVICE)
            st_l = ppo_update_level(opt_l, model.low.parameters(), buf_l, forward_low,
                                    ent_coef=args.ent_low, device=DEVICE)
            log['update_high'].append(st_h)
            log['update_mid'].append(st_m)
            log['update_low'].append(st_l)

        if episode % 5 == 0:
            fps = total_steps / max(1e-9, time.time() - t_start)
            print(f"ep {episode:4d} | step {total_steps:8d} | R {np.mean(log['episode_rewards'][-5:]):7.1f} "
                  f"| GF {sum(log['episode_goals_for'][-5:])} GA {sum(log['episode_goals_against'][-5:])} "
                  f"| poss {np.mean(log['episode_poss_frac'][-5:]):.3f} "
                  f"| pass {np.mean(log['episode_pass_ok'][-5:]):.1f} "
                  f"| H_ent {st_h.get('ent', 0):.2f} M_ent {st_m.get('ent', 0):.2f} L_ent {st_l.get('ent', 0):.2f} "
                  f"| {fps:.0f} steps/s", flush=True)

        if episode % args.save_freq == 0 or total_steps >= args.timesteps:
            torch.save({
                'model': model.state_dict(),
                'args': vars(args),
                'episode': episode,
                'timesteps': total_steps,
            }, os.path.join(args.model_dir, 'hmarl_full.pt'))
            with open(os.path.join(args.log_dir, 'training_log.json'), 'w') as f:
                json.dump(log, f)

    torch.save({'model': model.state_dict(), 'args': vars(args),
                'episode': episode, 'timesteps': total_steps},
               os.path.join(args.model_dir, 'hmarl_full.pt'))
    with open(os.path.join(args.log_dir, 'training_log.json'), 'w') as f:
        json.dump(log, f)
    print('done', total_steps)


if __name__ == '__main__':
    main()
