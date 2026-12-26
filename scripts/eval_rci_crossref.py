"""RCI cross-seed / fixed-reference evaluation (protocol v3), 2026-12-26.

Two defects of the published v2 battery (eval_rci_v2.py) are addressed here:

  1. The reference q_{role,context} is fitted on the evaluated team's OWN
     episodes.  That is circular and makes the score depend on who is being
     scored (random actions reach RCI* = 0.984 under their own reference).
     v3 fits the reference on a CALIBRATION team fixed in advance: either the
     trained team at ANOTHER evaluation seed (cross-seed) or the hand-written
     coordinator arm (coord).  The evaluated team contributes nothing to its
     own reference.
  2. Split-half reliability used first-half vs second-half of an episode,
     which is confounded by within-episode drift (possession phases).  v3
     uses odd vs even steps, which is the usual parallel split.

The v2 numbers are recomputed from the same saved episodes so that both
protocols are reported on identical data.

Usage:
  python3 scripts/eval_rci_crossref.py collect --arm learned --seed 7 --episodes 40 --out-dir DIR
  python3 scripts/eval_rci_crossref.py collect --arm random  --seed 7 --episodes 40 --out-dir DIR
  python3 scripts/eval_rci_crossref.py collect --arm formation --seed 7 --episodes 40 --out-dir DIR
  python3 scripts/eval_rci_crossref.py score --dir DIR --out DIR/report.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

torch.set_num_threads(1)   # 4 parallel eval processes on 4 vCPU; avoid thread thrash

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hmarl.env import (  # noqa: E402
    create_raw_env, extract_game_state, get_action_mask, NUM_AGENTS,
    get_ball_position, get_player_position,
)
from hmarl.full_hmarl import FullHMARL, OBS_DIM  # noqa: E402
from hmarl.metrics import (  # noqa: E402
    pass_network_matrix, pass_network_cohesion, inter_agent_distance_per_line,
    team_compactness,
)
from hmarl.rci_v2 import RoleCoherenceIndexV2, step_record  # noqa: E402
from hmarl.utils import extract_obs_vector, EPISODE_MAX_STEPS  # noqa: E402

from rci_discrimination import act_formation, act_expert, cliffs_delta, boot_ci  # noqa: E402
from hmarl.policy import HierarchicalController  # noqa: E402
from hmarl.expert import ExpertPolicyAllAgents  # noqa: E402


# --------------------------------------------------------------------------
# Episode collection
# --------------------------------------------------------------------------
def run_episode(model, env, arm, rng, state=None):
    res = env.reset()
    obs_raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(obs_raw)
    roles = [min(int(r), 9) for r in
             np.asarray(gs.get('left_team_roles', [0] * 11)).ravel()[:11]]
    steps, actions_all, states = [], [], []
    macro, subgoals = 0, [0] * NUM_AGENTS
    done, step = False, 0
    grf_reward = 0.0
    while not done and step < EPISODE_MAX_STEPS:
        obs_vecs = np.stack([extract_obs_vector(gs, i, OBS_DIM) for i in range(NUM_AGENTS)])
        g_t = torch.FloatTensor(obs_vecs.mean(axis=0)).unsqueeze(0)
        if arm == 'random':
            actions = [int(rng.integers(0, 19)) for _ in range(NUM_AGENTS)]
        elif arm == 'formation':
            actions = act_formation(gs, None, rng)
        elif arm == 'expert':
            actions = act_expert(gs, state, rng)
        else:
            with torch.no_grad():
                if step % 100 == 0:
                    logits, _ = model.high(g_t)
                    macro = int(logits.argmax(dim=-1).item())
                if step % 10 == 0:
                    logits, _ = model.mid(
                        g_t.repeat(NUM_AGENTS, 1),
                        torch.LongTensor(roles),
                        torch.LongTensor([macro] * NUM_AGENTS))
                    subgoals = [int(s) for s in logits.argmax(dim=-1).tolist()]
                logits, _ = model.low(
                    torch.FloatTensor(obs_vecs),
                    torch.LongTensor(subgoals),
                    g_t.repeat(NUM_AGENTS, 1),
                    torch.LongTensor(roles))
                mask = torch.from_numpy(get_action_mask(gs))
                actions = [int(a) for a in
                           logits.masked_fill(~mask, -1e9).argmax(dim=-1).tolist()]
        r = env.step(actions)
        obs_raw = r[0]
        grf_reward += float(np.sum(r[1])) if np.ndim(r[1]) else float(r[1])
        done = bool(r[2] or (len(r) == 5 and r[3]))
        prev = gs
        gs = extract_game_state(obs_raw)
        steps.append(step_record(prev, actions,
                                 get_ball_position(prev),
                                 [get_player_position(prev, 'left', i) for i in range(NUM_AGENTS)]))
        actions_all.append(list(actions))
        states.append(prev)
        step += 1

    score = gs.get('score', [0, 0])
    pm = pass_network_matrix(states, actions_all)
    coh = pass_network_cohesion(pm)
    lines = inter_agent_distance_per_line(states)
    inter = float(np.mean([lines.get('defence_midfield_gap', 0.0),
                           lines.get('midfield_attack_gap', 0.0)]))
    tc_mean = float(team_compactness(states)[0])
    spread = float(lines.get('overall_spread', 0.0))
    return {'steps': steps, 'roles': roles, 'gf': int(score[0]), 'ga': int(score[1]),
            'grf_reward': grf_reward, 'cohesion': float(coh.get('cohesion', 0.0)),
            'interline': inter, 'compactness': tc_mean, 'spread': spread}


def save_episodes(path, eps):
    """Store episodes as one npz; variable T per episode concatenated + offsets."""
    ctx = np.concatenate([np.asarray([s['context'] for s in e['steps']], np.int16) for e in eps])
    act = np.concatenate([np.asarray([s['actions'] for s in e['steps']], np.int8) for e in eps])
    bd = np.concatenate([np.asarray([s['ball_dist'] for s in e['steps']], np.float16) for e in eps])
    off = np.cumsum([0] + [len(e['steps']) for e in eps])
    roles = np.asarray([e['roles'] for e in eps], np.int8)
    meta = [{k: e[k] for k in ('gf', 'ga', 'grf_reward', 'cohesion',
                               'interline', 'compactness', 'spread')} for e in eps]
    np.savez_compressed(path, ctx=ctx, act=act, bd=bd, off=off, roles=roles,
                        meta=json.dumps(meta))


def load_episodes(path):
    z = np.load(path, allow_pickle=False)
    # bind members once: NpzFile re-decompresses on every __getitem__
    zmeta, zoff, zctx, zact, zbd, zroles = (z['meta'], z['off'], z['ctx'],
                                            z['act'], z['bd'], z['roles'])
    meta = json.loads(str(zmeta))
    eps = []
    for k in range(len(zoff) - 1):
        a, b = int(zoff[k]), int(zoff[k + 1])
        steps = [{'context': int(zctx[t]), 'actions': zact[t].tolist(),
                  'ball_dist': zbd[t].astype(np.float64).tolist()}
                 for t in range(a, b)]
        eps.append({**meta[k], 'steps': steps, 'roles': [int(r) for r in zroles[k]]})
    return eps


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def mannwhitney_p(a, b, n_perm=5000, rng=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    rng = rng or np.random.default_rng(0)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        cnt += abs(pool[:a.size].mean() - pool[a.size:].mean()) >= obs
    return (cnt + 1) / (n_perm + 1)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(np.mean([(np.mean(p > neg) + 0.5 * np.mean(p == neg)) for p in pos]))


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                / max(1, a.size + b.size - 2))
    return float((a.mean() - b.mean()) / (s + 1e-9))


def spearman_brown(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan')
    r = float(np.corrcoef(x, y)[0, 1])
    return 2 * r / (1 + r) if r > -1 else float('nan')


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def fit_ref(episodes, seed=0):
    ref = RoleCoherenceIndexV2(seed=seed)
    for ep in episodes:
        for st in ep['steps']:
            c = st['context']
            for i, a in enumerate(st['actions']):
                if i >= len(ep['roles']):
                    continue
                r = int(ep['roles'][i])
                if 0 <= r < ref.R and 0 <= int(a) < ref.A:
                    ref.counts[r, c, int(a)] += 1.0
    ref.finalize()
    return ref


def pooled_counts(episode_sets, weights=None):
    ref = RoleCoherenceIndexV2()
    weights = weights or [1.0] * len(episode_sets)
    for eps, w in zip(episode_sets, weights):
        for ep in eps:
            for st in ep['steps']:
                c = st['context']
                for i, a in enumerate(st['actions']):
                    r = int(ep['roles'][i])
                    if 0 <= r < ref.R and 0 <= int(a) < ref.A:
                        ref.counts[r, c, int(a)] += w / max(1, len(eps))
    ref.finalize()
    return ref


def score_set(ref, eps, normalize=True):
    out = []
    for ep in eps:
        s = ref.score(ep['steps'], ep['roles'], normalize=normalize)
        out.append({**{k: s[k] for k in ('rci', 'rci_star')},
                    **{k: ep[k] for k in ('gf', 'ga', 'grf_reward', 'cohesion',
                                          'interline', 'compactness', 'spread')}})
    return out


def reliability(ref, eps, block=25, n_boot=2000):
    """Split-half reliability under three splits, with bootstrap CI (resample episodes).

    odd_even    : alternating single steps (NOT parallel: EMA window 25 makes
                  neighbouring steps near-duplicates) -- reported to show inflation.
    first_second: first vs second half of the episode (published v2 split;
                  conservative but confounded by within-episode drift).
    block       : alternating blocks of W=25 steps (one EMA window). Removes the
                  near-duplicate adjacency without letting drift separate halves.
    """
    oe_a, oe_b, fh_a, fh_b, bl_a, bl_b = [], [], [], [], [], []
    for ep in eps:
        st = ep['steps']
        if len(st) < 4:
            continue
        roles = ep['roles']
        oe_a.append(ref.score(st[0::2], roles, normalize=False)['rci'])
        oe_b.append(ref.score(st[1::2], roles, normalize=False)['rci'])
        mid = len(st) // 2
        fh_a.append(ref.score(st[:mid], roles, normalize=False)['rci'])
        fh_b.append(ref.score(st[mid:], roles, normalize=False)['rci'])
        blocks = [st[k:k + block] for k in range(0, len(st), block)]
        pa = [x for k, blk in enumerate(blocks) if k % 2 == 0 for x in blk]
        pb = [x for k, blk in enumerate(blocks) if k % 2 == 1 for x in blk]
        if pa and pb:
            bl_a.append(ref.score(pa, roles, normalize=False)['rci'])
            bl_b.append(ref.score(pb, roles, normalize=False)['rci'])

    def _boot_ci(a, b, rng):
        a, b = np.asarray(a), np.asarray(b)
        n = min(len(a), len(b))
        if n < 4:
            return [float('nan'), float('nan')]
        vals = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            v = spearman_brown(a[idx], b[idx])
            if np.isfinite(v):
                vals.append(v)
        if not vals:
            return [float('nan'), float('nan')]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    rng = np.random.default_rng(0)
    return {'sb_odd_even': spearman_brown(oe_a, oe_b),
            'sb_first_second': spearman_brown(fh_a, fh_b),
            'sb_first_second_ci': _boot_ci(fh_a, fh_b, rng),
            'sb_block25': spearman_brown(bl_a, bl_b),
            'sb_block25_ci': _boot_ci(bl_a, bl_b, rng),
            'n_half_pairs': len(oe_a)}


def criteria(ref, scored_learned, scored_random, eps_learned, rng,
             construct_band=(0.3, 0.8)):
    rci_tr = [s['rci_star'] for s in scored_learned]
    rci_ra = [s['rci_star'] for s in scored_random]
    out = {}
    # V1 construct (band kept from v2; alternative HTMT-style upper bound 0.85)
    c = {}
    for m in ('cohesion', 'interline', 'compactness', 'spread'):
        arr = [s[m] for s in scored_learned]
        c[m] = (float(np.corrcoef(rci_tr, arr)[0, 1])
                if np.std(arr) > 1e-9 and np.std(rci_tr) > 1e-9 else float('nan'))
    fin = [abs(v) for v in c.values() if np.isfinite(v)]
    out['V1_construct'] = {
        'r': c,
        'pass_band_0.3_0.8': bool(any(0.3 <= v <= 0.8 for v in fin)),
        'pass_htmt_0.3_0.85': bool(any(0.3 <= v < 0.85 for v in fin)
                                   and all(v < 0.85 for v in fin) if fin else False)}
    # V2 discrimination
    auc = auroc(rci_tr, rci_ra)
    p = mannwhitney_p(rci_tr, rci_ra, rng=rng)
    out['V2_discriminant'] = {
        'auroc': auc, 'p': p, 'mean_learned': float(np.mean(rci_tr)),
        'mean_random': float(np.mean(rci_ra)),
        'cliffs_delta': float(cliffs_delta(rci_tr, rci_ra)),
        'pass': bool(auc >= 0.7 and p < 0.05)}
    # V3 reliability (both splits) + CV
    rel = reliability(ref, eps_learned)
    cv = float(np.std(rci_tr) / (abs(np.mean(rci_tr)) + 1e-9) * 100)
    out['V3_reliability'] = {**rel, 'cv_percent': cv,
                             'pass_odd_even': bool(rel['sb_odd_even'] >= 0.8 and cv <= 15),
                             'pass_first_second': bool(rel['sb_first_second'] >= 0.8 and cv <= 15),
                             'pass_block25': bool(rel['sb_block25'] >= 0.8 and cv <= 15)}
    # V4 manipulation (context shuffle)
    sh = []
    for ep in eps_learned:
        ctxs = [st['context'] for st in ep['steps']]
        perm = rng.permutation(len(ctxs))
        steps2 = [dict(st, context=ctxs[perm[k]]) for k, st in enumerate(ep['steps'])]
        sh.append(ref.score(steps2, ep['roles'], normalize=False)['rci'])
    raw = [s['rci'] for s in scored_learned]
    pm = mannwhitney_p(raw, sh, rng=rng)
    dm = cohens_d(raw, sh)
    out['V4_manipulation'] = {'mean_raw': float(np.mean(raw)), 'mean_shuffled': float(np.mean(sh)),
                              'p': pm, 'cohens_d': dm,
                              'pass': bool(np.mean(sh) < np.mean(raw) and pm < 0.01 and dm >= 0.5)}
    # V6 outcome correlations
    v6 = {}
    for name, key in (('goal_difference', None), ('grf_reward', 'grf_reward')):
        arr = [s['gf'] - s['ga'] for s in scored_learned] if key is None else \
              [s[key] for s in scored_learned]
        v6[name] = (float(np.corrcoef(rci_tr, arr)[0, 1])
                    if np.std(arr) > 1e-9 and np.std(rci_tr) > 1e-9 else float('nan'))
    out['V6_outcome'] = {'r': v6, 'pass_convergent_ge0': bool(any(np.isfinite(v) and v >= 0
                                                                   for v in v6.values()))}
    out['means'] = {'learned_rci_star': float(np.mean(rci_tr)),
                    'random_rci_star': float(np.mean(rci_ra))}
    return out


# --------------------------------------------------------------------------
def do_collect(args):
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model = FullHMARL()
    model.load_state_dict(ckpt['model'])
    model.eval()
    rng = np.random.default_rng(args.seed)
    env = create_raw_env(env_name=args.scenario, rewards='scoring,checkpoints')
    eps = []
    state = None
    if args.arm == 'expert':
        state = {'controller': HierarchicalController(), 'expert': ExpertPolicyAllAgents()}
    for k in range(args.episodes):
        eps.append(run_episode(model, env, args.arm, rng, state))
        if (k + 1) % 5 == 0:
            print(f'[{args.arm} s{args.seed}] {k + 1}/{args.episodes}', flush=True)
    env.close()
    path = os.path.join(args.out_dir, f'ep_{args.arm}_s{args.seed}.npz')
    save_episodes(path, eps)
    print('saved', path, 'n=', len(eps),
          'gd/ep=', float(np.mean([e['gf'] - e['ga'] for e in eps])))


def load_dir(d):
    """Load one or more comma-separated dirs; episodes with the same (arm, seed)
    key are concatenated, so extra episodes extend an existing arm."""
    data = {}
    for dd in d.split(','):
        files = sorted(f for f in os.listdir(dd) if f.startswith('ep_') and f.endswith('.npz'))
        for f in files:
            _, arm, seed = f[:-4].split('_')
            key = (arm, int(seed[1:]))
            eps = load_episodes(os.path.join(dd, f))
            data.setdefault(key, []).extend(eps)
    return data


def do_score(args):
    data = load_dir(args.dir)
    seeds = sorted({s for _, s in data})
    arms = sorted({a for a, _ in data})
    print('loaded', {f'{a}:s{s}': len(v) for (a, s), v in data.items()})
    rng = np.random.default_rng(0)
    report = {'arms': arms, 'seeds': seeds, 'episodes': {}, 'regimes': {}}

    # reference regimes per learned seed
    for s in seeds:
        if ('learned', s) not in data:
            continue
        others = [o for o in seeds if o != s and ('learned', o) in data]
        regimes = {}
        # (a) v2: self, first half -> score second half
        eps_l = data[('learned', s)]
        half = len(eps_l) // 2
        regimes['self_v2_half'] = (fit_ref(eps_l[:half], seed=s), eps_l[half:])
        # (b) cross-seed: ref = all learned episodes at another seed
        for o in others:
            regimes[f'xseed_s{o}'] = (fit_ref(data[('learned', o)], seed=o), eps_l)
        # (c) coordinator (formation) fixed reference
        if ('formation', s) in data:
            regimes['coord'] = (fit_ref(data[('formation', s)], seed=17), eps_l)
        # (d) pooled population: formation + random + learned-other-seed, equal weight
        sets, w = [], []
        if ('formation', s) in data:
            sets.append(data[('formation', s)]); w.append(1.0)
        if ('random', s) in data:
            sets.append(data[('random', s)]); w.append(1.0)
        for o in others:
            sets.append(data[('learned', o)]); w.append(1.0)
        if sets:
            regimes['pooled_pop'] = (pooled_counts(sets, w), eps_l)
        # (e) alternative calibration teams (other checkpoints, seed 7)
        for alt in ('flat', 'acad3', 'expert'):
            if (alt, 7) in data and (alt, 7) != ('learned', s):
                regimes[f'ref_{alt}'] = (fit_ref(data[(alt, 7)], seed=23), eps_l)

        report['regimes'][f's{s}'] = {}
        for name, (ref, scored_eps) in regimes.items():
            random_eps = data.get(('random', s), [])
            sc_l = score_set(ref, scored_eps)
            sc_r = score_set(ref, random_eps) if random_eps else []
            entry = {'criteria': criteria(ref, sc_l, sc_r, scored_eps, rng)}
            # also score the coordinator arm under this reference (cross-policy check)
            if ('formation', s) in data:
                sc_f = score_set(ref, data[('formation', s)])
                entry['coord_arm'] = {'mean_rci_star': float(np.mean([x['rci_star'] for x in sc_f])),
                                      'n': len(sc_f)}
                if sc_r:
                    entry['coord_arm']['auroc_vs_random'] = auroc(
                        [x['rci_star'] for x in sc_f], [x['rci_star'] for x in sc_r])
                    entry['coord_arm']['cliffs_delta_vs_random'] = float(cliffs_delta(
                        [x['rci_star'] for x in sc_f], [x['rci_star'] for x in sc_r]))
            lo, hi = boot_ci([x['rci_star'] for x in sc_l])
            entry['learned_rci_star_ci'] = [lo, hi]
            entry['per_episode'] = [{'rci': x['rci'], 'rci_star': x['rci_star'],
                                     'gd': x['gf'] - x['ga'], 'grf_reward': x['grf_reward'],
                                     'cohesion': x['cohesion'], 'interline': x['interline'],
                                     'compactness': x['compactness'], 'spread': x['spread']}
                                    for x in sc_l]
            report['regimes'][f's{s}'][name] = entry
            c = entry['criteria']
            print(f"s{s} {name:15s} RCI*={c['means']['learned_rci_star']:.3f} "
                  f"rand={c['means']['random_rci_star']:.3f} "
                  f"AUROC={c['V2_discriminant']['auroc']:.3f} "
                  f"V1band={c['V1_construct']['pass_band_0.3_0.8']} "
                  f"V1htmt={c['V1_construct']['pass_htmt_0.3_0.85']} "
                  f"SBoe={c['V3_reliability']['sb_odd_even']:.3f} "
                  f"SBfs={c['V3_reliability']['sb_first_second']:.3f} "
                  f"V4d={c['V4_manipulation']['cohens_d']:.2f} "
                  f"V6r={c['V6_outcome']['r']['goal_difference']:+.3f}", flush=True)

    # performance summary
    for (arm, s), eps in data.items():
        report['episodes'][f'{arm}_s{s}'] = {
            'n': len(eps), 'gd_per_episode': float(np.mean([e['gf'] - e['ga'] for e in eps])),
            'gf_total': int(sum(e['gf'] for e in eps)), 'ga_total': int(sum(e['ga'] for e in eps))}
        print(f'{arm} s{s}: n={len(eps)} GD/ep={report["episodes"][f"{arm}_s{s}"]["gd_per_episode"]:+.2f}')

    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2, default=float)
    print('written', args.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--arm', required=True,
                   choices=['learned', 'random', 'formation', 'flat', 'acad3', 'expert'])
    c.add_argument('--seed', type=int, default=7)
    c.add_argument('--episodes', type=int, default=40)
    c.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    c.add_argument('--checkpoint', default='eksperimen_2026-12/checkpoints_acad11b/hmarl_full.pt')
    c.add_argument('--out-dir', required=True)
    c.set_defaults(fn=do_collect)
    s_ = sub.add_parser('score')
    s_.add_argument('--dir', required=True)
    s_.add_argument('--out', required=True)
    s_.set_defaults(fn=do_score)
    a = ap.parse_args()
    a.fn(a)
