"""Run ONE HMARL episode and write a trace.

Outputs (in --out dir):
  episode.dump       GRF native replay dump (open with dumps/replay.py)
  trace.json         per-step states / actions / sub-goals
  summary.json       score, steps, reward, checkpoint metadata

Usage:
  python3 scripts/dump_episode.py --out dumps_episodes/untrained --seed 0
  python3 scripts/dump_episode.py --out dumps_episodes/ep1000 \
      --checkpoint checkpoints_3m/hmarl_model.pt --seed 0
  python3 scripts/dump_episode.py --out dumps_episodes/ippo --algo ippo --seed 0
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from hmarl.env import (
    ACTION_NAMES, NUM_AGENTS, create_raw_env, extract_game_state, get_action_mask,
)
from hmarl.policy import (
    SUBGOAL_EMBED_DIM, HierarchicalActorCritic, HierarchicalController,
    SubGoalEmbedding,
)
from hmarl.utils import (
    ACTION_SPACE_SIZE, EPISODE_MAX_STEPS, HEAD_DIM, HIDDEN_DIM, OBS_DIM,
    extract_obs_vector, load_hmarl_checkpoint,
)


def build_policy(algo, checkpoint, device):
    """Random-init HMARL policy when no checkpoint (untrained baseline).

    Baselines (ippo/mappo) load `dumps/<algo>_model.pt` unless --checkpoint
    given; 'random' returns (None, None, ...) and samples uniform actions.
    """
    if algo == "random":
        return None, None, {"algo": "random", "note": "uniform random actions"}

    if algo in ("ippo", "mappo"):
        from hmarl.utils import load_ckpt
        if algo == "ippo":
            from hmarl.ippo import FlatActorCritic as Cls
        else:
            from hmarl.mappo import SharedActorCritic as Cls
        model = Cls().to(device)
        ckpt = load_ckpt(checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["policy_state"])
        model.eval()
        meta = {k: v for k, v in ckpt.items() if not k.endswith("_state")}
        return model, None, meta

    if checkpoint:
        policy, subgoal_emb, meta = load_hmarl_checkpoint(checkpoint, device=device)
        return policy, subgoal_emb, meta
    torch.manual_seed(0)
    policy = HierarchicalActorCritic(
        obs_dim=OBS_DIM, subgoal_embed_dim=SUBGOAL_EMBED_DIM,
        hidden_dim=HIDDEN_DIM, head_dim=HEAD_DIM, action_dim=ACTION_SPACE_SIZE,
    ).to(device)
    subgoal_emb = SubGoalEmbedding().to(device)
    policy.eval()
    subgoal_emb.eval()
    return policy, subgoal_emb, {"global_step": 0, "note": "random init, untrained"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--algo", choices=["hmarl", "ippo", "mappo", "random"], default="hmarl")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = args.checkpoint
    if checkpoint is None and args.algo in ("ippo", "mappo"):
        checkpoint = f"dumps/{args.algo}_model.pt"
    policy, subgoal_emb, meta = build_policy(args.algo, checkpoint, device)
    controller = HierarchicalController()

    env = create_raw_env(render=args.render, write_dumps=True, log_dir=args.out)
    reset = env.reset()
    obs_raw = reset[0] if isinstance(reset, tuple) else reset
    game_state = extract_game_state(obs_raw)

    steps, total_reward, done = [], 0.0, False
    step = 0
    while not done and step < EPISODE_MAX_STEPS:
        if args.algo == "random":
            macro, sub_goals = None, None
            joint_actions = [int(a) for a in np.random.randint(0, ACTION_SPACE_SIZE, size=NUM_AGENTS)]
        else:
            # Rule-based High/Mid still computed; only HMARL consumes sub-goals.
            macro = controller.get_macro_strategy(game_state)
            sub_goals = controller.get_sub_goals(game_state, macro)
            joint_actions = []
            with torch.no_grad():
                for i in range(NUM_AGENTS):
                    obs_vec = extract_obs_vector(game_state, i, OBS_DIM)
                    if args.algo == "hmarl":
                        sg = subgoal_emb(torch.LongTensor([sub_goals[i]]).to(device)).cpu().numpy().flatten()
                        logits, _ = policy(torch.FloatTensor(obs_vec).unsqueeze(0).to(device),
                                           torch.FloatTensor(sg).unsqueeze(0).to(device))
                    elif args.algo == "mappo":
                        logits = policy.policy_head(policy.actor(torch.FloatTensor(obs_vec).unsqueeze(0).to(device)))
                    else:  # ippo (flat actor-critic)
                        logits, _ = policy(torch.FloatTensor(obs_vec).unsqueeze(0).to(device))
                    # Baselines were evaluated unmasked in scripts/stat_test.py;
                    # only HMARL applies the legal-action mask.
                    if args.algo == "hmarl" and os.environ.get("ACTION_MASK", "1") != "0":
                        mask = torch.from_numpy(get_action_mask(game_state)).to(device)
                        logits = logits.masked_fill(~mask, -1e9)
                    joint_actions.append(int(logits.argmax(dim=-1).item()))

        res = env.step(joint_actions)
        if len(res) == 5:
            obs_new, game_reward, terminated, truncated, info = res
            done = bool(terminated) or bool(truncated)
        else:
            obs_new, game_reward, done, info = res
        game_reward = float(np.sum(game_reward))
        total_reward += game_reward
        new_state = extract_game_state(obs_new)

        steps.append({
            "t": step,
            "score": [int(x) for x in new_state.get("score", [0, 0])],
            "steps_left": int(new_state.get("steps_left", -1)),
            "game_mode": int(new_state.get("game_mode", -1)),
            "macro": None if macro is None else int(macro),
            "sub_goals": None if sub_goals is None else [int(s) for s in sub_goals],
            "actions": [int(a) for a in joint_actions],
            "action_names": [ACTION_NAMES[a] for a in joint_actions],
            "reward": game_reward,
            "ball": [float(x) for x in new_state.get("ball", [0, 0, 0])],
            "ball_owned_team": int(new_state.get("ball_owned_team", -1)),
            "ball_owned_player": int(new_state.get("ball_owned_player", -1)),
            "left_team": [[float(x), float(y)] for x, y in new_state.get("left_team", [])],
            "roles": [int(r) for r in list(new_state.get("left_team_roles", []))[:11]],
            "right_team": [[float(x), float(y)] for x, y in new_state.get("right_team", [])],
        })

        obs_raw, game_state = obs_new, new_state
        step += 1

    env.close()

    score = game_state.get("score", [0, 0])
    gf, ga = int(score[0]), int(score[1])
    counts = np.bincount([a for s in steps for a in s["actions"]], minlength=ACTION_SPACE_SIZE)
    summary = {
        "algo": args.algo,
        "checkpoint": checkpoint,
        "checkpoint_meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str))},
        "seed": args.seed,
        "steps": len(steps),
        "score": [gf, ga],
        "result": "win" if gf > ga else ("loss" if gf < ga else "draw"),
        "cumulative_game_reward": total_reward,
        "action_counts": {ACTION_NAMES[i]: int(c) for i, c in enumerate(counts) if c},
        "dominant_action_pct": float(counts.max() / max(counts.sum(), 1) * 100),
    }
    with open(os.path.join(args.out, "trace.json"), "w") as f:
        json.dump(steps, f)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    dumps = sorted(x for x in os.listdir(args.out) if x.endswith(".dump"))
    print(json.dumps(summary, indent=2))
    print(f"dump files: {dumps}")


if __name__ == "__main__":
    main()
