"""Play ONE episode with Google Research Football's own PPO2 player.

GRF ships the `ppo2_cnn` player (openai baselines PPO2 + cnn/impala policy).
The official pretrained checkpoints are gone (bucket now denied), so point
--checkpoint at a model trained with gfootball/examples/run_ppo2.py.

Usage:
  python3 scripts/dump_grf_ppo.py --checkpoint /tmp/openai-xxx/checkpoints/00300 \
      --out dumps_episodes/grf_ppo --level 11_vs_11_easy_stochastic
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gfootball.env import config, football_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="dumps_episodes/grf_ppo")
    p.add_argument("--level", default="11_vs_11_easy_stochastic")
    p.add_argument("--policy", default="cnn")
    p.add_argument("--num-players", type=int, default=1,
                   help="How many left players a ppo2_cnn agent controls (1 config each)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    abs_ckpt = os.path.abspath(args.checkpoint)
    players = ["ppo2_cnn:left_players=1,policy={},checkpoint={}".format(
        args.policy, abs_ckpt) for _ in range(args.num_players)]
    cfg = config.Config({
        "level": args.level,
        "action_set": "default",
        "players": players,
        "real_time": False,
        "render": False,
        "dump_full_episodes": True,
        "tracesdir": os.path.abspath(args.out),
    })

    env = football_env.FootballEnv(cfg)
    env.reset()
    steps, done = 0, False
    while not done:
        _, _, done, _ = env.step([])   # PPO2 player acts internally
        steps += 1
    env.close()
    print("episode steps:", steps)


if __name__ == "__main__":
    main()
