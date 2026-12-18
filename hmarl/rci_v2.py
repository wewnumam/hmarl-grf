"""Role Coherence Index v2 — expert-free, continuous, credit-weighted.

Replaces hmarl.rci (which compared actions to a rule-based expert policy with a
binary match).  See docs/FULL_HMARL_DESIGN.md for the full rationale.

Definition (per agent i at step t):

    c_t   = (possession state, 3x3 ball zone)               # 27 contexts
    q_rho,c = reference action distribution for role rho      # from the team's
              in context c                                   # own play,
                                                             # Laplace-smoothed
    p_hat_i = moving average of agent i's action one-hots     # window W
    s_i,t = exp(-D_KL(p_hat_i || q_{rho_i,c_t}))              # continuous (0,1]
    w_i,t = 1 / (1 + d(i, ball) / radius)                     # credit weight
    rci_t = sum_i w_i,t s_i,t / sum_i w_i,t
    RCI    = mean_t rci_t
    z      = (RCI - mu_perm) / sd_perm                        # role permutation
    RCI*   = sigmoid(z)                                       # 0.5 = chance

No expert policy appears anywhere in the definition.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

NUM_ROLES = 10          # GRF role ids 0..9
NUM_ACTIONS = 19
X_BINS = np.array([-1.0, -1 / 3, 1 / 3, 1.0])
Y_BINS = np.array([-0.42, -0.14, 0.14, 0.42])


def possession_state(game_state: Dict) -> int:
    """0 = we have it, 1 = opponent, 2 = loose."""
    owner = game_state.get('ball_owned_team', -1)
    if owner == 0:
        return 0
    if owner == 1:
        return 1
    return 2


def ball_zone(game_state: Dict) -> int:
    """3x3 zone index 0..8 from the ball position."""
    ball = game_state.get('ball', [0.0, 0.0, 0.0])
    xb = int(np.clip(np.digitize(ball[0], X_BINS[1:-1]), 0, 2))
    yb = int(np.clip(np.digitize(ball[1], Y_BINS[1:-1]), 0, 2))
    return xb * 3 + yb


def context_id(game_state: Dict) -> int:
    """Context = possession state x ball zone (27 buckets)."""
    return possession_state(game_state) * 9 + ball_zone(game_state)


class RoleCoherenceIndexV2:
    """Fit a role-conditional reference from play, then score episodes."""

    def __init__(self, num_actions: int = NUM_ACTIONS, num_roles: int = NUM_ROLES,
                 window: int = 25, laplace: float = 1.0,
                 involve_radius: float = 0.25, n_perm: int = 100, seed: int = 0):
        self.A = num_actions
        self.R = num_roles
        self.C = 27
        self.window = window
        self.laplace = laplace
        self.radius = involve_radius
        self.n_perm = n_perm
        self.rng = np.random.default_rng(seed)
        # counts[role, context, action]
        self.counts = np.zeros((self.R, self.C, self.A), dtype=np.float64)
        self._q: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ fit
    def add_step(self, game_state: Dict, actions: Sequence[int],
                 roles: Sequence[int]) -> None:
        c = context_id(game_state)
        for i, a in enumerate(actions):
            if i >= len(roles):
                continue
            r = int(roles[i])
            if 0 <= r < self.R and 0 <= int(a) < self.A:
                self.counts[r, c, int(a)] += 1.0

    def finalize(self) -> None:
        """Turn counts into smoothed reference distributions q[role, context, a]."""
        counts = self.counts + self.laplace
        self._q = counts / counts.sum(axis=-1, keepdims=True)

    @property
    def q(self) -> np.ndarray:
        if self._q is None:
            self.finalize()
        return self._q

    # ---------------------------------------------------------------- score
    def _alignment_tensor(self, steps: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute S[role, t, i] = exp(-KL(p_hat_{t,i} || q[role, c_t])) and weights.

        Vectorised so the permutation null costs one gather per draw instead of
        re-running the KL over every step.
        """
        q = self.q                                   # (R, C, A)
        T = len(steps)
        A = self.A
        p = np.empty((T, q.shape[0] * 0 + 0, A))     # placeholder shape (unused)
        # build p_hat (T, n_i, A) with an EMA over the episode
        n = len(steps[0]['actions'])
        p_hat = np.full((T, n, A), 1.0 / A)
        ema = np.full((n, A), 1.0 / A)
        for t, step in enumerate(steps):
            onehot = np.zeros((n, A))
            for i, a in enumerate(step['actions']):
                if 0 <= int(a) < A:
                    onehot[i, int(a)] = 1.0
            ema = ema * (1.0 - 1.0 / self.window) + onehot * (1.0 / self.window)
            p_hat[t] = ema
        p_hat = np.clip(p_hat, 1e-9, 1.0)
        p_hat /= p_hat.sum(axis=-1, keepdims=True)

        ctx = np.asarray([step['context'] for step in steps], dtype=int)       # (T,)
        w = np.empty((T, n))
        for t, step in enumerate(steps):
            w[t] = 1.0 / (1.0 + np.asarray(step['ball_dist'], dtype=float) / self.radius)

        S = np.empty((self.R, T, n))
        for r in range(self.R):
            qa = q[r][ctx]                            # (T, A)
            qa = np.clip(qa[:, None, :], 1e-9, 1.0)   # (T, 1, A)
            kl = np.sum(p_hat * np.log(p_hat / qa), axis=-1)   # (T, n)
            S[r] = np.exp(-kl)
        return S, w

    def score(self, steps: List[Dict], roles: Sequence[int],
              normalize: bool = True) -> Dict[str, float]:
        """Score one episode.

        steps: list of {context, actions[11], ball_dist[11]}
        roles: the role vector (per agent) used during the episode
        normalize: divide out the role-permutation null (RCI* in (0,1))
        """
        if not steps:
            return {'rci': 0.0, 'rci_star': 0.0, 'perm_mean': float('nan'),
                    'perm_sd': float('nan'), 'z': float('nan')}
        S, w = self._alignment_tensor(steps)
        roles = np.asarray(roles, dtype=int)
        n = roles.size

        def _agg(role_vec: np.ndarray) -> float:
            vals = S[role_vec, np.arange(len(steps))[:, None], np.arange(n)[None, :]]
            denom = w.sum()
            if denom <= 1e-9:
                return 0.0
            return float((vals * w).sum() / denom)

        raw = _agg(roles)
        if not normalize or self.n_perm <= 0:
            return {'rci': raw, 'rci_star': raw, 'perm_mean': float('nan'),
                    'perm_sd': float('nan'), 'z': float('nan')}

        perm_scores = np.empty(self.n_perm)
        for k in range(self.n_perm):
            perm_scores[k] = _agg(roles[self.rng.permutation(n)])
        mu, sd = float(perm_scores.mean()), float(perm_scores.std() + 1e-9)
        z = (raw - mu) / sd
        return {'rci': raw, 'rci_star': float(1.0 / (1.0 + np.exp(-z))),
                'perm_mean': mu, 'perm_sd': sd, 'z': float(z)}


# ---------------------------------------------------------------------------
# Helpers to build the per-step records from a rollout
# ---------------------------------------------------------------------------
def step_record(game_state: Dict, actions: Sequence[int],
                ball_pos: Sequence[float], player_positions: Sequence[Sequence[float]]) -> Dict:
    ctx = context_id(game_state)
    ball = np.asarray(ball_pos, dtype=float)
    dists = [float(np.linalg.norm(np.asarray(p, dtype=float) - ball)) for p in player_positions]
    return {'context': ctx, 'actions': list(actions), 'ball_dist': dists}


def split_half_reliability(scores: Sequence[float]) -> float:
    """Spearman-Brown reliability from odd/even episode halves."""
    s = np.asarray(scores, dtype=float)
    if s.size < 4:
        return float('nan')
    odd, even = s[0::2], s[1::2]
    m = min(odd.size, even.size)
    if m < 2 or odd[:m].std() < 1e-9 or even[:m].std() < 1e-9:
        return float('nan')
    r = float(np.corrcoef(odd[:m], even[:m])[0, 1])
    sb = 2 * r / (1 + r) if r > -1 else float('nan')
    return float(sb)
