"""Base GRF environment wrapper with state extraction for hierarchical MARL."""

import atexit
import os
import types
import weakref
from typing import Any, Dict, List, Optional, Tuple

import gfootball.env as football_env
import numpy as np

# GRF's FootballEnvCore.__del__ -> close() -> _unused_engines.append(...);
# at interpreter shutdown that module global is already None -> AttributeError
# ('NoneType' object has no attribute 'append') for any env not explicitly
# closed. Close stragglers here, while globals are still intact.
_open_envs = weakref.WeakSet()


def _close_open_envs():
    for env in list(_open_envs):
        try:
            env.close()
        except Exception:
            pass


atexit.register(_close_open_envs)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ENV_NAME = "11_vs_11_stochastic"
NUM_AGENTS = 11
ACTION_SPACE_SIZE = 19
LOG_DIR = "dumps"

# Observation feature indices in simple115v2 per player
PLAYER_FEATURES = 10  # active, x, y, dx, dy, tired, yellow, red, role, ?
BALL_FEATURES = 11    # x,y,z,dx,dy,dz,rx,ry,rz,owned_team,owned_player
LEFT_START = 0        # left team features start at index 0 (after ball)
# Actually in simple115v2: ball(11) + left(11*10) + right(11*10) + game_state(8)
# But the actual layout is different. Let's just use the raw features directly.

# GRF observation keys for raw representation
RAW_OBS_KEYS = [
    'ball', 'ball_direction', 'ball_rotation',
    'ball_owned_team', 'ball_owned_player',
    'left_team', 'left_team_direction', 'left_team_tired_factor',
    'left_team_yellow_card', 'left_team_active', 'left_team_roles',
    'right_team', 'right_team_direction', 'right_team_tired_factor',
    'right_team_yellow_card', 'right_team_active', 'right_team_roles',
    'active', 'designated', 'sticky_actions',
    'score', 'steps_left', 'game_mode',
]

# Role constants
ROLE_GK = 0
ROLE_CB = 1
ROLE_LB = 2  # LB in GRF = Left Back
ROLE_RB = 3  # RB in GRF = Right Back
ROLE_DM = 4
ROLE_CM = 5
ROLE_LM = 6  # Left Wing
ROLE_RM = 7  # Right Wing
ROLE_AM = 8
ROLE_CF = 9

ROLE_NAMES = {
    ROLE_GK: 'GK', ROLE_CB: 'CB', ROLE_LB: 'LB', ROLE_RB: 'RB',
    ROLE_DM: 'DM', ROLE_CM: 'CM', ROLE_LM: 'LM', ROLE_RM: 'RM',
    ROLE_AM: 'AM', ROLE_CF: 'CF',
}

# 4-3-3 formation mapping: role_id -> player_index
FORMATION_433 = {
    0: ROLE_GK, 1: ROLE_CB, 2: ROLE_CB, 3: ROLE_LB, 4: ROLE_RB,
    5: ROLE_DM, 6: ROLE_CM, 7: ROLE_CM, 8: ROLE_LM, 9: ROLE_RM, 10: ROLE_CF,
}

# Tactical unit grouping by role
TACTICAL_UNITS = {
    'defense': [ROLE_GK, ROLE_CB, ROLE_LB, ROLE_RB],
    'midfield': [ROLE_DM, ROLE_CM, ROLE_AM],
    'attack': [ROLE_LM, ROLE_RM, ROLE_CF],
}

# GRF action names (index -> name)
ACTION_NAMES = [
    'idle',
    'left', 'top_left', 'top', 'top_right',
    'right', 'bottom_right', 'bottom', 'bottom_left',
    'long_pass', 'high_pass', 'short_pass', 'shot',
    'sprint', 'release_direction', 'release_sprint',
    'sliding', 'dribble', 'release_dribble',
]

# Action category mapping for RCI category-based matching
ACTION_CATEGORIES = {
    'passing': {9, 10, 11},       # long_pass, high_pass, short_pass
    'shooting': {12},              # shot
    'movement': {1, 2, 3, 4, 5, 6, 7, 8, 13},  # 8 directions + sprint
    'ball_control': {17},          # dribble
    'defensive': {0, 14, 15, 16, 18},  # idle, release_direction, release_sprint, sliding, release_dribble
}


# Illegal actions per ball-ownership mode (Saltyfish, Kaggle Football 2020
# 2nd place): masks away impossible moves to shrink the exploration space.
# 2026-10-26: flag so the pre-fix mask stays reproducible — the reported 3M
# and obs106 evaluations were run with the old mask (only action 16).
# HMARL_MASK_RELEASE_NOOP=0 restores it.
MASK_RELEASE_NOOP = os.environ.get('HMARL_MASK_RELEASE_NOOP', '1') == '1'

# 2026-12-08: 14/15/18 (release_direction / release_sprint / release_dribble)
# are no-ops that happen to PRESERVE the current movement under GRF sticky
# actions.  Spamming 14 is the cheapest way to "keep running", so the policy
# collapsed onto it in 68.9% (3M run) and 99.1% (obs106) of steps -- and that
# is exactly the reported symptom "semua pemain berlari ke arah yang sama".
# The 2026-10-26 mask only removed 14/15/16/18 while WE owned the ball, i.e.
# during the ~6% of steps with possession; the attractor survived the other
# 94%.  They are now illegal in every ownership mode: keeping a direction is
# still free (repeat the movement action, which sticky actions hold), so no
# capability is lost.
# 18 (release_dribble) is a real action once dribbling, so it stays legal
_ALWAYS_ILLEGAL_NOOP = (14, 15) if MASK_RELEASE_NOOP else ()

_ILLEGAL_BY_OWNER = {
    0: _ALWAYS_ILLEGAL_NOOP + (16,),        # we own: + no sliding (18 stays legal)
    1: _ALWAYS_ILLEGAL_NOOP + (9, 10, 11, 12, 17, 18),  # opponent owns: no pass/shot/dribble
    -1: _ALWAYS_ILLEGAL_NOOP + (9, 10, 11, 12, 16, 17, 18),  # loose: those + sliding
}


def get_action_mask(game_state: Dict) -> np.ndarray:
    """Bool mask (19,) — True = legal action for the current ball ownership.

    Unknown/missing ownership -> all actions legal (fail-open).
    """
    mask = np.ones(ACTION_SPACE_SIZE, dtype=bool)
    if 'ball_owned_team' not in game_state:
        return mask  # fail-open: unknown state -> all legal
    owner = game_state['ball_owned_team']
    for a in _ILLEGAL_BY_OWNER.get(owner, ()):
        mask[a] = False
    return mask


def get_action_category(action: int) -> str:
    """Map GRF action index to tactical category."""
    for cat, actions in ACTION_CATEGORIES.items():
        if action in actions:
            return cat
    return 'defensive'


# ---------------------------------------------------------------------------
# Environment patching
# ---------------------------------------------------------------------------

def _patch_grf_env(env: Any) -> Any:
    """Patch GRF environment for modern gym compatibility."""
    orig_reset = env.reset
    orig_step = env.step

    def reset_wrapper(self_env, *args, **kwargs):
        try:
            result = orig_reset(*args, **kwargs)
        except TypeError:
            result = orig_reset()
        if isinstance(result, tuple) and len(result) == 2:
            return result
        return result, {}

    def step_wrapper(self_env, *args, **kwargs):
        result = orig_step(*args, **kwargs)
        if len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info
        return result

    env.reset = types.MethodType(reset_wrapper, env)
    env.step = types.MethodType(step_wrapper, env)

    # Recursively patch inner environments
    if hasattr(env, 'env'):
        _patch_grf_env(env.env)

    return env


# ---------------------------------------------------------------------------
# Raw observation parser
# ---------------------------------------------------------------------------

def create_raw_env(
    env_name: str = ENV_NAME,
    num_agents: int = NUM_AGENTS,
    log_dir: str = LOG_DIR,
    render: bool = False,
    write_dumps: bool = False,
    rewards: str = "scoring",
) -> Any:
    """Create GRF environment with raw representation.

    rewards: comma-separated GRF reward list; 'checkpoints' adds the built-in
    dense checkpoint reward on top of 'scoring' (Saltyfish Kaggle 2020 recipe:
    use checkpoints early, drop them once offense is learned).
    """
    env = football_env.create_environment(
        env_name=env_name,
        representation="raw",
        number_of_left_players_agent_controls=num_agents,
        stacked=False,
        logdir=log_dir,
        write_full_episode_dumps=write_dumps,
        render=render,
        rewards=rewards,
    )
    # 2026-12-18: academy scenarios (single controlled player) are wrapped by
    # gfootball's own single-agent wrappers, which still return the 4-tuple
    # (obs, reward, done, info).  gym 0.26's Wrapper.step hard-unpacks five
    # values, so stepping the academy env raised
    # "not enough values to unpack (expected 5, got 4)".  11v11 happens to
    # return five natively, which is why this only shows up on the curriculum.
    env = _patch_grf_env(env)
    _open_envs.add(env)
    return env


def create_simple_env(
    env_name: str = ENV_NAME,
    num_agents: int = NUM_AGENTS,
    log_dir: str = LOG_DIR,
    render: bool = False,
    write_dumps: bool = False,
) -> Any:
    """Create GRF environment with simple115v2 representation."""
    env = football_env.create_environment(
        env_name=env_name,
        representation="simple115v2",
        number_of_left_players_agent_controls=num_agents,
        stacked=False,
        logdir=log_dir,
        write_full_episode_dumps=write_dumps,
        render=render,
    )
    _open_envs.add(env)
    return env


# ---------------------------------------------------------------------------
# State extraction helpers
# ---------------------------------------------------------------------------

def extract_game_state(obs: Any) -> Dict[str, Any]:
    """Extract structured game state from GRF raw observation.

    Works with both raw dict and simple115v2 array observations.
    For raw obs: returns the dict directly.
    For simple115v2: parses the 115-feature vector.
    """
    if isinstance(obs, dict):
        return obs

    # GRF raw obs: list of dicts (one per controlled agent, all identical)
    if isinstance(obs, list) and len(obs) > 0:
        if isinstance(obs[0], dict):
            return obs[0]

    # Parse simple115v2 (shape: (11, 115) for 11 controlled agents)
    # In simple115v2, each agent sees the same global state
    # The obs is (num_agents, 115) but all agents get same global features
    if isinstance(obs, np.ndarray) and obs.ndim == 2:
        # Use the first agent's observation (all share same global state)
        flat = obs[0]
        return _parse_simple115v2(flat)

    return {}


def _parse_simple115v2(flat: np.ndarray) -> Dict[str, Any]:
    """Parse the 115-feature simple115v2 vector into structured state."""
    state = {}
    idx = 0

    # Ball: x, y, z, dx, dy, dz, rx, ry, rz
    state['ball'] = flat[idx:idx+3].tolist()
    idx += 3
    state['ball_direction'] = flat[idx:idx+3].tolist()
    idx += 3
    state['ball_rotation'] = flat[idx:idx+3].tolist()
    idx += 3
    # ball_owned_team, ball_owned_player
    state['ball_owned_team'] = int(round(flat[idx]))
    idx += 1
    state['ball_owned_player'] = int(round(flat[idx]))
    idx += 1

    # Left team: 11 players × 10 features
    left_team = []
    left_roles = []
    for p in range(11):
        active = bool(round(flat[idx]))
        idx += 1
        x, y = flat[idx], flat[idx+1]
        idx += 2
        dx, dy = flat[idx], flat[idx+1]
        idx += 2
        tired = flat[idx]
        idx += 1
        yellow = int(round(flat[idx]))
        idx += 1
        red = int(round(flat[idx]))
        idx += 1
        role = int(round(flat[idx]))
        idx += 1
        left_team.append([x, y])
        left_roles.append(role)

    state['left_team'] = left_team
    state['left_team_roles'] = left_roles

    # Right team: 11 players × 10 features
    right_team = []
    for p in range(11):
        idx += 1  # active
        x, y = flat[idx], flat[idx+1]
        idx += 2
        idx += 2  # direction
        idx += 1  # tired
        idx += 1  # yellow
        idx += 1  # red
        idx += 1  # role
        right_team.append([x, y])

    state['right_team'] = right_team

    # Remaining features: sticky_actions (10), game_mode (7)
    # The exact layout varies; skip for now if we can't parse
    try:
        state['steps_left'] = int(round(flat[-2])) if len(flat) > 113 else 3000
        state['score'] = [0, 0]  # Not directly in simple115v2
        state['game_mode'] = 0
    except (IndexError, ValueError):
        state['steps_left'] = 3000
        state['score'] = [0, 0]
        state['game_mode'] = 0

    return state


# ---------------------------------------------------------------------------
# Role-based formation targets (2026-12-15)
# ---------------------------------------------------------------------------
# BUG FIX: compute_formation_targets() and metrics.formation_adherence_index()
# both indexed a fixed slot template by PLAYER INDEX.  GRF does not order the
# eleven players by role: at kickoff the left team came back as
#   roles = [0 7 9 2 1 1 3 5 5 5 6]
# i.e. index 1 is a right winger (7) while the template expected a centre back.
# The shaping therefore pulled players towards positions that do not belong to
# their role -- which is one concrete cause of the reported symptom "semua
# pemain berlari ke arah yang sama" and of FAI scoring 0.83 while the team
# conceded 10 goals per episode.  Targets are now derived from the role id,
# with symmetric slots assigned within a group of equal roles.
_ROLE_BASE_SLOT = {
    ROLE_GK: (-0.92, 0.00),
    ROLE_CB: (-0.62, 0.00),   # split left/right below
    ROLE_LB: (-0.55, -0.30),
    ROLE_RB: (-0.55, 0.30),
    ROLE_DM: (-0.30, 0.00),
    ROLE_CM: (-0.15, 0.00),   # split below
    ROLE_LM: (0.25, -0.32),
    ROLE_RM: (0.25, 0.32),
    ROLE_AM: (0.10, 0.00),
    ROLE_CF: (0.40, 0.00),
}

_ROLE_SPREAD = {ROLE_CB: 0.24, ROLE_CM: 0.28}   # full separation (n=2 -> +-half)


def role_formation_targets(game_state: Dict, ball_pos: Optional[List[float]] = None,
                           team: str = 'left', shift: bool = False) -> List[List[float]]:
    """Formation target per player index, derived from each player's ROLE.

    Shared by the reward shaping (hmarl/reward.py) and the FAI metric
    (hmarl/metrics.py) so the two cannot disagree.
    """
    _raw_roles = game_state.get(f'{team}_team_roles')
    roles = list(np.asarray(_raw_roles).ravel())[:11] if _raw_roles is not None else []
    if len(roles) < 11:
        roles = [ROLE_GK, ROLE_CB, ROLE_CB, ROLE_LB, ROLE_RB,
                 ROLE_DM, ROLE_CM, ROLE_CM, ROLE_LM, ROLE_RM, ROLE_CF]

    # 2026-12-15: shift=False by default.  Ball-relative shifting made the
    # potential farmable: when the ball sits deep in our own half every target
    # moved back with it, so the eleven agents earned formation reward by
    # retreating together.  The dump of dumps_ent003_10m showed exactly that
    # attractor ("left" 20.7% + "top_right" 14.1% of all actions, possession
    # falling).  Role zones are now absolute; shifting stays available for
    # reporting only.
    if shift:
        if ball_pos is None:
            ball_pos = get_ball_position(game_state)
        shift_x = ball_pos[0] * 0.3
        shift_y = ball_pos[1] * 0.15
    else:
        shift_x = 0.0
        shift_y = 0.0

    # group indices by role so duplicates can be spread symmetrically
    groups: Dict[int, List[int]] = {}
    for i, r in enumerate(roles):
        groups.setdefault(int(r), []).append(i)

    targets = [[0.0, 0.0] for _ in range(11)]
    for role, idxs in groups.items():
        bx, by = _ROLE_BASE_SLOT.get(role, (0.0, 0.0))
        spread = _ROLE_SPREAD.get(role, 0.0)
        n = len(idxs)
        for k, i in enumerate(sorted(idxs)):
            # n == 1 -> centre; n == 2 -> -/ +; n == 3 -> -/0/+
            off = 0.0 if n == 1 else (k - (n - 1) / 2.0) * spread
            targets[i] = [float(np.clip(bx + shift_x, -1.0, 1.0)),
                          float(np.clip(by + off + shift_y, -0.42, 0.42))]
    return targets


def get_ball_position(game_state: Dict) -> List[float]:
    """Get ball [x, y] position."""
    ball = game_state.get('ball', [0, 0, 0])
    return [ball[0], ball[1]] if len(ball) >= 2 else [0, 0]


def get_ball_x(game_state: Dict) -> float:
    """Get ball x-coordinate (left=-1, right=1)."""
    return game_state.get('ball', [0, 0, 0])[0]


def ball_owned_by_us(game_state: Dict, team_id: int = 0) -> bool:
    """Check if ball is owned by our team."""
    return game_state.get('ball_owned_team', -1) == team_id


def get_player_position(game_state: Dict, team: str, player_idx: int) -> List[float]:
    """Get [x, y] position of a specific player."""
    key = f'{team}_team'
    positions = game_state.get(key, [])
    if player_idx < len(positions):
        return positions[player_idx]
    return [0, 0]


def get_player_role(game_state: Dict, team: str, player_idx: int) -> int:
    """Get role ID of a specific player."""
    # GRF raw obs uses 'left_team_roles', 'right_team_roles'
    for key in (f'{team}_team_roles', f'{team}_roles'):
        roles = game_state.get(key, [])
        if player_idx < len(roles):
            return roles[player_idx]
    return ROLE_CM  # default


def get_distance(pos1: List[float], pos2: List[float]) -> float:
    """Euclidean distance between two [x, y] positions."""
    return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
