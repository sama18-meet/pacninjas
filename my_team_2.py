"""
my_team.py - Evaluator / Executor team for the UPF Pacman Capture-the-Flag contest
(https://github.com/aig-upf/pacman-contest).

Each agent runs the same two-block pipeline every turn:

    EnemyTracker.update  ->  ContextBuilder.update  ->  select_mode  ->  resolve_objective  ->  Executor.execute
    (where are they?)        (per-turn packet)          (EVALUATOR: role + goal tiles)          (EXECUTOR: action)

File layout (every block can be tested or replaced on its own):
    1. Config            all tunable numbers in one place
    2. Helpers           BFS, belief utilities
    3. MapInfo           static map data, computed once per game
    4. EnemyTracker      exact grid Bayes filter, shared by both agents
    5. ThreatMap         per turn: earliest time a lethal ghost can reach each tile
    6. TurnContext       the per-turn packet, updated incrementally
    7. Scorers           risk / offense / defense -> Score(urgency, value)
    8. Arbitration       hysteresis, teammate coordination, select_mode
    9. Objectives        target tiles (+ bonuses) for the chosen mode
   10. Executor          cost model, A*, safety check, emergency fallback
   11. Agent            wiring + create_team

To swap a piece: pass a different scorer in `scorers=`, a different Config, or subclass
Executor / ContextBuilder. Nothing else needs to change.

Rules this file relies on (checked against capture.py of the fork):
    * sonar = manhattan + uniform{-6..6}; sight range 5, shared by teammates
    * hidden enemies still expose is_pacman, scared_timer and num_carrying
    * a dead pacman drops its food; an eaten scared ghost respawns with scared_timer = 0
    * game_state.data.timeleft counts moves of all four agents
"""

import heapq
import itertools
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

try:  # package layout of the UPF fork
    from contest.capture_agents import CaptureAgent
    from contest.game import Directions
    from contest.util import manhattan_distance, nearest_point
except ImportError:  # flat layout (running from inside src/contest or older forks)
    from capture_agents import CaptureAgent
    from game import Directions
    from util import manhattan_distance, nearest_point

Tile = Tuple[int, int]

OFFENSE, DEFEND, RETREAT = "OFFENSE", "DEFEND", "RETREAT"
MODES = (OFFENSE, DEFEND, RETREAT)

SONAR_NOISE = 6      # reading = true manhattan distance + U{-6..6}
SIGHT_RANGE = 5      # enemies within 5 (manhattan) of any teammate are visible
SCARED_TIME = 40
MIN_FOOD = 2         # the game ends when only 2 dots are left on a side
INF = 10 ** 6

STEP = {Directions.NORTH: (0, 1), Directions.SOUTH: (0, -1),
        Directions.EAST: (1, 0), Directions.WEST: (-1, 0)}


# =====================================================================================
# 1. Config
# =====================================================================================

@dataclass
class Config:
    """Every tunable number. Pass a modified copy to an agent to experiment."""
    # Tracker / threat
    threat_belief_mass: float = 0.95     # belief mass used as BFS sources for the ThreatMap
    # Arbitration
    hysteresis_bonus: float = 0.5
    # Risk
    carry_half_stake: float = 5.0        # carrying this much food makes the stake 0.5
    home_time_margin: int = 4            # spare moves kept to bank food before the game ends
    # Retreat / surrender
    max_surrender_carry: int = 2         # never surrender with more food than this
    refood_fraction: float = 0.5         # share of dropped food we expect to re-eat
    points_per_move: float = 0.05        # average value of one move (for the surrender trade-off)
    # Offense
    max_offense_targets: int = 8
    # Executor costs
    lethal_cost: float = 500.0           # a ghost gets to the tile before or when I do
    near_cost: float = 50.0              # a ghost gets there one move after me
    trap_cost: float = 200.0             # a ghost reaches the dead-end mouth before I can exit
    border_cost: float = 1000.0          # DEFEND: crossing into enemy land as a ghost
    pickup_eps: float = 0.01             # food/capsule tie-breaker (keeps the heuristic admissible)
    target_bonus_scale: float = 8.0      # 1.0 of target value is worth this many steps
    max_expansions: int = 1500
    time_budget: float = 0.6             # seconds for the search
    # Debug
    debug_draw: bool = False             # colour the plan on the board (needs graphics)
    raise_errors: bool = False           # True while developing; False in the contest


# =====================================================================================
# 2. Helpers
# =====================================================================================

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def as_tile(pos) -> Optional[Tile]:
    """Round a (possibly half-step) position to an integer tile."""
    if pos is None:
        return None
    x, y = nearest_point(pos)
    return int(x), int(y)


def bfs_distances(sources, neighbors: Dict[Tile, List[Tile]]) -> Dict[Tile, int]:
    """Multi-source BFS: distance from every reachable tile to the nearest source."""
    dist = {s: 0 for s in sources}
    queue = deque(dist)
    while queue:
        t = queue.popleft()
        for n in neighbors[t]:
            if n not in dist:
                dist[n] = dist[t] + 1
                queue.append(n)
    return dist


def most_likely(belief: Dict[Tile, float]) -> Tile:
    return max(belief, key=belief.get)


def top_tiles(belief: Dict[Tile, float], mass: float) -> List[Tile]:
    """Smallest set of most likely tiles that together hold `mass` probability."""
    tiles, total = [], 0.0
    for t, p in sorted(belief.items(), key=lambda kv: -kv[1]):
        tiles.append(t)
        total += p
        if total >= mass:
            break
    return tiles


def expected_distance(belief: Dict[Tile, float], pos: Tile, dist: Callable) -> float:
    return sum(p * dist(t, pos) for t, p in belief.items())


class Memo:
    """Recompute a named value only when its input key changes."""

    def __init__(self):
        self._store = {}

    def get(self, name, key, compute):
        hit = self._store.get(name)
        if hit is None or hit[0] != key:
            hit = (key, compute())
            self._store[name] = hit
        return hit[1]


# =====================================================================================
# 3. MapInfo - static data, computed once per game
# =====================================================================================

class MapInfo:
    """Walls, adjacency, sides, borders, dead ends and static food values."""

    def __init__(self, game_state, is_red: bool, distancer):
        walls = game_state.get_walls()
        self.width, self.height = walls.width, walls.height
        self.is_red = is_red
        self._distancer = distancer
        self._mid = self.width // 2

        self.tiles = [(x, y) for x in range(self.width) for y in range(self.height) if not walls[x][y]]
        tile_set = set(self.tiles)
        self.moves = {t: [(a, (t[0] + dx, t[1] + dy)) for a, (dx, dy) in STEP.items()
                          if (t[0] + dx, t[1] + dy) in tile_set] for t in self.tiles}
        self.neighbors = {t: [n for _, n in self.moves[t]] for t in self.tiles}

        border_x = self._mid - 1 if is_red else self._mid
        self.home_border = [t for t in self.tiles if t[0] == border_x]
        # Border tiles with an opening to the other side: the real bottlenecks between halves.
        self.entry_points = [t for t in self.home_border
                             if any(not self.is_home(n) for n in self.neighbors[t])] or self.home_border
        self.dist_to_home_border = bfs_distances(self.home_border, self.neighbors)
        self.dead_end_depth, self.dead_end_mouth = self._compute_dead_ends()
        self._food_value_cache: Dict[Tile, float] = {}

    # --- queries -----------------------------------------------------------------
    def is_home(self, tile: Tile) -> bool:
        return tile[0] < self._mid if self.is_red else tile[0] >= self._mid

    def dist(self, a: Tile, b: Tile) -> int:
        return self._distancer.get_distance(a, b)

    def step(self, tile: Tile, action: str) -> Tile:
        if action == Directions.STOP:
            return tile
        dx, dy = STEP[action]
        return tile[0] + dx, tile[1] + dy

    def mouth(self, tile: Tile) -> Tile:
        """Entrance of the dead end containing `tile` (the tile itself if not in one)."""
        return self.dead_end_mouth.get(tile, tile)

    def base_food_value(self, food: Tile) -> float:
        """Location-only value in (0, 1]: close to our border and outside dead ends is better."""
        if food not in self._food_value_cache:
            border = self.dist_to_home_border.get(food, self.width)
            depth = self.dead_end_depth.get(food, 0)
            self._food_value_cache[food] = 1.0 / (1.0 + 0.06 * border) / (1.0 + 0.4 * depth)
        return self._food_value_cache[food]

    # --- precomputation ------------------------------------------------------------
    def _compute_dead_ends(self):
        """Peel degree-1 tiles repeatedly; what gets peeled lies in a dead end.
        depth = steps to the open tile at the entrance (the mouth)."""
        degree = {t: len(self.neighbors[t]) for t in self.tiles}
        peeled = set()
        stack = [t for t in self.tiles if degree[t] <= 1]
        while stack:
            t = stack.pop()
            if t in peeled:
                continue
            peeled.add(t)
            for n in self.neighbors[t]:
                if n not in peeled:
                    degree[n] -= 1
                    if degree[n] <= 1:
                        stack.append(n)

        depth = {t: 0 for t in self.tiles}
        mouth: Dict[Tile, Tile] = {}
        if len(peeled) == len(self.tiles):       # tree-shaped map: no open core
            return depth, mouth
        queue = deque()
        for t in self.tiles:
            if t not in peeled:
                for n in self.neighbors[t]:
                    if n in peeled and n not in mouth:
                        mouth[n], depth[n] = t, 1
                        queue.append(n)
        while queue:
            t = queue.popleft()
            for n in self.neighbors[t]:
                if n in peeled and n not in mouth:
                    mouth[n], depth[n] = mouth[t], depth[t] + 1
                    queue.append(n)
        return depth, mouth


# =====================================================================================
# 4. EnemyTracker - exact grid Bayes filter shared by both agents
# =====================================================================================

class EnemyTracker:
    """One belief {tile: prob} per enemy.

    Each update applies, in order:
      motion     spread the enemy that moved since our last look by one step (uniform, incl. Stop)
      pins       visible -> exact; our food/capsule vanished -> the enemy that just moved is there;
                 a nearby visible enemy vanished -> it was eaten, back to its start tile
      evidence   keep tiles consistent with: out of sight of both of us, the sonar interval
                 [r-6, r+6], and the enemy's known side (is_pacman <=> on our half)
    """

    def __init__(self, map_info: MapInfo, game_state, opponents: List[int]):
        self.map = map_info
        self.start = {e: as_tile(game_state.get_initial_agent_position(e)) for e in opponents}
        self.belief = {e: {self.start[e]: 1.0} for e in opponents}
        self.last_seen: Dict[int, Optional[Tile]] = {e: None for e in opponents}
        self.last_defended: Optional[set] = None
        self.updates = 0

    def update(self, game_state, my_index: int, team: List[int], defended: set):
        my_pos = as_tile(game_state.get_agent_position(my_index))
        team_pos = [as_tile(game_state.get_agent_position(i)) for i in team]
        readings = game_state.get_agent_distances()
        just_moved = (my_index - 1) % game_state.get_num_agents()
        nobody_moved_yet = self.updates == 0 and my_index == 0
        vanished = (self.last_defended - defended) if self.last_defended is not None else set()

        for e in self.belief:
            state = game_state.get_agent_state(e)
            seen = as_tile(state.get_position())
            belief = self.belief[e]
            if e == just_moved and not nobody_moved_yet:
                belief = self._elapse(belief)

            if seen is not None:
                belief = {seen: 1.0}
            elif e == just_moved and vanished:
                belief = {next(iter(vanished)): 1.0}
            else:
                if self._was_eaten(e, team_pos):
                    belief = {self.start[e]: 1.0}
                belief = self._observe(belief, my_pos, team_pos, readings[e], state.is_pacman)

            self.belief[e] = belief
            self.last_seen[e] = seen

        self.last_defended = defended
        self.updates += 1

    def pin(self, enemy: int, tile: Tile):
        self.belief[enemy] = {tile: 1.0}

    # --- internals -------------------------------------------------------------------
    def _was_eaten(self, e: int, team_pos: List[Tile]) -> bool:
        """Seen within 4 of a teammate last look: one step can't take it out of sight range."""
        last = self.last_seen[e]
        return last is not None and min(manhattan_distance(last, p) for p in team_pos) <= SIGHT_RANGE - 1

    def _elapse(self, belief):
        new = {}
        for t, p in belief.items():
            options = [t] + self.map.neighbors[t]
            for n in options:
                new[n] = new.get(n, 0.0) + p / len(options)
        return new

    def _consistent(self, t, my_pos, team_pos, reading, is_pacman) -> bool:
        return (self.map.is_home(t) == is_pacman
                and all(manhattan_distance(t, p) > SIGHT_RANGE for p in team_pos)
                and abs(reading - manhattan_distance(t, my_pos)) <= SONAR_NOISE)

    def _observe(self, belief, my_pos, team_pos, reading, is_pacman):
        new = {t: p for t, p in belief.items() if self._consistent(t, my_pos, team_pos, reading, is_pacman)}
        if not new:   # inconsistency (e.g. a missed respawn): re-seed from this reading alone
            new = {t: 1.0 for t in self.map.tiles if self._consistent(t, my_pos, team_pos, reading, is_pacman)}
        if not new:
            return belief
        z = sum(new.values())
        return {t: p / z for t, p in new.items()}


# =====================================================================================
# 5. ThreatMap - when can a lethal ghost reach each tile?
# =====================================================================================

@dataclass
class EnemyInfo:
    index: int
    belief: Dict[Tile, float]
    is_pacman: bool
    scared_timer: int
    carrying: int
    visible: bool

    @property
    def best_guess(self) -> Tile:
        return most_likely(self.belief)


class ThreatMap:
    """arrival[tile] = fewest enemy moves until an enemy able to kill a pacman stands on it.

    Built once per turn and read in O(1) by the scorers, cost model, safety check and fallback.
    A scared ghost only becomes lethal when its timer runs out: arrival = max(distance, timer).
    """

    def __init__(self, arrival: Dict[Tile, int]):
        self.arrival = arrival

    @classmethod
    def from_enemies(cls, enemies: List[EnemyInfo], map_info: MapInfo, mass: float,
                     ignore_scared: bool = False) -> "ThreatMap":
        arrival: Dict[Tile, int] = {}
        for enemy in enemies:
            wait = 0 if ignore_scared else enemy.scared_timer
            for t, d in bfs_distances(top_tiles(enemy.belief, mass), map_info.neighbors).items():
                a = max(d, wait)
                if a < arrival.get(t, INF):
                    arrival[t] = a
        return cls(arrival)

    def at(self, tile: Tile) -> int:
        return self.arrival.get(tile, INF)

    def margin(self, tile: Tile, depth: int) -> int:
        """> 0: I (arriving after depth+1 moves) get there first. <= 0: they do."""
        return self.at(tile) - (depth + 1)


# =====================================================================================
# 6. TurnContext - the per-turn packet
# =====================================================================================

@dataclass
class TurnContext:
    config: Config
    index: int
    mate_index: int
    my_start: Tile = None
    # me and my teammate
    my_pos: Tile = None
    mate_pos: Tile = None
    is_pacman: bool = False
    mate_is_pacman: bool = False
    my_scared_timer: int = 0
    mate_scared_timer: int = 0
    food_carrying: int = 0
    # game
    score_diff: int = 0
    moves_remaining: int = 0
    food_set: frozenset = frozenset()          # enemy food we can eat
    capsule_set: frozenset = frozenset()       # enemy capsules we can eat
    our_food_set: frozenset = frozenset()
    food_left_to_eat: int = 0
    our_food_left: int = 0
    # enemies
    enemies: List[EnemyInfo] = field(default_factory=list)
    invaders: List[EnemyInfo] = field(default_factory=list)      # enemy pacmen on our side
    threat: ThreatMap = None
    # derived distances
    dist_to_home: int = 0                      # 0 when already home
    in_dead_end: int = 0
    dist_to_threat: int = INF                  # moves until a lethal ghost can reach me
    dist_to_teammate: int = 0
    dist_to_nearest_invader: float = INF       # belief-weighted
    mate_dist_to_nearest_invader: float = INF
    dist_to_nearest_food: int = INF
    dist_to_nearest_capsule: int = INF
    food_value: Dict[Tile, float] = field(default_factory=dict)


class ContextBuilder:
    """Owns one persistent TurnContext and refreshes it in place each turn.

    Cheap fields are overwritten; anything derived purely from a set (food clusters) is memoised
    and only recomputed when that set changes.
    """

    def __init__(self, index: int, mate_index: int, opponents: List[int], map_info: MapInfo,
                 config: Config, game_state):
        self.map = map_info
        self.opponents = opponents
        self.is_red = map_info.is_red
        self.memo = Memo()
        self.ctx = TurnContext(config=config, index=index, mate_index=mate_index,
                               my_start=as_tile(game_state.get_initial_agent_position(index)))

    def update(self, game_state, tracker: EnemyTracker) -> TurnContext:
        ctx, m = self.ctx, self.map
        me = game_state.get_agent_state(ctx.index)
        mate = game_state.get_agent_state(ctx.mate_index)

        ctx.my_pos, ctx.mate_pos = as_tile(me.get_position()), as_tile(mate.get_position())
        ctx.is_pacman, ctx.mate_is_pacman = me.is_pacman, mate.is_pacman
        ctx.my_scared_timer, ctx.mate_scared_timer = me.scared_timer, mate.scared_timer
        ctx.food_carrying = me.num_carrying

        ctx.score_diff = game_state.get_score() * (1 if self.is_red else -1)
        ctx.moves_remaining = game_state.data.timeleft // game_state.get_num_agents()
        self._update_sets(game_state)

        ctx.enemies = [self._enemy_info(game_state, tracker, e) for e in self.opponents]
        ctx.invaders = [e for e in ctx.enemies if e.is_pacman]
        ctx.threat = ThreatMap.from_enemies(ctx.enemies, m, ctx.config.threat_belief_mass)

        ctx.dist_to_home = 0 if m.is_home(ctx.my_pos) else m.dist_to_home_border.get(ctx.my_pos, INF) + 1
        ctx.in_dead_end = m.dead_end_depth.get(ctx.my_pos, 0)
        ctx.dist_to_threat = ctx.threat.at(ctx.my_pos)
        ctx.dist_to_teammate = m.dist(ctx.my_pos, ctx.mate_pos)
        ctx.dist_to_nearest_invader = self._nearest_invader(ctx.my_pos)
        ctx.mate_dist_to_nearest_invader = self._nearest_invader(ctx.mate_pos)
        ctx.dist_to_nearest_food = min((m.dist(ctx.my_pos, f) for f in ctx.food_set), default=INF)
        ctx.dist_to_nearest_capsule = min((m.dist(ctx.my_pos, c) for c in ctx.capsule_set), default=INF)
        ctx.food_value = update_food_values(ctx, m, self.memo)
        return ctx

    # --- pieces ------------------------------------------------------------------------
    def _update_sets(self, game_state):
        ctx = self.ctx
        if self.is_red:
            food, ours = game_state.get_blue_food(), game_state.get_red_food()
            caps = game_state.get_blue_capsules()
        else:
            food, ours = game_state.get_red_food(), game_state.get_blue_food()
            caps = game_state.get_red_capsules()
        ctx.food_set = frozenset(food.as_list())
        ctx.our_food_set = frozenset(ours.as_list())
        ctx.capsule_set = frozenset(caps)
        ctx.food_left_to_eat, ctx.our_food_left = len(ctx.food_set), len(ctx.our_food_set)

    @staticmethod
    def _enemy_info(game_state, tracker, e) -> EnemyInfo:
        s = game_state.get_agent_state(e)
        return EnemyInfo(index=e, belief=tracker.belief[e], is_pacman=s.is_pacman,
                         scared_timer=s.scared_timer, carrying=s.num_carrying,
                         visible=s.get_position() is not None)

    def _nearest_invader(self, pos) -> float:
        return min((expected_distance(i.belief, pos, self.map.dist) for i in self.ctx.invaders), default=INF)


def update_food_values(ctx: TurnContext, m: MapInfo, memo: Memo) -> Dict[Tile, float]:
    """value = location value x cluster bonus x safety.
    safety compares when a ghost reaches the food's dead-end mouth with when I could be back out."""
    clusters = memo.get("clusters", ctx.food_set, lambda: {
        f: sum(1 for g in ctx.food_set if g != f and m.dist(f, g) <= 3) for f in ctx.food_set})
    values = {}
    for f in ctx.food_set:
        exit_time = m.dist(ctx.my_pos, f) + m.dead_end_depth.get(f, 0)
        safety = sigmoid((ctx.threat.at(m.mouth(f)) - exit_time) / 2.0)
        values[f] = m.base_food_value(f) * (1.0 + 0.15 * min(clusters[f], 4)) * safety
    return values


# =====================================================================================
# 7. Scorers - same signature, same scale, swappable
# =====================================================================================

@dataclass(frozen=True)
class Score:
    urgency: float     # 0 = can wait, 1 = act now
    value: float       # 0 = none, 1 = maximum risk / opportunity

    @property
    def priority(self) -> float:
        return self.value * (0.5 + 0.5 * self.urgency)


def compute_risk(ctx: TurnContext) -> Score:
    """How likely I am to die as a pacman, and how costly it would be."""
    if not ctx.is_pacman:
        return Score(0.0, 0.0)
    cfg, carrying = ctx.config, ctx.food_carrying

    out_of_time = carrying > 0 and ctx.moves_remaining <= ctx.dist_to_home + cfg.home_time_margin
    banking_wins = carrying > 0 and ctx.food_left_to_eat <= MIN_FOOD
    if out_of_time or banking_wins:
        return Score(1.0, 1.0)

    t = ctx.dist_to_threat                                   # already accounts for scared timers
    proximity = clamp(1.0 - (t - 1) / 7.0)                   # 1 when adjacent, 0 at 8+
    cut_off = clamp((ctx.dist_to_home - t + 2) / 6.0)        # the ghost is nearer than home is
    trapped = clamp(ctx.in_dead_end / max(t, 1))
    danger = clamp(0.5 * proximity + 0.3 * cut_off + 0.4 * trapped)

    stake = carrying / (carrying + cfg.carry_half_stake)     # carrying makes me less greedy
    if ctx.score_diff <= 0 < ctx.score_diff + carrying:
        stake = clamp(stake * 1.3)                           # banking would flip the result
    return Score(urgency=proximity, value=clamp(danger * (0.3 + 0.7 * stake)))


def compute_offense_opportunity(ctx: TurnContext) -> Score:
    """Reward potential of pushing forward to eat food or capsules."""
    if ctx.food_left_to_eat <= MIN_FOOD:
        return Score(0.0, 0.0)
    best_food = max(ctx.food_value.values(), default=0.0) / (1.0 + 0.04 * ctx.dist_to_nearest_food)
    ghosts = [e for e in ctx.enemies if not e.is_pacman]
    scared = min((e.scared_timer for e in ghosts), default=SCARED_TIME) / SCARED_TIME
    capsule_first = 1.0 if ctx.dist_to_nearest_capsule < ctx.dist_to_threat else 0.0

    value = clamp(0.6 * clamp(best_food) + 0.4 * scared + 0.2 * capsule_first)
    value /= 1.0 + ctx.food_carrying / (2 * ctx.config.carry_half_stake)   # diminishing returns
    late = clamp(1.0 - ctx.moves_remaining / 300.0)
    if ctx.score_diff + ctx.food_carrying > 0:
        value *= 1.0 - 0.6 * late                            # already winning: cash in late
        urgency = 0.2
    else:
        urgency = late                                       # losing: more urgent as time runs out
    return Score(urgency=urgency, value=value)


def gain_if_eaten(ctx: TurnContext, invader: EnemyInfo, dist: Callable) -> float:
    """Scared-ghost trade: turns of active defense recovered by letting the invader eat me."""
    eat_time = expected_distance(invader.belief, ctx.my_pos, dist)
    return_time = expected_distance(invader.belief, ctx.my_start, dist)
    return ctx.my_scared_timer - (eat_time + return_time)


def make_defense_scorer(map_info: MapInfo) -> Callable[[TurnContext], Score]:
    """Defense needs maze distances, so it is built as a closure over MapInfo."""

    def compute_defense_opportunity(ctx: TurnContext) -> Score:
        if not ctx.invaders:
            crossing = any(min(expected_distance(e.belief, b, map_info.dist) for b in map_info.entry_points) <= 4
                           for e in ctx.enemies)
            return Score(0.3, 0.25) if crossing else Score(0.0, 0.1)   # light patrol value

        invader = min(ctx.invaders, key=lambda i: expected_distance(i.belief, ctx.my_pos, map_info.dist))
        if ctx.my_scared_timer > 0:                          # only worth it if being eaten pays off
            gain = gain_if_eaten(ctx, invader, map_info.dist)
            return Score(1.0, clamp(gain / 10.0)) if gain > 3 else Score(0.0, 0.0)

        stake = clamp((invader.carrying + 1) / 6.0) * (1.0 + 0.5 * clamp(1 - ctx.our_food_left / 20))
        closeness = 1.0 / (1.0 + ctx.dist_to_nearest_invader / 10.0)
        i_am_closer = (ctx.dist_to_nearest_invader <= ctx.mate_dist_to_nearest_invader
                       or ctx.mate_scared_timer > 0)
        value = clamp((0.5 + 0.5 * stake) * closeness * (1.0 if i_am_closer else 0.6))
        if ctx.is_pacman:
            value *= 1.0 / (1.0 + ctx.dist_to_home / 5.0)    # far inside enemy land: let mate handle it
        escape = min(map_info.dist(invader.best_guess, b) for b in map_info.home_border)
        urgency = clamp(stake * (1.0 - escape / 15.0) + 0.3)
        return Score(urgency=urgency, value=value)

    return compute_defense_opportunity


# =====================================================================================
# 8. Arbitration
# =====================================================================================

def mode_priorities(risk: Score, offense: Score, defense: Score) -> Dict[str, float]:
    return {RETREAT: risk.priority,
            OFFENSE: offense.priority * (1.0 - risk.value),
            DEFEND: defense.priority}


def apply_hysteresis(priorities: Dict[str, float], previous_mode: Optional[str],
                     bonus: float) -> Dict[str, float]:
    """Stickiness: a new mode must beat the current one by `bonus` to take over."""
    out = dict(priorities)
    if previous_mode in out:
        out[previous_mode] += bonus
    return out


def coordinate_with_teammate(mine: Dict[str, float], mate: Optional[Dict[str, float]],
                             ctx: TurnContext) -> str:
    """Only one defender, unless two enemies are invading at once."""
    best = max(mine, key=mine.get)
    if best != DEFEND or mate is None or len(ctx.invaders) >= 2:
        return best
    if max(mate, key=mate.get) != DEFEND:
        return best
    i_win = (mine[DEFEND], -ctx.index) > (mate[DEFEND], -ctx.mate_index)
    if i_win:
        return DEFEND
    others = {m: v for m, v in mine.items() if m != DEFEND}
    return max(others, key=others.get)


def select_mode(ctx: TurnContext, previous_mode: Optional[str],
                mate_priorities: Optional[Dict[str, float]],
                scorers: Dict[str, Callable[[TurnContext], Score]]) -> Tuple[str, Dict[str, float]]:
    """Orchestrator: score -> priorities -> hysteresis -> teammate coordination."""
    raw = mode_priorities(scorers["risk"](ctx), scorers["offense"](ctx), scorers["defense"](ctx))
    sticky = apply_hysteresis(raw, previous_mode, ctx.config.hysteresis_bonus)
    mode = coordinate_with_teammate(sticky, mate_priorities, ctx)
    if mode == RETREAT and not ctx.is_pacman:                 # nothing to retreat from at home
        mode = OFFENSE
    return mode, raw


# =====================================================================================
# 9. Objectives - which tiles count as goals for the chosen mode
# =====================================================================================

@dataclass
class Objective:
    mode: str
    targets: List[Tile]
    bonus: Dict[Tile, float] = field(default_factory=dict)   # higher = preferred target
    allow_surrender: bool = False                            # RETREAT: step into the ghost if cornered
    seek_contact: bool = False                               # DEFEND while scared: get eaten on purpose


def get_retreat_targets(ctx: TurnContext, m: MapInfo) -> Objective:
    """Safe border tiles, plus capsules I reach first and that are not in a dead end."""
    margins = {b: ctx.threat.at(b) - m.dist(ctx.my_pos, b) for b in m.home_border}
    safe = [b for b, mg in margins.items() if mg > 1]
    targets, bonus = list(safe or m.home_border), {}
    for c in ctx.capsule_set:
        if m.dist(ctx.my_pos, c) < ctx.threat.at(c) and m.dead_end_depth.get(c, 0) == 0:
            targets.append(c)
            bonus[c] = 0.6 if ctx.dist_to_threat < 5 else 0.2  # a capsule turns the chase around
    p_escape = sigmoid(max(margins.values(), default=0) - 1)
    surrender = not safe and not bonus and surrender_is_better(ctx, p_escape)
    return Objective(RETREAT, targets, bonus, allow_surrender=surrender)


def surrender_is_better(ctx: TurnContext, p_escape: float) -> bool:
    """Dying teleports me home and drops my food where we can re-eat part of it."""
    cfg, c = ctx.config, ctx.food_carrying
    if c > cfg.max_surrender_carry:
        return False
    v_flee = p_escape * c - (1 - p_escape) * c * (1 - cfg.refood_fraction)
    v_surrender = -c * (1 - cfg.refood_fraction) + ctx.dist_to_home * cfg.points_per_move
    return v_surrender > v_flee


def get_offense_targets(ctx: TurnContext, m: MapInfo) -> Objective:
    """Best-valued food (skipping dead ends a ghost can close), plus capsules when chased."""
    candidates = [f for f in ctx.food_set
                  if m.dead_end_depth.get(f, 0) <= ctx.threat.at(m.mouth(f)) / 2]
    best = sorted(candidates, key=lambda f: -ctx.food_value[f])[:ctx.config.max_offense_targets]
    bonus = {f: ctx.food_value[f] for f in best}
    if ctx.dist_to_threat < 8:
        for c in ctx.capsule_set:
            bonus[c] = max(bonus.values(), default=0.5)
    if not bonus:                                            # nothing safe left: bank what we have
        return Objective(OFFENSE, list(m.home_border))
    return Objective(OFFENSE, list(bonus), bonus)


def get_defense_targets(ctx: TurnContext, m: MapInfo) -> Objective:
    """Chase or cut off the nearest invader; patrol entry points when there is none."""
    if not ctx.invaders:
        ghosts = [e for e in ctx.enemies if not e.is_pacman] or ctx.enemies
        guard = min(m.entry_points, key=lambda b: min(expected_distance(e.belief, b, m.dist) for e in ghosts))
        return Objective(DEFEND, [guard])

    invader = min(ctx.invaders, key=lambda i: expected_distance(i.belief, ctx.my_pos, m.dist))
    if ctx.my_scared_timer > 0:                              # go and get eaten
        return Objective(DEFEND, top_tiles(invader.belief, 0.8), seek_contact=True)

    guess = invader.best_guess
    if invader.belief[guess] < 0.5:                          # uncertain: block the likeliest exits
        exits = sorted(m.entry_points, key=lambda b: expected_distance(invader.belief, b, m.dist))
        return Objective(DEFEND, exits[:2])
    escape = min(m.home_border, key=lambda b: m.dist(guess, b))
    chase = m.dist(ctx.my_pos, guess) <= m.dist(guess, escape)
    return Objective(DEFEND, [guess] if chase else [escape])


def resolve_objective(mode: str, ctx: TurnContext, m: MapInfo) -> Objective:
    resolver = {OFFENSE: get_offense_targets, DEFEND: get_defense_targets, RETREAT: get_retreat_targets}
    return resolver[mode](ctx, m)


# =====================================================================================
# 10. Executor - one search engine, mode-specific costs
# =====================================================================================

@dataclass
class CostModel:
    step: Callable[[Tile, Tile, int], float]   # (pos, next_pos, depth) -> cost
    min_step: float                            # lower bound on any step cost (keeps A* admissible)


DEBUG_COLORS = {OFFENSE: (0.2, 0.9, 0.2), RETREAT: (0.95, 0.85, 0.1), DEFEND: (0.9, 0.2, 0.2)}


class Executor:
    """Turns an Objective into an action: cost model -> A* -> safety check -> fallback."""

    def __init__(self, map_info: MapInfo, config: Config, draw: Optional[Callable] = None):
        self.map = map_info
        self.cfg = config
        self.draw = draw

    # --- public entry point -------------------------------------------------------------
    def execute(self, ctx: TurnContext, objective: Objective, legal: List[str]) -> str:
        model = self.build_cost_model(ctx, objective)
        goal_dist = self.build_goal_distance(objective.targets)
        actions, path = self.search_action_sequence(ctx.my_pos, objective, model, goal_dist)

        if actions:
            action = actions[0]
        elif ctx.my_pos in objective.targets:
            action = Directions.STOP                          # already on the goal (e.g. guarding)
        else:
            action = None
        if action is None or not self.is_action_safe(action, ctx, objective, legal):
            action = self.select_emergency_fallback(ctx, objective, legal)

        if self.cfg.debug_draw:
            self.render_debug_plan(path, objective.mode)
        return action

    # --- cost and heuristic -------------------------------------------------------------
    def build_cost_model(self, ctx: TurnContext, objective: Objective) -> CostModel:
        m, cfg, threat = self.map, self.cfg, ctx.threat
        pickups = ctx.food_set | ctx.capsule_set
        stakes = 1 + ctx.food_carrying

        def evasive(pos, nxt, k):
            """Enemy ghosts only threaten me on their side, where I am a pacman."""
            cost = 1.0
            if not m.is_home(nxt):
                margin = threat.margin(nxt, k)
                if margin <= 0:
                    cost += cfg.lethal_cost * stakes
                elif margin == 1:
                    cost += cfg.near_cost * stakes
                depth = m.dead_end_depth.get(nxt, 0)
                if depth and threat.at(m.mouth(nxt)) <= (k + 1) + depth:   # they close the exit first
                    cost += cfg.trap_cost * stakes
            if nxt in pickups:
                cost -= cfg.pickup_eps
            return cost

        if objective.mode != DEFEND or ctx.is_pacman:         # a defender still on enemy land evades too
            return CostModel(evasive, 1.0 - cfg.pickup_eps)

        avoid = None
        if ctx.my_scared_timer > 0 and not objective.seek_contact:
            avoid = ThreatMap.from_enemies(ctx.invaders, m, cfg.threat_belief_mass, ignore_scared=True)

        def guard(pos, nxt, k):
            cost = 1.0
            if not m.is_home(nxt):
                cost += cfg.border_cost                       # don't turn into a pacman while chasing
            if avoid is not None and avoid.margin(nxt, k) <= 0:
                cost += cfg.near_cost                         # scared and not trading: keep away
            return cost

        return CostModel(guard, 1.0)

    def build_goal_distance(self, targets: List[Tile]) -> Dict[Tile, int]:
        """Exact static maze distance to the nearest target, for an O(1) heuristic."""
        return bfs_distances([t for t in targets if t in self.map.neighbors], self.map.neighbors)

    # --- search ----------------------------------------------------------------------------
    def search_action_sequence(self, start: Tile, objective: Objective, model: CostModel,
                               goal_dist: Dict[Tile, int]) -> Tuple[List[str], List[Tile]]:
        """Multi-goal A*. Each target links to a virtual sink with cost (max_bonus - bonus) * scale,
        so better targets are preferred without breaking admissibility.
        The closed set is keyed on the tile only; the depth k travels along each path."""
        targets = set(objective.targets)
        if not targets or start not in goal_dist:
            return [], [start]
        max_bonus = max(objective.bonus.values(), default=0.0)

        def sink_cost(t):
            return (max_bonus - objective.bonus.get(t, 0.0)) * self.cfg.target_bonus_scale

        def h(p):
            return model.min_step * goal_dist.get(p, INF)

        tie = itertools.count()
        frontier = [(h(start), next(tie), 0.0, 0, start, False)]   # f, tie, g, depth, tile, is_sink
        parent: Dict[Tile, Tuple[Optional[Tile], Optional[str]]] = {start: (None, None)}
        best_g = {start: 0.0}
        closed = set()
        closest = start
        deadline = time.time() + self.cfg.time_budget

        while frontier:
            _, _, g, k, pos, is_sink = heapq.heappop(frontier)
            if is_sink:
                return self._reconstruct(parent, pos)
            if pos in closed:
                continue
            closed.add(pos)
            if (h(pos), best_g[pos]) < (h(closest), best_g[closest]):
                closest = pos
            if len(closed) >= self.cfg.max_expansions or time.time() > deadline:
                break
            if pos in targets:
                heapq.heappush(frontier, (g + sink_cost(pos), next(tie), g, k, pos, True))
            for action, nxt in self.map.moves[pos]:
                if nxt in closed:
                    continue
                g2 = g + model.step(pos, nxt, k)
                if g2 < best_g.get(nxt, float("inf")):
                    best_g[nxt] = g2
                    parent[nxt] = (pos, action)
                    heapq.heappush(frontier, (g2 + h(nxt), next(tie), g2, k + 1, nxt, False))
        return self._reconstruct(parent, closest)                  # budget hit: get as close as we can

    @staticmethod
    def _reconstruct(parent, tile) -> Tuple[List[str], List[Tile]]:
        actions, path = [], [tile]
        while parent[tile][0] is not None:
            tile, action = parent[tile]
            actions.append(action)
            path.append(tile)
        return actions[::-1], path[::-1]

    # --- safety --------------------------------------------------------------------------
    def is_action_safe(self, action: str, ctx: TurnContext, objective: Objective, legal: List[str]) -> bool:
        """Two-ply check: the ghost can't land on my tile next move, and I keep a way out after."""
        if action not in legal:
            return False
        nxt = self.map.step(ctx.my_pos, action)
        if self.map.is_home(nxt) or objective.seek_contact:
            return True
        threat = ctx.threat
        if threat.at(nxt) <= 1:
            return False
        return any(self.map.is_home(n) or threat.at(n) > 2 for n in [nxt] + self.map.neighbors[nxt])

    def select_emergency_fallback(self, ctx: TurnContext, objective: Objective, legal: List[str]) -> str:
        """1-step survival score over all legal actions (Stop included)."""
        m, threat = self.map, ctx.threat

        def score(action):
            nxt = m.step(ctx.my_pos, action)
            if objective.allow_surrender:
                return -threat.at(nxt)                        # cornered with little food: get it over with
            s = 10 * min(threat.at(nxt), 20) - 5 * m.dead_end_depth.get(nxt, 0)
            s += 100 if m.is_home(nxt) else 0
            s += 80 if nxt in ctx.capsule_set else 0
            s -= 1 if action == Directions.STOP else 0
            return s

        return max(legal, key=score)

    # --- debug ---------------------------------------------------------------------------
    def render_debug_plan(self, path: List[Tile], mode: str):
        if self.draw and len(path) > 1:
            self.draw(path[1:], DEBUG_COLORS[mode], clear=True)


# =====================================================================================
# 11. Agent and team
# =====================================================================================

class TeamState:
    """Shared by both agents: map data, enemy tracker and each agent's latest priorities."""

    def __init__(self):
        self.map_info: Optional[MapInfo] = None
        self.tracker: Optional[EnemyTracker] = None
        self.priorities: Dict[int, Dict[str, float]] = {}
        self._registrations = 0

    def setup(self, game_state, agent):
        if self._registrations % 2 == 0:                      # first agent of a new game rebuilds
            self.map_info = MapInfo(game_state, agent.red, agent.distancer)
            self.tracker = EnemyTracker(self.map_info, game_state, agent.get_opponents(game_state))
            self.priorities = {}
        self._registrations += 1


class EvaluatorExecutorAgent(CaptureAgent):
    """Evaluator (mode + objective) followed by Executor (action), every turn."""

    def __init__(self, index, team_state: TeamState, config: Optional[Config] = None,
                 scorers: Optional[Dict[str, Callable]] = None, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.team_state = team_state
        self.config = config or Config()
        self.custom_scorers = scorers or {}
        self.previous_mode: Optional[str] = None

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.team_state.setup(game_state, self)
        m = self.team_state.map_info
        self.mate_index = [i for i in self.get_team(game_state) if i != self.index][0]
        self.builder = ContextBuilder(self.index, self.mate_index, self.get_opponents(game_state),
                                      m, self.config, game_state)
        self.executor = Executor(m, self.config, draw=self.debug_draw)
        self.scorers = {"risk": compute_risk,
                        "offense": compute_offense_opportunity,
                        "defense": make_defense_scorer(m),
                        **self.custom_scorers}
        self.previous_mode = None

    def choose_action(self, game_state):
        legal = game_state.get_legal_actions(self.index)
        try:
            return self._decide(game_state, legal)
        except Exception:
            if self.config.raise_errors:
                raise
            return random.choice(legal)                       # never crash in a contest game

    def _decide(self, game_state, legal):
        ts = self.team_state
        defended = set(self.get_food_you_are_defending(game_state).as_list())
        defended |= set(self.get_capsules_you_are_defending(game_state))
        ts.tracker.update(game_state, self.index, self.get_team(game_state), defended)

        ctx = self.builder.update(game_state, ts.tracker)
        mode, priorities = select_mode(ctx, self.previous_mode, ts.priorities.get(self.mate_index), self.scorers)
        ts.priorities[self.index] = priorities
        self.previous_mode = mode

        objective = resolve_objective(mode, ctx, ts.map_info)
        return self.executor.execute(ctx, objective, legal)


def create_team(first_index, second_index, is_red, first='EvaluatorExecutorAgent',
                second='EvaluatorExecutorAgent', num_training=0):
    team_state = TeamState()
    return [EvaluatorExecutorAgent(first_index, team_state), EvaluatorExecutorAgent(second_index, team_state)]
