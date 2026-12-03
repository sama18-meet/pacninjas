# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import heapq
import random
from collections import deque

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


SIGHT_RANGE = 5     # enemies within this Manhattan distance of us are visible
SONAR_NOISE = 6     # noisy distance readings are off by at most this much

MOVES = {
    Directions.NORTH: (0, 1),
    Directions.SOUTH: (0, -1),
    Directions.EAST: (1, 0),
    Directions.WEST: (-1, 0),
}


def to_cell(pos):
    """Round a (possibly half-step) position to a grid cell."""
    p = nearest_point(pos)
    return int(p[0]), int(p[1])


#################
# Team creation #
#################

class SharedInfo:
    """Things both of our agents share. For now: one enemy tracker, so both
    agents see the same (and better) picture of where the enemies are."""

    def __init__(self):
        self.tracker = None
        self.agents_ready = 0


def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --red_opts and --blue_opts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    shared = SharedInfo()
    return [eval(first)(first_index, shared), eval(second)(second_index, shared)]


##################
# Enemy tracking #
##################

class EnemyTracker:
    """Where could each enemy be? One probability map {cell: probability}
    per enemy, shared by both of our agents.

    Every time one of our agents moves, exactly one enemy has moved since the
    last update (turns go red, blue, red, blue). So each update:
      1. spreads the belief of the enemy that just moved by one step,
      2. pins an enemy exactly when we can see it, or when our food or
         capsule just disappeared (the enemy that just moved ate it),
      3. sends an enemy back to its start when it was clearly eaten,
      4. keeps only the cells that agree with what we know: the right side
         of the map (is_pacman), out of our sight, and the noisy distance.
    """

    def __init__(self, agent, game_state):
        walls = game_state.get_walls()
        self.red = agent.red
        self.mid_x = walls.width // 2
        self.cells = walls.as_list(False)
        self.neighbors = {}
        for (x, y) in self.cells:
            nbrs = [(x, y)]                                  # staying still is a move too
            for dx, dy in MOVES.values():
                if not walls[x + dx][y + dy]:
                    nbrs.append((x + dx, y + dy))
            self.neighbors[(x, y)] = nbrs

        self.opponents = agent.get_opponents(game_state)
        self.start = {i: to_cell(game_state.get_initial_agent_position(i)) for i in self.opponents}
        self.beliefs = {i: {self.start[i]: 1.0} for i in self.opponents}
        self.prev = {i: self.snapshot(game_state.get_agent_state(i)) for i in self.opponents}
        self.prev_food = self.defended_items(agent, game_state)

    # ---------------------------------------------------------------- update

    def update(self, agent, game_state):
        my_pos = to_cell(game_state.get_agent_position(agent.index))
        team_pos = [to_cell(game_state.get_agent_position(t)) for t in agent.get_team(game_state)]
        noisy = game_state.get_agent_distances()
        just_moved = (agent.index - 1) % game_state.get_num_agents()
        food_now = self.defended_items(agent, game_state)
        eaten = self.prev_food - food_now

        for i in self.opponents:
            st = game_state.get_agent_state(i)
            belief = self.beliefs[i]
            if i == just_moved:
                belief = self.elapse(belief)

            pos = st.get_position()
            if pos is not None:                                  # we can see it
                belief = {to_cell(pos): 1.0}
            elif i == just_moved and eaten:                      # it just ate our food
                belief = {next(iter(eaten)): 1.0}
            else:
                belief = self.check_respawn(i, belief, st)
                belief = self.observe(belief, st.is_pacman, my_pos, team_pos, noisy[i])

            self.beliefs[i] = belief
            self.prev[i] = self.snapshot(st)
        self.prev_food = food_now

    def check_respawn(self, i, belief, st):
        """Was this enemy eaten since the last update? Then it is back at its start."""
        prev = self.prev[i]
        if prev['is_pacman'] and not st.is_pacman:              # left our side
            if st.num_returned > prev['num_returned']:
                return belief                                    # went home and banked food
            if prev['num_carrying'] > 0:
                return {self.start[i]: 1.0}                      # lost its food: it was eaten
            mixed = {c: p * 0.5 for c, p in belief.items()}      # carried nothing: can't tell
            mixed[self.start[i]] = mixed.get(self.start[i], 0.0) + 0.5
            return mixed
        if prev['scared_timer'] > 1 and st.scared_timer == 0:   # timer reset early: we ate it
            return {self.start[i]: 1.0}
        return belief

    def elapse(self, belief):
        """The enemy moved once: spread every cell evenly over its neighbours."""
        new = {}
        for c, p in belief.items():
            nbrs = self.neighbors[c]
            for n in nbrs:
                new[n] = new.get(n, 0.0) + p / len(nbrs)
        return new

    def observe(self, belief, is_pacman, my_pos, team_pos, noisy_dist):
        def possible(c):
            return (self.is_home(c) == is_pacman
                    and all(util.manhattan_distance(c, t) > SIGHT_RANGE for t in team_pos)
                    and abs(util.manhattan_distance(c, my_pos) - noisy_dist) <= SONAR_NOISE)

        new = {c: p for c, p in belief.items() if possible(c)}
        if not new:                                              # lost track: start over
            new = {c: 1.0 for c in self.cells if possible(c)}
        if not new:
            new = {c: 1.0 for c in self.cells if self.is_home(c) == is_pacman}
        total = sum(new.values())
        return {c: p / total for c, p in new.items()}

    # --------------------------------------------------------------- queries

    def estimate(self, i):
        """The single most likely cell of enemy i."""
        belief = self.beliefs[i]
        return max(belief, key=belief.get)

    def likely_cells(self, i, mass):
        """The fewest most-likely cells that together hold `mass` probability."""
        cells, total = [], 0.0
        for c, p in sorted(self.beliefs[i].items(), key=lambda kv: -kv[1]):
            cells.append(c)
            total += p
            if total >= mass:
                break
        return cells

    # --------------------------------------------------------------- helpers

    def is_home(self, c):
        """True if cell c is on OUR side of the map."""
        return c[0] < self.mid_x if self.red else c[0] >= self.mid_x

    @staticmethod
    def defended_items(agent, game_state):
        return (set(agent.get_food_you_are_defending(game_state).as_list())
                | set(agent.get_capsules_you_are_defending(game_state)))

    @staticmethod
    def snapshot(st):
        return {'is_pacman': st.is_pacman, 'num_carrying': st.num_carrying,
                'num_returned': st.num_returned, 'scared_timer': st.scared_timer}


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):
    """
    A base class for reflex agents that choose score-maximizing actions
    """

    def __init__(self, index, shared=None, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.shared = shared or SharedInfo()

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)
        # The first of our two agents to start a game builds the shared tracker.
        if self.shared.agents_ready % 2 == 0:
            self.shared.tracker = EnemyTracker(self, game_state)
        self.shared.agents_ready += 1

    @property
    def tracker(self):
        return self.shared.tracker

    def choose_action(self, game_state):
        """
        Picks among the actions with the highest Q(s,a).
        """
        actions = game_state.get_legal_actions(self.index)
        values = [self.evaluate(game_state, a) for a in actions]

        max_value = max(values)
        best_actions = [a for a, v in zip(actions, values) if v == max_value]

        food_left = len(self.get_food(game_state).as_list())

        if food_left <= 2:
            best_dist = 9999
            best_action = None
            for action in actions:
                successor = self.get_successor(game_state, action)
                pos2 = successor.get_agent_position(self.index)
                dist = self.get_maze_distance(self.start, pos2)
                if dist < best_dist:
                    best_action = action
                    best_dist = dist
            return best_action

        return random.choice(best_actions)

    def get_successor(self, game_state, action):
        """
        Finds the next successor which is a grid position (location tuple).
        """
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            # Only half a grid position was covered
            return successor.generate_successor(self.index, action)
        else:
            return successor

    def evaluate(self, game_state, action):
        """
        Computes a linear combination of features and feature weights
        """
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_features(self, game_state, action):
        """
        Returns a counter of features for the state
        """
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        features['successor_score'] = self.get_score(successor)
        return features

    def get_weights(self, game_state, action):
        """
        Normally, weights do not depend on the game state.  They can be either
        a counter or a dictionary.
        """
        return {'successor_score': 1.0}


class OffensiveReflexAgent(ReflexCaptureAgent):
    """Food collector. Every turn it:
      1. reads where the ghosts probably are (shared tracker),
      2. decides between collecting, going home (sticky until deposit) and,
         late in a game we are winning, defending,
      3. picks one target (food, or capsule), committed to,
      4. takes the first step of the cheapest route that avoids ghosts.

    Safety is the escape margin: for a cell, how many moves we are ahead of
    the fastest ghost to our best exit. Exits are the entry cells into our
    side, plus capsules. Food is acceptable only if the margin stays at least
    MIN_MARGIN once we stand on it, so a ghost near food is fine, but a ghost
    that stands between us and home is not."""

    INF = 9999
    MIN_MARGIN = 1        # food/capsule is acceptable if we reach an exit this many moves ahead
    TURN_HOME_MARGIN = 0  # carrying and margin at or below this: a ghost is cutting us off
    LOAD_MIN = 10         # carry this much (or a fifth of the starting food, if more): go home
    TRIP_PATIENCE = 8     # go home when the next food is this much farther than home, minus our load
    TIME_MARGIN = 6       # moves kept spare when racing home before the game ends
    LATE_GAME = 60        # moves left from which we defend a lead instead of attacking
    SWITCH_SLACK = 1      # keep the current target unless another is this many moves closer
    NEAR_STEPS = 2        # route cells this close to an active ghost cost extra
    NEAR_COST = 10
    GHOST_BELIEF_MASS = 0.9  # a hidden ghost is "somewhere in" the cells holding this much probability
    SURE_CELLS = 4        # a hidden ghost whose belief fits in this many cells counts as located
    BLOCK_TURNS = 15      # a pair of cells we bounced between is avoided this long
    BLOCK_COST = 30
    RISK_TURNS = 6        # after a detected loop, ignore the no-ghost-adjacent rule this long
    VISIT_COST = 0.5      # extra route cost per recent visit (breaks loops)
    HUNT_STEPS = 5        # on our side, chase an invader this close (e.g. right after respawning)
    MEMORY = 20           # recent positions remembered

    # ------------------------------------------------------------ setup

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        walls = game_state.get_walls()
        self.walls = walls
        mid = walls.width // 2
        self.home_x = mid - 1 if self.red else mid
        self.home_border = [(self.home_x, y) for y in range(walls.height)
                            if not walls[self.home_x][y]]
        self.home_set = set(self.home_border)
        entries = [self.enemy_side_of(b) for b in self.home_border]
        self.entries = [e for e in entries if not walls[e[0]][e[1]]]
        # Our walking distance from every enemy-side cell to each entry (static)
        self.entry_maps = {e: self.enemy_bfs([e]) for e in self.entries}
        self.capsule_maps = {}                       # filled on first use; capsules never move
        self.start_food = len(self.get_food(game_state).as_list())
        self.load_limit = max(self.LOAD_MIN, self.start_food // 5)
        self.mode = 'collect'
        self.target = None
        self.history = []
        self.visits = {}
        self.blocked = {}
        self.turn = 0
        self.risky_until = 0
        self.invaders = []
        self.forbid = set()
        self.near = set()

    def is_home(self, c):
        return c[0] <= self.home_x if self.red else c[0] >= self.home_x

    def enemy_side_of(self, b):
        return (b[0] + 1, b[1]) if self.red else (b[0] - 1, b[1])

    def neighbours(self, c):
        x, y = c
        return [(x + dx, y + dy) for dx, dy in MOVES.values()
                if not self.walls[x + dx][y + dy]]

    def enemy_bfs(self, starts):
        """Steps from the nearest start cell, walking only on the enemy side
        (ghosts cannot step onto our side). Start cells are always included."""
        dist = {c: 0 for c in starts}
        queue = deque(starts)
        while queue:
            c = queue.popleft()
            for n in self.neighbours(c):
                if n not in dist and not self.is_home(n):
                    dist[n] = dist[c] + 1
                    queue.append(n)
        return dist

    def capsule_map(self, capsule):
        if capsule not in self.capsule_maps:
            self.capsule_maps[capsule] = self.enemy_bfs([capsule])
        return self.capsule_maps[capsule]

    # ------------------------------------------------------ enemy threats

    def threats_now(self, game_state):
        """Ghosts that can cut us off, as dicts with their reach map (steps to
        every enemy-side cell). Hidden ghosts are never forgotten: we use the
        cells where the shared tracker says they probably are. Also collects
        visible invaders on our side."""
        out = []
        self.invaders = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            visible = st.get_position() is not None
            if st.is_pacman:
                if not visible:
                    continue
                c = to_cell(st.get_position())
                if c in self.home_set:
                    # An invader on our border can step back and become a ghost
                    out.append({'cells': {c}, 'visible': True, 'sure': True, 'scared': 0,
                                'pacman': True, 'reach': self.enemy_bfs([c])})
                else:
                    self.invaders.append(c)
                continue
            cells = self.tracker.likely_cells(i, self.GHOST_BELIEF_MASS)
            out.append({'cells': set(cells), 'visible': visible,
                        'sure': visible or len(cells) <= self.SURE_CELLS,
                        'scared': st.scared_timer, 'pacman': False,
                        'reach': self.enemy_bfs(cells)})
        return out

    # ------------------------------------------------------- safety model

    def arrive(self, c, threats):
        """Earliest move at which a ghost can be dangerous on cell c: it must
        walk there AND its scared timer must have run out."""
        return min([max(t['reach'].get(c, self.INF), t['scared']) for t in threats]
                   or [self.INF])

    def exit_list(self, capsules, threats):
        """(our distance map, ghost arrival time) for every exit."""
        exits = [(m, self.arrive(e, threats)) for e, m in self.entry_maps.items()]
        exits += [(self.capsule_map(c), self.arrive(c, threats)) for c in capsules]
        return exits

    def margin(self, c, exits):
        """How many moves we are ahead of the ghosts at the best exit. Positive
        means we can still get out first. Our side is always safe."""
        if self.is_home(c):
            return self.INF
        best = -self.INF
        for dist_map, ghost_time in exits:
            d = dist_map.get(c)
            if d is not None and ghost_time - d > best:
                best = ghost_time - d
        return best

    def hazards(self, threats):
        """forbid: cells we may never step on (next to a visible, active ghost).
        near: enemy-side cells close to an active ghost we have located
        (a ghost spread over many possible cells would make everything 'near')."""
        forbid, near = set(), set()
        for t in threats:
            if t['scared'] > 0:
                continue                             # scared ghosts can't eat us
            if t['sure']:
                near.update(c for c, d in t['reach'].items() if d <= self.NEAR_STEPS)
            if t['visible']:
                for g in t['cells']:
                    forbid.add(g)
                    forbid.update(self.neighbours(g))
        return forbid, near

    # ---------------------------------------------------------- routing

    def step_cost(self, c):
        cost = 1 + self.VISIT_COST * self.visits.get(c, 0)
        if c in self.near:
            cost += self.NEAR_COST
        if self.blocked.get(c, 0) > self.turn:
            cost += self.BLOCK_COST
        return cost

    def route_tree(self, game_state, pos, strict=True):
        """Cheapest routes from pos to every reachable cell (Dijkstra).
        strict=False ignores the never-next-to-a-ghost rule (last resort).
        Returns cell -> (cost, first action, parent, steps)."""
        forbid = self.forbid if strict else set()
        tree = {}
        heap = []
        counter = 0
        actions = [a for a in game_state.get_legal_actions(self.index)
                   if a != Directions.STOP]
        random.shuffle(actions)                      # random tie-breaking
        for a in actions:
            dx, dy = MOVES[a]
            c = (pos[0] + dx, pos[1] + dy)
            if c in forbid:
                continue
            counter += 1
            heapq.heappush(heap, (self.step_cost(c), counter, 1, c, a, pos))
        done = {pos}
        while heap:
            cost, _, steps, c, first, parent = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            tree[c] = (cost, first, parent, steps)
            for n in self.neighbours(c):
                if n in done or n in forbid:
                    continue
                counter += 1
                heapq.heappush(heap, (cost + self.step_cost(n), counter,
                                      steps + 1, n, first, c))
        return tree

    def first_step(self, tree, goals):
        cands = [g for g in goals if g in tree]
        if not cands:
            return None
        return tree[min(cands, key=lambda g: tree[g][0])][1]

    def pick_target(self, cands, tree):
        """Keep the current target unless another is clearly closer."""
        best = min(cands, key=lambda c: tree[c][0])
        if self.target in cands and tree[self.target][0] <= tree[best][0] + self.SWITCH_SLACK:
            return self.target
        return best

    def eat_scared(self, me, threats, tree):
        """A scared ghost right next to us is free points: step into it."""
        if not me.is_pacman:
            return None
        for t in threats:
            if t['visible'] and not t['pacman'] and t['scared'] > 0:
                g = next(iter(t['cells']))
                if g in tree and tree[g][3] == 1:
                    return tree[g][1]
        return None

    def hunt(self, me, tree):
        """On our side and not scared: chase a close invader, unless it stands
        on our border (it would just step back over)."""
        if me.is_pacman or me.scared_timer > 0:
            return None
        close = [c for c in self.invaders if c in tree and tree[c][3] <= self.HUNT_STEPS]
        if not close:
            return None
        return tree[min(close, key=lambda c: tree[c][3])][1]

    def should_defend(self, game_state, moves_left):
        """Late in a game we are winning, a goal at home is worth more than food."""
        return self.get_score(game_state) > 0 and moves_left <= self.LATE_GAME

    def defend_step(self, game_state, tree):
        """Go after an invader (seen or estimated). If there is none, walk between
        the two border cells closest to where the enemies are."""
        targets = list(self.invaders)
        if not targets:
            targets = [self.tracker.estimate(i) for i in self.get_opponents(game_state)
                       if game_state.get_agent_state(i).is_pacman]
        if not targets:
            enemies = [self.tracker.estimate(i) for i in self.get_opponents(game_state)]
            targets = sorted(self.home_border,
                             key=lambda b: min(self.get_maze_distance(b, e) for e in enemies))[:2]
        return self.first_step(tree, targets)

    def flee(self, game_state, pos, threats):
        """Last resort: the legal move that keeps the most distance from ghosts."""
        best, best_score = Directions.STOP, -self.INF
        for a in game_state.get_legal_actions(self.index):
            if a == Directions.STOP:
                continue
            dx, dy = MOVES[a]
            c = (pos[0] + dx, pos[1] + dy)
            score = min([t['reach'].get(c, self.INF) for t in threats
                         if t['scared'] == 0] or [self.INF])
            if c in self.forbid:
                score -= 1000
            if score > best_score:
                best, best_score = a, score
        return best

    def update_loop(self, pos):
        """Remember recent cells (route cost) and break two-cell bounces."""
        self.history.append(pos)
        self.history = self.history[-self.MEMORY:]
        self.visits = {}
        for c in self.history:
            self.visits[c] = self.visits.get(c, 0) + 1
        last = self.history[-4:]
        if (len(last) == 4 and last[0] == last[2] and last[1] == last[3]
                and last[0] != last[1]):
            for c in (last[0], last[1]):
                self.blocked[c] = self.turn + self.BLOCK_TURNS
            # A ghost shadowing us makes the safe routes flip every turn. Push
            # through for a few turns instead (a lost pellet beats a standoff).
            self.risky_until = self.turn + self.RISK_TURNS
            self.target = None

    # --------------------------------------------------------- decision

    def choose_action(self, game_state):
        try:
            return self.decide(game_state)
        except Exception:                            # never crash in the contest
            legal = game_state.get_legal_actions(self.index)
            moving = [a for a in legal if a != Directions.STOP]
            return random.choice(moving or legal)

    def decide(self, game_state):
        self.turn += 1
        me = game_state.get_agent_state(self.index)
        pos = to_cell(me.get_position())
        carrying = me.num_carrying
        food = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)

        self.tracker.update(self, game_state)
        self.update_loop(pos)
        threats = self.threats_now(game_state)
        self.forbid, self.near = self.hazards(threats)
        exits = self.exit_list(capsules, threats)
        tree = self.route_tree(game_state, pos, strict=self.turn > self.risky_until)
        goals = self.home_border + capsules + food
        if not any(g in tree for g in goals):
            # Boxed in by ghosts: accept some risk rather than oscillate
            tree = self.route_tree(game_state, pos, strict=False)

        home_cost = min([tree[h][0] for h in self.home_border if h in tree] or [self.INF])
        reachable_food = [f for f in food if f in tree]
        food_ok = [f for f in reachable_food if self.margin(f, exits) >= self.MIN_MARGIN]
        food_cost = min([tree[f][0] for f in food_ok] or [self.INF])
        moves_left = game_state.data.timeleft // 4

        # Enemy state is readable even when its position is hidden: how much
        # food it holds (num_carrying) is food it will still bank. If our lead
        # is bigger than everything the enemy can still score, the result is
        # decided, so food we carry is not worth risking.
        enemy_carry = sum(game_state.get_agent_state(i).num_carrying
                          for i in self.get_opponents(game_state))
        enemy_max_gain = len(self.get_food_you_are_defending(game_state).as_list()) + enemy_carry
        decided = self.get_score(game_state) > enemy_max_gain

        # ---- Mode: collect, return (sticky until the food is deposited) or defend
        if carrying == 0:
            self.mode = 'defend' if self.should_defend(game_state, moves_left) else 'collect'
        elif decided:
            self.mode = 'return'
        elif self.mode != 'return':
            if (self.margin(pos, exits) <= self.TURN_HOME_MARGIN   # a ghost is cutting us off
                    or carrying >= self.load_limit                 # big load: bank it
                    or not food_ok                                 # nothing safe left
                    or food_cost - home_cost > self.TRIP_PATIENCE - carrying  # food far for our load
                    or home_cost + self.TIME_MARGIN >= moves_left  # time running out
                    or len(food) <= 2                              # game almost won
                    or any(0 < t['scared'] <= home_cost + 3 for t in threats)):
                self.mode = 'return'
        if not food and self.mode == 'collect':
            self.mode = 'return'

        # ---- Action
        action = None
        if self.mode == 'defend':
            action = self.defend_step(game_state, tree)
        elif self.mode == 'return':
            action = self.first_step(tree, self.home_border) or self.first_step(tree, capsules)
        else:
            action = self.eat_scared(me, threats, tree) or self.hunt(me, tree)
            if action is None:
                caps = [c for c in capsules
                        if c in tree and self.margin(c, exits) >= self.MIN_MARGIN]
                cands = food_ok + caps
                if cands:
                    self.target = self.pick_target(cands, tree)
                    action = tree[self.target][1]
                elif reachable_food:
                    # No safe food anywhere: take the least risky food
                    best = max(reachable_food,
                               key=lambda f: (self.margin(f, exits), -tree[f][0]))
                    action = tree[best][1]
                else:
                    action = self.first_step(tree, self.home_border)
        if action is None:
            action = self.flee(game_state, pos, threats)
        return action


class DefensiveReflexAgent(ReflexCaptureAgent):
    """
    Upgraded defender ("Vibes Defense").

    Strategy pillars (MECE):
      1. KNOW  - read every opponent's position from the shared tracker (an
                 exact belief grid fed by everything the game leaks: is_pacman,
                 num_carrying, num_returned, eaten food and capsules, sight
                 range and noisy sonar distances).
      2. DECIDE - pick a mode:  HUNT (invaders on our side) or GUARD (none).
      3. ACT   - HUNT: cut off the invader on its own path (to its next food or
                 to its exit) instead of chasing its tail; block capsules.
                 While scared: get eaten on purpose when that ends the scared
                 time sooner, otherwise keep away from the invader.
                 GUARD: goalkeeper spot - the cell from which the attacker can
                 reach none of our food much before we can (minimax over food),
                 ignoring campers (ghosts that park or hover near the border
                 and never enter) and never standing in a dead-end pocket.
      4. SAFETY - never cross into enemy land, never touch an invader while
                 scared (unless on purpose), fall back to the reflex logic on
                 any error. All of OUR distances are measured inside our own
                 half, so the agent never freezes on a border cell.
      5. SCORE - when nobody is attacking, make short hit-and-run raids on
                 pellets just over the border that it can provably grab and
                 bring back before any enemy ghost can interfere. Late in a
                 game we are not winning, raids go deeper and carry more.
                 Any invader cancels the raid at once.
    """

    CARRY_ESCAPE = 3         # an invader carrying this much is assumed to head home
    SHADOW_TRIGGER = 6       # ghost this close to our border -> mirror it
    CAMP_LIMIT = 6           # ghost parked within 2 of our border this long = camper
    HOVER_LIMIT = 15         # ghost hovering within SHADOW_TRIGGER this long = camper
    DEFENDER_AFTER = 40      # never entered after this many turns while its mate did
    AMBUSH_DEPTH = 2         # guard at least this many steps inside our half
    GUARD_BAND = 5           # ...and at most this many (keeps the search cheap)
    SACRIFICE_GAIN = 3       # scared: get eaten if that saves this many scared turns
    RAID = True              # allow safe hit-and-run raids when our side is quiet
    RAID_TRIP = 18           # max steps: us -> enemy pellet -> back over the border
    RAID_CARRY = 3           # pellets to grab before heading home (more if scared)
    RAID_SAFETY = 3          # enemy ghost must be this many steps later than us
    RAID_RISK = 0.15         # max belief mass of a ghost that close to the pellet
    LATE_GAME = 100          # moves left from which raids get bolder if we are not winning
    RAID_TRIP_LATE = 30
    RAID_CARRY_LATE = 6
    DEBUG = False

    # ------------------------------------------------------------------ #
    # Setup                                                               #
    # ------------------------------------------------------------------ #
    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)

        walls = game_state.get_walls()
        self.width, self.height = walls.width, walls.height
        self.mid_x = self.width // 2
        self.legal_cells = walls.as_list(False)

        # Border columns: last column of our half and first column of theirs
        self.home_border_x = self.mid_x - 1 if self.red else self.mid_x
        self.enemy_border_x = self.mid_x if self.red else self.mid_x - 1
        self.home_cells = [p for p in self.legal_cells if self._is_home(p)]
        self.home_border = [p for p in self.legal_cells if p[0] == self.home_border_x]
        self.enemy_border = [p for p in self.legal_cells if p[0] == self.enemy_border_x]

        # Movement graph (STOP is allowed, so a cell is its own neighbour)
        self.neighbors = {}
        for (x, y) in self.legal_cells:
            nbrs = [(x, y)]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height and not walls[nx][ny]:
                    nbrs.append((nx, ny))
            self.neighbors[(x, y)] = nbrs

        # OUR travel distances, never leaving our half. The normal maze distance
        # may route through enemy land, which the defender refuses to enter;
        # using it made the agent freeze on border cells (every legal move looked
        # worse than STOP). Enemy travel still uses the normal maze distance.
        self.home_set = {p for p in self.legal_cells if self._is_home(p)}
        self.home_dist = {}
        for src in self.home_set:
            d = {src: 0}
            frontier = [src]
            while frontier:
                nxt = []
                for c in frontier:
                    for n in self.neighbors[c]:
                        if n in self.home_set and n not in d:
                            d[n] = d[c] + 1
                            nxt.append(n)
                frontier = nxt
            self.home_dist[src] = d

        # Attacker / camper bookkeeping (fixes the face-off at the border)
        opps = self.get_opponents(game_state)
        self.pacman_turns = {i: 0 for i in opps}   # time spent on our side
        self.loiter = {i: 0 for i in opps}         # consecutive turns parked at border
        self.hover = {i: 0 for i in opps}          # consecutive turns hovering near it
        self.turn = 0
        self.camper = {i: False for i in opps}     # parks at the border, never enters
        self.last_action = None

        # Map intelligence: dead ends are pockets/corridors with a single way out.
        # A guard standing in one sees nothing and needs extra steps to react.
        self.dead_ends = self._find_dead_ends()
        border_dist = {c: min(self.get_maze_distance(c, e) for e in self.home_border)
                       for c in self.home_cells}
        self.guard_cells = [c for c in self.home_cells
                            if c not in self.dead_ends
                            and self.AMBUSH_DEPTH <= border_dist[c] <= self.GUARD_BAND]
        if not self.guard_cells:  # tiny or odd maps
            self.guard_cells = [c for c in self.home_cells if c not in self.dead_ends] \
                or list(self.home_cells)

        self.hotspot_cache = (None, None)

    # ------------------------------------------------------------------ #
    # Main decision                                                       #
    # ------------------------------------------------------------------ #
    def choose_action(self, game_state):
        try:
            self.turn += 1
            self.tracker.update(self, game_state)
            for i in self.get_opponents(game_state):
                self._update_role(game_state, i, game_state.get_agent_state(i))
            raid = self._raid_action(game_state)
            if raid is not None:
                return raid
            target, threats, scared = self._choose_target(game_state)
            return self._best_action_towards(game_state, target, threats, scared)
        except Exception:  # never crash in the contest
            if self.DEBUG:
                import traceback
                traceback.print_exc()
            return super().choose_action(game_state)

    # ------------------------------------------------------------------ #
    # 1. KNOW: who is an attacker, who only camps?                        #
    # ------------------------------------------------------------------ #
    def _update_role(self, game_state, i, st):
        """Tell real attackers apart from ghosts that only camp or hover near the border."""
        if st.is_pacman:
            self.pacman_turns[i] += 1
            self.loiter[i] = self.hover[i] = 0
            self.camper[i] = False          # it came in: it is an attacker now
            return
        pos, _ = self._estimate(game_state, i)
        d_border = min(self.get_maze_distance(pos, e) for e in self.home_border)
        self.loiter[i] = self.loiter[i] + 1 if d_border <= 2 else 0
        self.hover[i] = self.hover[i] + 1 if d_border <= self.SHADOW_TRIGGER else 0
        mate_attacks = any(self.pacman_turns[j] > 0 for j in self.pacman_turns if j != i)
        if self.loiter[i] >= self.CAMP_LIMIT or self.hover[i] >= self.HOVER_LIMIT or \
                (mate_attacks and self.pacman_turns[i] == 0 and self.turn >= self.DEFENDER_AFTER):
            self.camper[i] = True           # sticky until it actually enters

    def _estimate(self, game_state, i):
        pos = game_state.get_agent_state(i).get_position()
        if pos is not None:
            return self._cell(pos), True
        return self.tracker.estimate(i), False

    # ------------------------------------------------------------------ #
    # 2. DECIDE: where should we stand?                                   #
    # ------------------------------------------------------------------ #
    def _choose_target(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = self._cell(my_state.get_position())
        scared = my_state.scared_timer > 1   # timer still >0 after our move
        opponents = self.get_opponents(game_state)

        invaders = []
        for i in opponents:
            st = game_state.get_agent_state(i)
            if st.is_pacman:
                pos, visible = self._estimate(game_state, i)
                invaders.append((i, pos, visible, st.num_carrying))
        threats = [pos for (_, pos, visible, _) in invaders if visible]

        # ---- HUNT mode -------------------------------------------------
        if invaders:
            def priority(inv):
                _, pos, visible, carrying = inv
                return 3 * carrying - 0.5 * self._hd(my_pos, pos) + (5 if visible else 0)

            _, inv_pos, _, carrying = max(invaders, key=priority)
            d_me = self._hd(my_pos, inv_pos)

            # Scared: being eaten sends us home with the timer reset. Do it on
            # purpose when that is quicker than waiting for the timer to run out.
            if scared and self._worth_being_eaten(my_state, my_pos, inv_pos):
                return inv_pos, threats, False

            # Block a capsule the invader is about to eat (it would scare us)
            if not scared and d_me > 2:
                for cap in self.get_capsules_you_are_defending(game_state):
                    d_inv_cap = self.get_maze_distance(inv_pos, cap)
                    if d_inv_cap <= 4 and self._hd(my_pos, cap) <= d_inv_cap:
                        return cap, threats, scared

            return self._intercept(game_state, my_pos, inv_pos, carrying), threats, scared

        # ---- GUARD mode ------------------------------------------------
        # Mirror only a ghost that behaves like an attacker. Campers (e.g. the
        # enemy defender parked on its own border) are ignored, otherwise the
        # two ghosts lock face to face in the middle forever.
        best_ghost, best_key = None, None
        for i in opponents:
            if self.camper[i]:
                continue
            pos, _ = self._estimate(game_state, i)
            d = min(self.get_maze_distance(pos, e) for e in self.home_border)
            if d > self.SHADOW_TRIGGER:
                continue
            key = (-self.pacman_turns[i], d)   # proven attackers first, then closest
            if best_key is None or key < best_key:
                best_ghost, best_key = pos, key

        if best_ghost is not None:
            attackers = [best_ghost]           # one real attacker is coming
        else:                                  # nobody close: cover every enemy
            attackers = [self._estimate(game_state, i)[0] for i in opponents]
        return self._goalkeeper(game_state, attackers, my_pos), threats, scared

    def _worth_being_eaten(self, my_state, my_pos, inv_pos):
        """Scared turns saved = timer - (time until it eats us + walk back from spawn)."""
        time_to_be_eaten = self._hd(my_pos, inv_pos)
        walk_back = self._hd(self._cell(self.start), inv_pos)
        return my_state.scared_timer - (time_to_be_eaten + walk_back) > self.SACRIFICE_GAIN

    def _intercept(self, game_state, my_pos, inv_pos, carrying):
        """Meet the invader on the path it is about to take, not where it is now."""
        if self._hd(my_pos, inv_pos) <= 2:
            return inv_pos

        food = self.get_food_you_are_defending(game_state).as_list()
        time_left = game_state.data.timeleft

        heading_home = carrying >= self.CARRY_ESCAPE or not food or \
            (carrying > 0 and time_left < 80)
        goals = self.home_border if heading_home else food
        goal = min(goals, key=lambda g: self.get_maze_distance(inv_pos, g))
        total = self.get_maze_distance(inv_pos, goal)

        best, best_key = None, None
        for c in self.home_cells:
            d_inv = self.get_maze_distance(inv_pos, c)
            if d_inv + self.get_maze_distance(c, goal) != total:
                continue                          # not on its shortest path
            d_me = self._hd(my_pos, c)
            if d_me > d_inv:
                continue                          # we would arrive too late
            key = (d_inv, d_me)                   # earliest meeting point first
            if best_key is None or key < best_key:
                best, best_key = c, key
        return best if best is not None else inv_pos

    def _goalkeeper(self, game_state, attackers, my_pos):
        """
        Minimax guard spot. For every candidate cell c and every pellet/capsule f
        we protect, margin = d(c, f) - d(attacker, f): how much later than the
        attacker we would reach f.  We stand where the WORST margin is smallest,
        i.e. the attacker cannot reach any of our food much before we do,
        whichever entry it picks.  Candidates exclude dead ends and stay
        AMBUSH_DEPTH..GUARD_BAND steps inside, so we never block the line
        face to face and never sit in a pocket.
        """
        targets = self.get_food_you_are_defending(game_state).as_list() + \
            list(self.get_capsules_you_are_defending(game_state))
        if not targets:
            return self._food_hotspot(game_state)
        dist = self.get_maze_distance
        enemy_d = {f: min(dist(a, f) for a in attackers) for f in targets}
        best, best_key = None, None
        for c in self.guard_cells:
            worst = max(self._hd(c, f) - enemy_d[f] for f in targets)
            key = (worst, self._hd(my_pos, c))  # tie: the spot closest to us
            if best_key is None or key < best_key:
                best, best_key = c, key
        return best

    def _find_dead_ends(self):
        """Cells inside dead-end pockets, found by peeling off 1-exit cells."""
        deg = {c: len(self.neighbors[c]) - 1 for c in self.legal_cells}
        stack = [c for c in self.legal_cells if deg[c] <= 1]
        dead = set()
        while stack:
            c = stack.pop()
            if c in dead:
                continue
            dead.add(c)
            for n in self.neighbors[c]:
                if n != c and n not in dead:
                    deg[n] -= 1
                    if deg[n] <= 1:
                        stack.append(n)
        return dead

    def _food_hotspot(self, game_state):
        """Border cell that sits closest to the bulk of our remaining food."""
        food = self.get_food_you_are_defending(game_state).as_list()
        key = len(food)
        if self.hotspot_cache[0] == key and self.hotspot_cache[1] is not None:
            return self.hotspot_cache[1]
        cells = self.guard_cells
        if not food:
            spot = cells[len(cells) // 2]
        else:
            spot = max(cells,
                       key=lambda e: sum(1.0 / (1 + self.get_maze_distance(e, f)) for f in food))
        self.hotspot_cache = (key, spot)
        return spot

    # ------------------------------------------------------------------ #
    # 3. ACT + 4. SAFETY: pick the move                                   #
    # ------------------------------------------------------------------ #
    def _best_action_towards(self, game_state, target, threats, scared):
        actions = game_state.get_legal_actions(self.index)
        best_score, best_actions = None, []

        for a in actions:
            succ = self.get_successor(game_state, a)
            s_state = succ.get_agent_state(self.index)
            s_pos = self._cell(s_state.get_position())

            score = -10 * self._hd(s_pos, target)
            if s_state.is_pacman:
                score -= 10000                    # a defender stays home
            if a == Directions.STOP:
                score -= 1                        # prefer moving when it is free

            for t in threats:
                d = self.get_maze_distance(s_pos, t)
                if scared and d <= 1:
                    score -= 5000                 # it can eat us next turn
                elif not scared and d == 0:
                    score += 5000                 # we eat it now (or, when trading, it eats us)

            if best_score is None or score > best_score:
                best_score, best_actions = score, [a]
            elif score == best_score:
                best_actions.append(a)

        # Stable tie-break: keep going the same way instead of jittering
        if self.last_action in best_actions:
            choice = self.last_action
        else:
            moving = [a for a in best_actions if a != Directions.STOP]
            choice = random.choice(moving or best_actions)
        self.last_action = choice
        return choice

    # ------------------------------------------------------------------ #
    # 5. SCORE: safe hit-and-run raids                                    #
    # ------------------------------------------------------------------ #
    # A perfect defence only gives 0-0 ties; one pellet brought home wins.
    # When nobody is attacking us, the defender slips over the border, eats
    # a pellet that it can provably reach and bring back before any enemy
    # ghost can interfere, and returns. Any invader cancels the raid.
    def _raid_limits(self, game_state):
        """(max trip length, pellets to carry). Bolder late in a game we are not winning."""
        moves_left = game_state.data.timeleft // 4
        if self.get_score(game_state) <= 0 and moves_left <= self.LATE_GAME:
            return self.RAID_TRIP_LATE, self.RAID_CARRY_LATE
        return self.RAID_TRIP, self.RAID_CARRY

    def _raid_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = self._cell(my_state.get_position())
        opponents = self.get_opponents(game_state)
        invaders = [i for i in opponents if game_state.get_agent_state(i).is_pacman]
        trip_limit, carry_goal = self._raid_limits(game_state)

        if not my_state.is_pacman:
            if not self.RAID or invaders or my_state.scared_timer > 0:
                return None
            # An attacker lining up at our border needs the goalkeeper
            for i in opponents:
                if self.camper[i]:
                    continue
                pos, _ = self._estimate(game_state, i)
                if min(self.get_maze_distance(pos, e) for e in self.home_border) <= self.SHADOW_TRIGGER:
                    return None
            target = self._raid_target(game_state, my_pos, trip_limit)
            if target is None:
                return None
            return self._raid_move(game_state, target, returning=False)

        # Already on the enemy side: continue, or run home
        if all(game_state.get_agent_state(i).scared_timer > trip_limit for i in opponents):
            carry_goal = 2 * carry_goal + 2           # their ghosts are harmless
        danger = self._ghost_danger(game_state, my_pos)
        time_left = game_state.data.timeleft
        home_d = min(self.get_maze_distance(my_pos, e) for e in self.home_border)
        go_home = invaders or my_state.num_carrying >= carry_goal or danger <= 4 \
            or time_left <= 4 * (home_d + 4)
        if not go_home:
            target = self._raid_target(game_state, my_pos, trip_limit)
            if target is not None:
                return self._raid_move(game_state, target, returning=False)
        home = min(self.home_border, key=lambda e: self.get_maze_distance(my_pos, e))
        return self._raid_move(game_state, home, returning=True)

    def _raid_target(self, game_state, my_pos, trip_limit):
        food = self.get_food(game_state).as_list()
        if not food:
            return None
        dist = self.get_maze_distance
        best, best_trip = None, None
        for f in food:
            d_me = dist(my_pos, f)
            trip = d_me + min(dist(f, e) for e in self.home_border)
            if trip > trip_limit or (best_trip is not None and trip >= best_trip):
                continue
            if self._raid_safe(game_state, f, d_me, trip):
                best, best_trip = f, trip
        return best

    def _raid_safe(self, game_state, f, d_me, trip):
        """No dangerous ghost can plausibly reach f within d_me + RAID_SAFETY."""
        reach = d_me + self.RAID_SAFETY
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.is_pacman or st.scared_timer > trip + 2:
                continue                       # not on guard / harmless for the trip
            pos = st.get_position()
            if pos is not None:
                if self.get_maze_distance(self._cell(pos), f) <= reach:
                    return False
                continue
            risk = sum(w for c, w in self.tracker.beliefs[i].items()
                       if self.get_maze_distance(c, f) <= reach)
            if risk > self.RAID_RISK:
                return False
        return True

    def _ghost_danger(self, game_state, my_pos):
        d = 99
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            pos = st.get_position()
            if pos is None or st.is_pacman or st.scared_timer > 2:
                continue
            d = min(d, self.get_maze_distance(my_pos, self._cell(pos)))
        return d

    def _raid_move(self, game_state, target, returning):
        ghosts = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.get_position() is not None and not st.is_pacman and st.scared_timer <= 2:
                ghosts.append(self._cell(st.get_position()))
        best, best_score = [], None
        for a in game_state.get_legal_actions(self.index):
            succ = self.get_successor(game_state, a)
            s_state = succ.get_agent_state(self.index)
            s_pos = self._cell(s_state.get_position())
            score = -10 * self.get_maze_distance(s_pos, target)
            if returning and not s_state.is_pacman:
                score += 1000                  # safely home
            if s_pos == self.start:
                score -= 100000                # that move gets us eaten
            for g in ghosts:
                d = self.get_maze_distance(s_pos, g)
                if s_state.is_pacman and d <= 1:
                    score -= 50000
                elif s_state.is_pacman and d == 2:
                    score -= 500
            if a == Directions.STOP:
                score -= 5
            if best_score is None or score > best_score:
                best, best_score = [a], score
            elif score == best_score:
                best.append(a)
        choice = random.choice(best)
        self.last_action = choice
        return choice

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #
    def _is_home(self, cell):
        return cell[0] < self.mid_x if self.red else cell[0] >= self.mid_x

    @staticmethod
    def _cell(pos):
        return to_cell(pos)

    def _hd(self, a, b):
        """Our distance from a to b while staying on our side."""
        row = self.home_dist.get(a)
        if row is not None and b in row:
            return row[b]
        return self.get_maze_distance(a, b) + 50   # off our side or cut off: discourage

    # Original reflex features kept as the fallback used by choose_action
    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # Computes whether we're on defense (1) or offense (0)
        features['on_defense'] = 1
        if my_state.is_pacman: features['on_defense'] = 0

        # Computes distance to invaders we can see
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
        features['num_invaders'] = len(invaders)
        if len(invaders) > 0:
            dists = [self.get_maze_distance(my_pos, a.get_position()) for a in invaders]
            features['invader_distance'] = min(dists)

        if action == Directions.STOP: features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev: features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        return {'num_invaders': -1000, 'on_defense': 100, 'invader_distance': -10, 'stop': -100, 'reverse': -2}