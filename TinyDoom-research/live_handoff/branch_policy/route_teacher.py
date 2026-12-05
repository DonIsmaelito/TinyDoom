"""Privileged simulator-only teacher for TinyDoom My Way Home."""
from heapq import heappop, heappush
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np
import vizdoom as vzd

BENCHMARK = Path(__file__).resolve().parents[3] / 'TinyDoom-live-benchmark'
sys.path.insert(0, str(BENCHMARK))
from collect import BUTTONS, make_game, read_frame, read_pose  # noqa: E402

TICS = 4
STEP = 8
BUTTON_VECTORS = tuple([action == i for i in range(3)] for action in range(3))


def privileged_game(seed):
    game = vzd.DoomGame()
    game.load_config(str(Path(vzd.scenarios_path) / 'my_way_home.cfg'))
    game.set_available_buttons(list(BUTTONS))
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_window_visible(False)
    game.set_mode(vzd.Mode.PLAYER)
    game.set_seed(seed)
    game.set_objects_info_enabled(True)
    game.set_sectors_info_enabled(True)
    game.init()
    return game


class Maze:
    def __init__(self, state):
        walls = sorted({tuple(sorted(((line.x1, line.y1), (line.x2, line.y2))))
                        for sector in state.sectors for line in sector.lines if line.is_blocking})
        wall_array = np.asarray(walls, dtype=float)
        self.wall_starts = wall_array[:, 0]
        self.wall_vectors = wall_array[:, 1] - self.wall_starts
        self.wall_norms = np.sum(self.wall_vectors ** 2, axis=1)
        assert np.all(self.wall_norms > 0)
        armor, = [obj for obj in state.objects if obj.name == 'GreenArmor']
        self.goal = np.array([armor.position_x, armor.position_y])
        self.origin = np.floor(wall_array.min(axis=(0, 1)) / STEP).astype(int) * STEP
        upper = np.ceil(wall_array.max(axis=(0, 1)) / STEP).astype(int) * STEP
        self.shape = tuple((upper - self.origin) // STEP + 1)
        self.grid = np.moveaxis(np.indices(self.shape), 0, -1) * STEP + self.origin
        self.clearance = self.wall_distance(self.grid.reshape(-1, 2)).reshape(self.shape)
        self.distance, self.next_nodes = self._goal_distances()
        self.points = self.grid[np.isfinite(self.distance)]
        self.point_indices = np.argwhere(np.isfinite(self.distance))
        self.costs = self.distance[np.isfinite(self.distance)]

    def wall_distance(self, points):
        delta = np.asarray(points)[:, None, :] - self.wall_starts
        frac = np.clip(np.einsum('pwi,wi->pw', delta, self.wall_vectors) / self.wall_norms, 0, 1)
        offset = delta - frac[..., None] * self.wall_vectors
        return np.sqrt(np.min(np.einsum('pwi,pwi->pw', offset, offset), axis=1))

    def _goal_distances(self):
        goal_cell = tuple(np.rint((self.goal - self.origin) / STEP).astype(int))
        distance = np.full(self.shape, np.inf)
        distance[goal_cell] = 0
        next_nodes = {}
        queue = [(0., goal_cell)]
        neighbors = [(i, j, math.hypot(i, j) * STEP) for i, j in product((-1, 0, 1), repeat=2) if i or j]
        while queue:
            cost, (x, y) = heappop(queue)
            if cost != distance[x, y]:
                continue
            for dx, dy, length in neighbors:
                u, v = x + dx, y + dy
                if not (0 <= u < self.shape[0] and 0 <= v < self.shape[1]):
                    continue
                clearance = min(self.clearance[u, v], self.clearance[u, y], self.clearance[x, v])
                if clearance < 22:
                    continue
                score = cost + length * (1 + 0.35 * (30 / clearance) ** 2)
                if score < distance[u, v]:
                    distance[u, v] = score
                    next_nodes[u, v] = (x, y)
                    heappush(queue, (score, (u, v)))
        return distance, next_nodes

    def waypoint(self, position):
        squared_deltas = ((self.points - position) ** 2).sum(axis=1)
        closest = int(np.argmin(squared_deltas + 0.025 * self.costs))
        node = tuple(self.point_indices[closest])
        route = [self.grid[node]]
        for _ in range(16):
            if node not in self.next_nodes:
                break
            node = self.next_nodes[node]
            if np.linalg.norm(self.grid[node] - position) > 112:
                break
            route.append(self.grid[node])
        candidates = np.asarray(route)
        delta = candidates - position
        fractions = np.linspace(0, 1, 25)
        samples = position + delta[:, None, :] * fractions[None, :, None]
        clearances = self.wall_distance(samples.reshape(-1, 2)).reshape(samples.shape[:2])
        min_ref = np.minimum(23., clearances[0, 0] - 0.25)
        valid = (clearances.min(axis=1) >= min_ref) & (np.linalg.norm(delta, axis=1) >= 8.)
        return candidates[np.flatnonzero(valid)[-1]] if valid.any() else candidates[0]


class Navigator:
    def __init__(self, maze):
        self.maze = maze
        self.last_action = None

    def choose(self, pose):
        position, angle = np.array(pose[:2]), pose[3]
        waypoint = self.maze.waypoint(position)
        dx, dy = waypoint - position
        offset = (math.degrees(math.atan2(dy, dx)) - angle + 180) % 360 - 180
        turn = 1 if offset > 0 else 2
        threshold = 8.0 if self.last_action in (1, 2) else 5.0
        self.last_action = turn if abs(offset) > threshold else 0
        return self.last_action


def pilot(start, count):
    from collections import Counter
    from tqdm import trange

    maze = None
    outcomes = Counter()
    for seed in trange(start, start + count, desc='Scouting geometry teacher'):
        game = privileged_game(seed) if maze is None else make_game(seed)
        try:
            game.new_episode()
            if maze is None:
                maze = Maze(game.get_state())
                print('Reachable navigation points:', len(maze.points), flush=True)
            nav = Navigator(maze)
            goal_seen = False
            for step in range(525):
                pose = read_pose(game)
                action = nav.choose(pose)
                reward = game.make_action(BUTTON_VECTORS[action], TICS)
                goal_seen |= reward > 0.5
                if game.is_episode_finished():
                    break
            outcome = 'goal' if goal_seen and game.is_episode_finished() and not game.is_episode_timeout_reached() else 'failure'
            outcomes[outcome] += 1
            print(seed, outcome, step + 1, np.round(pose, 2).tolist(), flush=True)
        finally:
            game.close()
    print(outcomes)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=76000)
    parser.add_argument('--count', type=int, default=8)
    args = parser.parse_args()
    if not 76000 <= args.start < args.start + args.count <= 76032:
        parser.error('pilot must stay in the preregistered scouting seed block')
    pilot(args.start, args.count)
