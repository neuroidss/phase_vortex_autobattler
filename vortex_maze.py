# vortex_maze.py
import numpy as np
import random

class PythonMaze:
    """
    Hardest-Path Labyrinth Generator (ported directly from NEURO-CULTIVATION architecture).
    Uses BFS pathfinding with turn-counting heuristics to place the Goal/Exit at 
    the most challenging point in the maze (highest distance + turns score).
    Automatically validates maze difficulty (min depth & min turns).
    """
    def __init__(self, dim=11, seed=-1):
        self.dim = dim
        self.optimal_dist = 0
        self.grid = np.ones((dim, dim), dtype=np.int32)
        
        if seed != -1:
            random.seed(seed)
            np.random.seed(seed)

        best_exit = None
        best_grid = None
        is_valid = False
        attempts = 0

        while not is_valid and attempts < 200:
            attempts += 1
            self.grid.fill(1)
            self.gen(1, 1)

            exit_params = self.find_hardest_exit()
            score = exit_params['d'] + exit_params['turns'] * 3
            best_score = (best_exit['d'] + best_exit['turns'] * 3) if best_exit else -1

            if best_exit is None or score > best_score:
                best_exit = exit_params
                best_grid = self.grid.copy()

            if exit_params['d'] >= 10 and exit_params['turns'] >= 3:
                is_valid = True

        self.grid = best_grid
        self.grid[best_exit['y'], best_exit['x']] = 2  # Exit marker (Goal Cell)
        self.optimal_dist = best_exit['d']

        self.spawn_cell = (1, 1)
        self.exit_cell = (best_exit['x'], best_exit['y'])

    def gen(self, x, y):
        self.grid[y, x] = 0
        dirs = [[0, 1], [0, -1], [1, 0], [-1, 0]]
        random.shuffle(dirs)
        for dx, dy in dirs:
            nx, ny = x + dx * 2, y + dy * 2
            if 0 < nx < self.dim - 1 and 0 < ny < self.dim - 1:
                if self.grid[ny, nx] == 1:
                    self.grid[y + dy, x + dx] = 0
                    self.gen(nx, ny)

    def find_hardest_exit(self):
        """ BFS pathfinding that maximizes distance + turn complexity """
        queue = [{'x': 1, 'y': 1, 'd': 0, 'dx': 0, 'dy': 0, 'turns': 0}]
        visited = np.zeros((self.dim, self.dim), dtype=bool)
        visited[1, 1] = True

        best = {'x': 1, 'y': 1, 'd': 0, 'turns': 0}
        max_score = 0

        while len(queue) > 0:
            curr = queue.pop(0)
            score = curr['d'] + curr['turns'] * 3
            if score > max_score and (curr['x'] != 1 or curr['y'] != 1):
                max_score = score
                best = curr

            for dx, dy in [[0, 1], [0, -1], [1, 0], [-1, 0]]:
                nx, ny = curr['x'] + dx, curr['y'] + dy
                if 0 < nx < self.dim - 1 and 0 < ny < self.dim - 1:
                    if not visited[ny, nx] and self.grid[ny, nx] != 1:
                        visited[ny, nx] = True
                        is_turn = (curr['dx'] != 0 or curr['dy'] != 0) and (curr['dx'] != dx or curr['dy'] != dy)
                        queue.append({
                            'x': nx, 'y': ny, 
                            'd': curr['d'] + 1, 
                            'dx': dx, 'dy': dy, 
                            'turns': curr['turns'] + (1 if is_turn else 0)
                        })
        return best
