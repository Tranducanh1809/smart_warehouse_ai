"""Baseline BFS để so sánh với Agent (value iteration) trong thí nghiệm.

KHÔNG phải bản nộp. Bộ chấm chỉ đọc class Agent trong agent.py.
Dùng bởi run_experiments.py và evaluate_extra.py.
"""

from collections import deque

from agent import ACTIONS, DELTAS, _greedy_fallback, _stay_or_step_away


def bfs_first_action(grid, start, target):
    """Hành động đầu tiên trên một đường đi ngắn nhất. Bỏ qua xác suất trượt."""
    if start == target:
        return None
    height, width = len(grid), len(grid[0])
    queue = deque([start])
    seen = {start}
    previous = {start: (None, None)}
    while queue:
        row, col = queue.popleft()
        for action in ACTIONS:
            dr, dc = DELTAS[action]
            nr, nc = row + dr, col + dc
            if not (0 <= nr < height and 0 <= nc < width) or grid[nr][nc] == '#':
                continue
            nxt = (nr, nc)
            if nxt in seen:
                continue
            seen.add(nxt)
            previous[nxt] = ((row, col), action)
            if nxt == target:
                cursor = nxt
                first = None
                while cursor != start:
                    cursor, first = previous[cursor]
                return first
            queue.append(nxt)
    return None


class BaselineAgent:
    """BFS lập lại mỗi bước, bỏ qua xác suất trượt. Dùng để so sánh."""

    def __init__(self):
        self.grid = None
        self.pickup = None
        self.goal = None

    def reset(self, obs):
        self.grid = [tuple(row) if not isinstance(row, str) else row for row in obs['grid']]
        self.pickup = (int(obs['pickup'][0]), int(obs['pickup'][1]))
        self.goal = (int(obs['goal'][0]), int(obs['goal'][1]))

    def act(self, obs):
        row, col = int(obs['position'][0]), int(obs['position'][1])
        carrying = bool(obs['carrying'])
        if (not carrying) and (row, col) == self.pickup:
            return _stay_or_step_away(self.grid, row, col)
        target = self.goal if carrying else self.pickup
        action = bfs_first_action(self.grid, (row, col), target)
        if action in ACTIONS:
            return action
        return _greedy_fallback(self.grid, row, col, carrying, self.pickup, self.goal)
