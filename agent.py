"""Smart Warehouse agent: finite-horizon value iteration on the known MDP.

Baseline (lớp BaselineAgent, chỉ dùng khi thí nghiệm): BFS tìm đường ngắn nhất
và lập kế hoạch lại sau mỗi bước. Phiên bản này bỏ qua xác suất trượt.

Phiên bản nộp (lớp Agent): value iteration hữu hạn bước. Agent biết bản đồ,
xác suất trượt và bảng thưởng từ observation, nên tính chính sách tối ưu theo
kỳ vọng phần thưởng. Agent không đọc seed và không biết trước hướng trượt
của bước sắp tới.

Mỗi episode tạo một Agent mới. Kế hoạch được tính trong reset(obs).
"""

from collections import deque

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = {'UP': (-1, 0), 'RIGHT': (0, 1), 'DOWN': (1, 0), 'LEFT': (0, -1)}
LEFT_OF = {'UP': 'LEFT', 'RIGHT': 'UP', 'DOWN': 'RIGHT', 'LEFT': 'DOWN'}
RIGHT_OF = {'UP': 'RIGHT', 'RIGHT': 'DOWN', 'DOWN': 'LEFT', 'LEFT': 'UP'}

DEFAULT_REWARDS = {
    'step': -0.10,
    'collision': -0.50,
    'pickup': 2.0,
    'delivery': 10.0,
    'shaping': 0.15,
}


def _rewards_from(obs):
    raw = obs.get('rewards') or {}
    return {
        'step': float(raw.get('step', DEFAULT_REWARDS['step'])),
        'collision': float(raw.get('collision', DEFAULT_REWARDS['collision'])),
        'pickup': float(raw.get('pickup', DEFAULT_REWARDS['pickup'])),
        'delivery': float(raw.get('delivery', DEFAULT_REWARDS['delivery'])),
        'shaping': float(raw.get('shaping_weight', DEFAULT_REWARDS['shaping'])),
    }


def _in_bounds(grid, row, col):
    return 0 <= row < len(grid) and 0 <= col < len(grid[0])


def _blocked(grid, row, col, action):
    dr, dc = DELTAS[action]
    nr, nc = row + dr, col + dc
    return (not _in_bounds(grid, nr, nc)) or grid[nr][nc] == '#'


def _is_terminal(state, goal):
    row, col, cargo = state
    return cargo and (row, col) == goal


def move_result(state, direction, grid, pickup, goal, rewards):
    """Một bước tất định. Cùng công thức thưởng với core/environment.py."""
    row, col, cargo = state
    dr, dc = DELTAS[direction]
    nr, nc = row + dr, col + dc
    hit = not _in_bounds(grid, nr, nc) or grid[nr][nc] == '#'
    if hit:
        nr, nc = row, col
    new_cargo = cargo or ((nr, nc) == pickup)
    nxt = (nr, nc, new_cargo)
    target = goal if cargo else pickup
    before = abs(row - target[0]) + abs(col - target[1])
    after_target = goal if new_cargo else pickup
    after = abs(nr - after_target[0]) + abs(nc - after_target[1])
    reward = rewards['step']
    if hit:
        reward += rewards['collision']
    if (not cargo) and new_cargo:
        reward += rewards['pickup']
    terminal = _is_terminal(nxt, goal)
    if terminal:
        reward += rewards['delivery']
    # Shaping chỉ khi chưa đổi giai đoạn nhặt hàng, đúng như environment.move.
    if new_cargo == cargo:
        reward += rewards['shaping'] * (before - after)
    return nxt, reward, terminal


def predict_outcomes(state, action, grid, pickup, goal, slip, rewards):
    """Phân phối (xác suất, trạng thái kế, thưởng, kết thúc). Không rút mẫu."""
    if action not in ACTIONS:
        raise ValueError(f'Unknown action: {action}')
    if _is_terminal(state, goal):
        return [(1.0, state, 0.0, True)]
    merged = {}
    for direction, prob in (
        (action, 1.0 - slip),
        (LEFT_OF[action], slip / 2.0),
        (RIGHT_OF[action], slip / 2.0),
    ):
        if prob == 0:
            continue
        nxt, reward, done = move_result(state, direction, grid, pickup, goal, rewards)
        key = (nxt, reward, done)
        merged[key] = merged.get(key, 0.0) + prob
    return [(prob, nxt, reward, done) for (nxt, reward, done), prob in merged.items()]


def _free_states(grid):
    cells = [
        (row, col)
        for row, line in enumerate(grid)
        for col, ch in enumerate(line)
        if ch != '#'
    ]
    return [(row, col, cargo) for row, col in cells for cargo in (False, True)]


def finite_horizon_policies(grid, pickup, goal, slip, rewards, max_steps):
    """V_h(s) = max_a E[r + V_{h-1}(s')]. Trả về policy theo số bước còn lại.

    Trạng thái giao hàng có giá trị 0 vì phần thưởng +10 đã nằm trên bước đi vào.
    """
    states = _free_states(grid)
    index = {state: i for i, state in enumerate(states)}
    terminal = [_is_terminal(state, goal) for state in states]

    # Tính trước mô hình chuyển trạng thái MỘT lần (không phụ thuộc horizon).
    # model[i] = [(action, [(prob, j, reward), ...]), ...]; j = -1 nếu kết thúc.
    # Nhờ vậy vòng lặp horizon chỉ còn phép cộng/nhân, nhanh hơn khoảng 5-10 lần
    # so với gọi predict_outcomes ở mỗi horizon. Thứ tự cộng giữ nguyên nên
    # chính sách thu được giống hệt bản cũ.
    model = []
    for i, state in enumerate(states):
        if terminal[i]:
            model.append(None)
            continue
        per_action = []
        for action in ACTIONS:
            outs = []
            for prob, nxt, reward, done in predict_outcomes(
                state, action, grid, pickup, goal, slip, rewards
            ):
                outs.append((prob, -1 if done else index[nxt], reward))
            per_action.append((action, outs))
        model.append(per_action)

    value = [0.0] * len(states)
    policies = {}
    for horizon in range(1, max_steps + 1):
        nxt_value = [0.0] * len(states)
        policy = {}
        for i, state in enumerate(states):
            per_action = model[i]
            if per_action is None:
                policy[state] = ACTIONS[0]
                continue
            best_q = None
            best_action = ACTIONS[0]
            for action, outs in per_action:
                q = 0.0
                for prob, j, reward in outs:
                    future = 0.0 if j < 0 else value[j]
                    q += prob * (reward + future)
                # Cùng Q thì giữ hành động đứng trước trong ACTIONS (tái lập được).
                if best_q is None or q > best_q:
                    best_q = q
                    best_action = action
            nxt_value[i] = best_q
            policy[state] = best_action
        value = nxt_value
        policies[horizon] = policy
    return policies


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


def _stay_or_step_away(grid, row, col):
    """Đứng yên bằng cách đâm tường nếu có thể. Dùng khi đang đứng trên P mà chưa nhận hàng.

    environment chỉ bật carrying khi bước đi kết thúc trên ô P. Đứng sẵn trên P
    thì va tường giữ nguyên ô và được nhận hàng.
    """
    blocked = [action for action in ACTIONS if _blocked(grid, row, col, action)]
    if blocked:
        return blocked[0]
    for action in ACTIONS:
        if not _blocked(grid, row, col, action):
            return action
    return ACTIONS[0]


def _greedy_fallback(grid, row, col, carrying, pickup, goal):
    if (not carrying) and (row, col) == pickup:
        return _stay_or_step_away(grid, row, col)
    target = goal if carrying else pickup
    best_action = ACTIONS[0]
    best_key = None
    for action in ACTIONS:
        dr, dc = DELTAS[action]
        nr, nc = row + dr, col + dc
        hit = not _in_bounds(grid, nr, nc) or grid[nr][nc] == '#'
        if hit:
            nr, nc = row, col
        distance = abs(nr - target[0]) + abs(nc - target[1])
        # Ưu tiên bước không đâm tường, rồi khoảng cách Manhattan.
        key = (1 if hit else 0, distance)
        if best_key is None or key < best_key:
            best_key = key
            best_action = action
    return best_action


class Agent:
    """Chính sách value iteration. Đây là tác tử được chấm."""

    def __init__(self):
        self.policies = {}
        self.max_h = 1
        self.grid = None
        self.pickup = None
        self.goal = None

    def reset(self, obs):
        self.grid = [tuple(row) if not isinstance(row, str) else row for row in obs['grid']]
        self.pickup = (int(obs['pickup'][0]), int(obs['pickup'][1]))
        self.goal = (int(obs['goal'][0]), int(obs['goal'][1]))
        slip = float(obs['slip_probability'])
        rewards = _rewards_from(obs)
        max_steps = int(obs['step']) + int(obs['steps_remaining'])
        if max_steps < 1:
            max_steps = 1
        self.max_h = max_steps
        self.policies = finite_horizon_policies(
            self.grid, self.pickup, self.goal, slip, rewards, max_steps
        )

    def act(self, obs):
        row, col = int(obs['position'][0]), int(obs['position'][1])
        state = (row, col, bool(obs['carrying']))
        horizon = int(obs['steps_remaining'])
        if horizon > self.max_h:
            horizon = self.max_h
        if horizon < 1:
            horizon = 1
        action = self.policies.get(horizon, {}).get(state)
        if action in ACTIONS:
            return action
        return _greedy_fallback(self.grid, row, col, state[2], self.pickup, self.goal)


class BaselineAgent:
    """BFS đóng (lập lại mỗi bước). Dùng để so sánh, không phải bản nộp."""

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
