"""So sánh BaselineAgent (BFS) và Agent (value iteration).

Chạy từ thư mục dự án:

    python run_experiments.py

Kết quả ghi vào results/summary.json và results/summary.txt.
Không sửa core/. Số liệu dùng cùng hàm evaluate với evaluate.py.
"""

import json
import statistics
from pathlib import Path

from agent import ACTIONS, Agent, predict_outcomes
from baseline_agent import BaselineAgent
from core.environment import MAPS, Config, Warehouse
from core.runner import evaluate, run_episode

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
SLIP_MAIN = 0.2
SEEDS = list(range(10))
SLIP_SWEEP = (0.0, 0.1, 0.2, 0.3, 0.5)
AGENTS = (('baseline_bfs', BaselineAgent), ('value_iteration', Agent))


def _check_model():
    """Đối chiếu mô hình trong agent.py với engine, vài mức slip."""
    for slip in (0.0, 0.2, 0.5):
        rewards = {
            'step': -0.10,
            'collision': -0.50,
            'pickup': 2.0,
            'delivery': 10.0,
            'shaping': 0.15,
        }
        for name in MAPS:
            env = Warehouse(name, config=Config(slip_probability=slip))
            grid = env.grid
            for state in env.all_states():
                for action in ACTIONS:
                    mine = predict_outcomes(state, action, grid, env.pickup, env.goal, slip, rewards)
                    theirs = env.transition_outcomes(state, action)
                    mine_p = {}
                    their_p = {}
                    for prob, nxt, reward, done in mine:
                        mine_p.setdefault((nxt, done), [0.0, 0.0])
                        mine_p[(nxt, done)][0] += prob
                        mine_p[(nxt, done)][1] += prob * reward
                    for prob, nxt, reward, done in theirs:
                        their_p.setdefault((nxt, done), [0.0, 0.0])
                        their_p[(nxt, done)][0] += prob
                        their_p[(nxt, done)][1] += prob * reward
                    if set(mine_p) != set(their_p):
                        raise SystemExit(f'Model mismatch keys at {name} {state} {action} slip={slip}')
                    for key in mine_p:
                        if abs(mine_p[key][0] - their_p[key][0]) > 1e-9:
                            raise SystemExit(f'Prob mismatch {name} {state} {action}')
                        if abs(mine_p[key][1] - their_p[key][1]) > 1e-9:
                            raise SystemExit(f'Reward mismatch {name} {state} {action}')


def _per_map(report):
    grouped = {}
    for row in report['results']:
        grouped.setdefault(row['map'], []).append(row)
    out = {}
    for name, rows in grouped.items():
        ok = [row['steps'] for row in rows if row['success']]
        out[name] = {
            'episodes': len(rows),
            'success_rate': round(sum(row['success'] for row in rows) / len(rows), 4),
            'mean_reward': round(statistics.mean(row['total_reward'] for row in rows), 3),
            'mean_steps': round(statistics.mean(row['steps'] for row in rows), 2),
            'mean_steps_successful': round(statistics.mean(ok), 2) if ok else None,
        }
    return out


def _public(report):
    return {
        'episodes': report['episodes'],
        'maps': report['maps'],
        'slip_probability': report['slip_probability'],
        'success_rate': report['success_rate'],
        'mean_reward': report['mean_reward'],
        'mean_steps': report['mean_steps'],
        'mean_steps_successful': report['mean_steps_successful'],
        'per_map': _per_map(report),
        'episodes_detail': [
            {
                'map': row['map'],
                'seed': row['seed'],
                'success': row['success'],
                'steps': row['steps'],
                'total_reward': row['total_reward'],
            }
            for row in report['results']
        ],
    }


def _collisions(agent_cls, slip, seeds):
    """Số lần đứng yên: trong engine, đứng yên chỉ xảy ra khi đâm tường hoặc biên."""
    hits = 0
    steps = 0
    for name in MAPS:
        for seed in seeds:
            env = Warehouse(name, seed=seed, config=Config(slip_probability=slip))
            obs = env.reset()
            agent = agent_cls()
            agent.reset(obs)
            while not env.done:
                before = env.state[:2]
                action = agent.act(obs)
                obs, _reward, _done, _info = env.step(action)
                steps += 1
                if env.state[:2] == before:
                    hits += 1
    episodes = len(MAPS) * len(seeds)
    return {
        'collisions': hits,
        'steps': steps,
        'collisions_per_episode': round(hits / episodes, 2),
    }


def _failure_probe(slip=0.6):
    failures = []
    for name in MAPS:
        for seed in SEEDS:
            episode = run_episode(
                Agent, map_name=name, seed=seed, slip_probability=slip, capture=False
            )
            if not episode['success']:
                failures.append({
                    'map': name,
                    'seed': seed,
                    'steps': episode['steps'],
                    'total_reward': episode['total_reward'],
                })
    return {'slip': slip, 'episodes': len(MAPS) * len(SEEDS), 'failures': failures}


def _worst(agent_cls, slip, seeds):
    """Episode điểm thấp nhất (có quỹ đạo) để phân tích trong báo cáo."""
    worst = None
    for name in MAPS:
        for seed in seeds:
            episode = run_episode(agent_cls, map_name=name, seed=seed, slip_probability=slip)
            if worst is None or episode['total_reward'] < worst['total_reward']:
                worst = episode
    trace = [
        {
            'position': step['position'],
            'carrying': step['carrying'],
            'action': step['action'],
            'reward': step['reward'],
        }
        for step in worst['trajectory']
    ]
    return {
        'map': worst['map'],
        'seed': worst['seed'],
        'success': worst['success'],
        'steps': worst['steps'],
        'total_reward': worst['total_reward'],
        'trajectory': trace,
    }


def _random_grid(rng, height, width, density):
    """Sinh bản đồ ngẫu nhiên có đường S→P→G. Dùng để kiểm tra agent không
    phụ thuộc 3 bản đồ công khai (giảng viên chấm thêm bản đồ ẩn)."""
    from collections import deque

    def reachable(grid, a, b):
        seen, queue = {a}, deque([a])
        while queue:
            r, c = queue.popleft()
            if (r, c) == b:
                return True
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                if 0 <= n[0] < height and 0 <= n[1] < width and grid[n[0]][n[1]] != '#' and n not in seen:
                    seen.add(n)
                    queue.append(n)
        return False

    while True:
        cells = [['#' if rng.random() < density else '.' for _ in range(width)] for _ in range(height)]
        s, p, g = rng.sample([(r, c) for r in range(height) for c in range(width)], 3)
        for (r, c), ch in zip((s, p, g), 'SPG'):
            cells[r][c] = ch
        grid = [''.join(row) for row in cells]
        if reachable(grid, s, p) and reachable(grid, p, g):
            return grid


RANDOM_CONFIGS = (
    # (cao, rộng, mật độ tường, slip, max_steps)
    (8, 8, 0.20, 0.2, 100),
    (8, 8, 0.25, 0.3, 100),
    (12, 12, 0.20, 0.2, 150),
    (20, 20, 0.20, 0.2, 200),
)


def _random_maps(n_maps=20, seeds=range(5), gen_seed=2026):
    """Mỗi cấu hình: n_maps bản đồ ngẫu nhiên × len(seeds) seed cho mỗi agent.
    Đo luôn thời gian reset() của value iteration (chi phí tính toán)."""
    import random
    import time

    rng = random.Random(gen_seed)
    rows = []
    for height, width, density, slip, max_steps in RANDOM_CONFIGS:
        grids = [_random_grid(rng, height, width, density) for _ in range(n_maps)]
        block = {
            'size': f'{height}x{width}', 'wall_density': density,
            'slip': slip, 'max_steps': max_steps,
            'episodes': n_maps * len(seeds),
        }
        for label, cls in AGENTS:
            succ, rewards, steps, reset_ms = 0, [], [], []
            for grid in grids:
                for seed in seeds:
                    env = Warehouse('random', seed=seed, grid=grid,
                                    config=Config(slip_probability=slip, max_steps=max_steps))
                    obs = env.reset()
                    agent = cls()
                    t0 = time.perf_counter()
                    agent.reset(obs)
                    reset_ms.append((time.perf_counter() - t0) * 1000)
                    info = {'success': False}
                    while not env.done:
                        obs, _r, _d, info = env.step(agent.act(obs))
                    succ += info['success']
                    rewards.append(env.total_reward)
                    steps.append(env.steps)
            block[label] = {
                'success_rate': round(succ / block['episodes'], 4),
                'mean_reward': round(statistics.mean(rewards), 3),
                'mean_steps': round(statistics.mean(steps), 2),
                'mean_reset_ms': round(statistics.mean(reset_ms), 2),
            }
        rows.append(block)
    return rows


def _line(label, block):
    succ = block['mean_steps_successful']
    succ_txt = 'n/a' if succ is None else f'{succ:.2f}'
    return (
        f"{label:18} success={block['success_rate'] * 100:5.1f}%  "
        f"reward={block['mean_reward']:8.3f}  "
        f"steps={block['mean_steps']:6.2f}  "
        f"steps_ok={succ_txt}"
    )


def main():
    _check_model()
    RESULTS.mkdir(parents=True, exist_ok=True)
    comparison = {}
    for label, cls in AGENTS:
        report = evaluate(cls, seeds=SEEDS, slip_probability=SLIP_MAIN)
        comparison[label] = _public(report)
    sweep = []
    for slip in SLIP_SWEEP:
        for label, cls in AGENTS:
            report = evaluate(cls, seeds=SEEDS, slip_probability=slip)
            sweep.append({'agent': label, 'slip': slip, **_public(report)})
    cases = {
        'value_iteration_slip_0_2': _worst(Agent, SLIP_MAIN, SEEDS),
        'baseline_slip_0_2': _worst(BaselineAgent, SLIP_MAIN, SEEDS),
        'value_iteration_slip_0_5': _worst(Agent, 0.5, SEEDS),
    }
    payload = {
        'seeds': SEEDS,
        'maps': list(MAPS),
        'comparison_slip_0_2': comparison,
        'slip_sweep': [
            {
                'agent': row['agent'],
                'slip': row['slip'],
                'success_rate': row['success_rate'],
                'mean_reward': row['mean_reward'],
                'mean_steps': row['mean_steps'],
                'mean_steps_successful': row['mean_steps_successful'],
                'per_map': row['per_map'],
            }
            for row in sweep
        ],
        'case_studies': cases,
        'collisions': {
            'slip_0_2': {label: _collisions(cls, SLIP_MAIN, SEEDS) for label, cls in AGENTS},
            'slip_0_5': {label: _collisions(cls, 0.5, SEEDS) for label, cls in AGENTS},
        },
        'failure_probe': _failure_probe(0.6),
        'random_maps': _random_maps(),
    }
    (RESULTS / 'summary.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf8'
    )
    lines = [
        'Smart Warehouse experiments',
        'Command equivalent: python evaluate.py --agent agent.py --seeds 10 --slip 0.2',
        'Seeds 0..9, maps warehouse_a/b/c. Model checked against core.environment.',
        '',
        '=== slip 0.2, 30 episodes ===',
    ]
    for label, _cls in AGENTS:
        block = comparison[label]
        lines.append(_line(label, block))
        for name, per in block['per_map'].items():
            lines.append('  ' + _line(name, per))
        lines.append('')
    lines.append('=== slip sweep, 30 episodes each ===')
    for row in payload['slip_sweep']:
        lines.append(_line(f"{row['agent']} slip={row['slip']}", row))
    lines.append('')
    lines.append('=== lowest-reward episodes ===')
    for name, case in cases.items():
        lines.append(
            f"{name}: map={case['map']} seed={case['seed']} "
            f"success={case['success']} steps={case['steps']} reward={case['total_reward']}"
        )
    lines.append('')
    lines.append('=== collisions (stay-in-place) ===')
    for slip_name, block in payload['collisions'].items():
        for label, stats in block.items():
            lines.append(
                f"{slip_name} {label}: {stats['collisions']} hits / {stats['steps']} steps "
                f"({stats['collisions_per_episode']} per episode)"
            )
    probe = payload['failure_probe']
    lines.append('')
    lines.append(
        f"=== failure probe slip={probe['slip']} ({probe['episodes']} episodes, value iteration) ==="
    )
    if not probe['failures']:
        lines.append('none')
    for fail in probe['failures']:
        lines.append(
            f"fail map={fail['map']} seed={fail['seed']} steps={fail['steps']} reward={fail['total_reward']}"
        )
    lines.append('')
    lines.append('=== random maps (20 maps x 5 seeds per config, generator seed 2026) ===')
    for block in payload['random_maps']:
        head = (f"{block['size']} walls={block['wall_density']} slip={block['slip']} "
                f"max_steps={block['max_steps']}")
        for label, _cls in AGENTS:
            st = block[label]
            lines.append(
                f"{head} {label:16} success={st['success_rate'] * 100:5.1f}% "
                f"reward={st['mean_reward']:7.3f} steps={st['mean_steps']:6.2f} "
                f"reset={st['mean_reset_ms']:.2f} ms"
            )
    text = '\n'.join(lines) + '\n'
    (RESULTS / 'summary.txt').write_text(text, encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
