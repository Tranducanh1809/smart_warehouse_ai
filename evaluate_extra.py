"""Chấm agent trên các bản đồ bổ sung (TODO: nhóm tự viết).

Gợi ý: nạp map từ extra_maps.py, chạy Warehouse(name, seed=..., grid=grid, config=...)
với Agent, ghi kết quả vào results/.
"""
"""Chấm agent trên các bản đồ bổ sung trong extra_maps.py.

    python evaluate_extra.py                    # 10 map thiết kế + 30 map ngẫu nhiên, slip 0.2, 10 seed
    python evaluate_extra.py --slip 0.3 --seeds 20 --random 50
    python evaluate_extra.py --only corridor spiral

Kết quả ghi vào results/extra_maps.json và results/extra_maps.txt.
Dùng cùng Warehouse của core/ (không sửa engine), chỉ thay bản đồ.
"""
import argparse
import json
import statistics
from pathlib import Path

from agent import Agent
from baseline_agent import BaselineAgent
from core.environment import Config, Warehouse
from extra_maps import HANDCRAFTED, all_maps, find, shortest_path

ROOT = Path(__file__).resolve().parent
AGENTS = (('baseline_bfs', BaselineAgent), ('value_iteration', Agent))


def run(cls, name, grid, seed, slip, max_steps):
    env = Warehouse(name, seed=seed, grid=grid,
                    config=Config(slip_probability=slip, max_steps=max_steps))
    obs = env.reset()
    agent = cls()
    agent.reset(obs)
    info = {'success': False}
    while not env.done:
        obs, _r, _d, info = env.step(agent.act(obs))
    return {'success': bool(info['success']), 'steps': env.steps, 'reward': round(env.total_reward, 3)}


def summarize(rows):
    ok = [r['steps'] for r in rows if r['success']]
    return {
        'episodes': len(rows),
        'success_rate': round(sum(r['success'] for r in rows) / len(rows), 4),
        'mean_reward': round(statistics.mean(r['reward'] for r in rows), 3),
        'mean_steps': round(statistics.mean(r['steps'] for r in rows), 2),
        'mean_steps_successful': round(statistics.mean(ok), 2) if ok else None,
    }


def main():
    p = argparse.ArgumentParser(description='Chấm agent trên bản đồ bổ sung')
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--slip', type=float, default=0.2)
    p.add_argument('--max-steps', type=int, default=100)
    p.add_argument('--random', type=int, default=30, help='Số bản đồ ngẫu nhiên')
    p.add_argument('--map-seed', type=int, default=2026, help='Seed của bộ sinh bản đồ')
    p.add_argument('--only', nargs='+', default=None, help='Chỉ chạy các bản đồ có tên này')
    args = p.parse_args()

    maps = all_maps(args.random, args.map_seed)
    if args.only:
        maps = {k: v for k, v in maps.items() if k in args.only}
        if not maps:
            p.error('Không có bản đồ nào khớp --only')

    per_map, pooled = {}, {label: [] for label, _ in AGENTS}
    lines = [f'slip={args.slip} seeds=0..{args.seeds - 1} max_steps={args.max_steps} '
             f'maps={len(maps)} ({len([m for m in maps if m in HANDCRAFTED])} thiết kế tay)', '']
    header = f"{'map':22} {'size':6} {'ngắn nhất':>9} | {'BFS succ':>8} {'BFS rew':>8} | {'VI succ':>8} {'VI rew':>8} {'VI steps':>8}"
    lines += [header, '-' * len(header)]
    for name, grid in maps.items():
        s, pk, g = find(grid, 'S'), find(grid, 'P'), find(grid, 'G')
        opt = shortest_path(grid, s, pk) + shortest_path(grid, pk, g)
        entry = {'size': f'{len(grid)}x{len(grid[0])}', 'shortest_path': opt, 'grid': grid}
        for label, cls in AGENTS:
            rows = [run(cls, name, grid, seed, args.slip, args.max_steps) for seed in range(args.seeds)]
            pooled[label] += rows
            entry[label] = summarize(rows)
            entry[label]['failures'] = [seed for seed, r in enumerate(rows) if not r['success']]
        per_map[name] = entry
        b, v = entry['baseline_bfs'], entry['value_iteration']
        lines.append(f"{name:22} {entry['size']:6} {opt:9d} | {b['success_rate'] * 100:7.0f}% {b['mean_reward']:8.2f} | "
                     f"{v['success_rate'] * 100:7.0f}% {v['mean_reward']:8.2f} {v['mean_steps']:8.1f}")

    total = {label: summarize(rows) for label, rows in pooled.items()}
    lines += ['', '=== Tổng hợp ===']
    for label, st in total.items():
        lines.append(f"{label:16} episodes={st['episodes']} success={st['success_rate'] * 100:.1f}% "
                     f"reward={st['mean_reward']:.3f} steps={st['mean_steps']:.2f} "
                     f"steps_ok={st['mean_steps_successful']}")
    fails = {n: e['value_iteration']['failures'] for n, e in per_map.items() if e['value_iteration']['failures']}
    lines.append('')
    lines.append('Value iteration thất bại: ' + (', '.join(f'{n} seed {s}' for n, s in fails.items()) if fails else 'không có'))

    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'extra_maps.json').write_text(json.dumps({
        'slip': args.slip, 'seeds': list(range(args.seeds)), 'max_steps': args.max_steps,
        'map_seed': args.map_seed, 'total': total, 'per_map': per_map,
    }, indent=2, ensure_ascii=False), encoding='utf8')
    text = '\n'.join(lines) + '\n'
    (out / 'extra_maps.txt').write_text(text, encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
