"""Bản đồ bổ sung để kiểm thử agent ngoài 3 bản đồ công khai.

Không sửa core/: các bản đồ ở đây được truyền vào Warehouse(grid=...) nên luật
di chuyển và thưởng vẫn là của giảng viên.

Gồm hai phần:
- HANDCRAFTED: bản đồ thiết kế tay, mỗi bản đồ nhắm một tình huống khó
  (hành lang hẹp, ngõ cụt, xoắn ốc, P nằm trong hốc, bản đồ lớn...).
- random_maps(n, seed): sinh n bản đồ ngẫu nhiên, luôn có đường S→P→G.

Chạy kiểm tra nhanh:  python extra_maps.py
"""
from collections import deque
import random

HANDCRAFTED = {
    # Hai hành lang rộng 1 ô, hai bên là tường: trượt là va.
    'corridor': [
        'S#......',
        '.#.####.',
        '.#.#..#.',
        '.#.#P.#.',
        '.#.##.#.',
        '.#....#.',
        '.######.',
        '.......G',
    ],
    # Đường zíc zắc: phải đổi hướng nhiều lần.
    'zigzag': [
        'S.......',
        '######..',
        '........',
        '..######',
        '........',
        '######..',
        '........',
        'P.....G.',
    ],
    # Xoắn ốc: G nằm sâu bên trong.
    'spiral': [
        'S.......',
        '#######.',
        'P.....#.',
        '.####.#.',
        '.#G...#.',
        '.######.',
        '........',
        '........',
    ],
    # P nằm trong hốc cụt, vào và ra cùng một lối.
    'dead_end_pickup': [
        'S...#...',
        '.##.#.#.',
        '.#P.#.#.',
        '.####.#.',
        '......#.',
        '.####.#.',
        '......#.',
        '#####..G',
    ],
    # Phòng trống, không tường: kiểm tra trường hợp dễ nhất.
    'open_room': [
        'S.......',
        '........',
        '........',
        '...P....',
        '........',
        '........',
        '........',
        '.......G',
    ],
    # Hai phòng nối bằng một cửa hẹp ở giữa.
    'two_rooms': [
        'S...#...',
        '....#...',
        '....#.P.',
        '........',
        '....#...',
        '....#...',
        '....#...',
        'G...#...',
    ],
    # Nhiều cột tường rải rác như kệ hàng.
    'shelves': [
        'S.......',
        '.#.#.#.#',
        '........',
        '#.#.#.#.',
        '.......P',
        '.#.#.#.#',
        '........',
        'G.#.#.#.',
    ],
    # S, P, G ở ba góc, đường đi dài.
    'far_corners': [
        'S..#....',
        '.#.#.##.',
        '.#...#..',
        '.####.#.',
        '......#.',
        '.#.####.',
        '.#......',
        'G#....#P',
    ],
    # Bản đồ 10x10 dạng mê cung.
    'maze_10': [
        'S.#.......',
        '.##.#####.',
        '....#...#.',
        '###.#.#.#.',
        '#...#.#...',
        '#.###.###.',
        '#.....#P#.',
        '#####.#.#.',
        '......#...',
        'G######.##',
    ],
    # Bản đồ 12x12 kho lớn nhiều dãy kệ.
    'warehouse_12': [
        'S...........',
        '.##.##.##.#.',
        '.##.##.##.#.',
        '............',
        '.##.##.##.##',
        '.##.##.##.##',
        '..........P.',
        '##.##.##.##.',
        '##.##.##.##.',
        '............',
        '.#.##.##.##.',
        '.#.........G',
    ],
}


def _reachable(grid, a, b):
    height, width = len(grid), len(grid[0])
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


def shortest_path(grid, a, b):
    """Độ dài đường ngắn nhất a→b (không trượt), None nếu không có đường."""
    height, width = len(grid), len(grid[0])
    dist, queue = {a: 0}, deque([a])
    while queue:
        r, c = queue.popleft()
        if (r, c) == b:
            return dist[(r, c)]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < height and 0 <= n[1] < width and grid[n[0]][n[1]] != '#' and n not in dist:
                dist[n] = dist[(r, c)] + 1
                queue.append(n)
    return None


def find(grid, ch):
    return next((r, c) for r, row in enumerate(grid) for c, x in enumerate(row) if x == ch)


def is_valid(grid):
    """Đúng 1 S, 1 P, 1 G, hình chữ nhật, và có đường S→P→G."""
    if not grid or any(len(row) != len(grid[0]) for row in grid):
        return False
    text = ''.join(grid)
    if any(text.count(ch) != 1 for ch in 'SPG'):
        return False
    s, p, g = find(grid, 'S'), find(grid, 'P'), find(grid, 'G')
    return _reachable(grid, s, p) and _reachable(grid, p, g)


def random_map(rng, height=8, width=8, density=0.2):
    """Một bản đồ ngẫu nhiên hợp lệ."""
    while True:
        cells = [['#' if rng.random() < density else '.' for _ in range(width)] for _ in range(height)]
        s, p, g = rng.sample([(r, c) for r in range(height) for c in range(width)], 3)
        for (r, c), ch in zip((s, p, g), 'SPG'):
            cells[r][c] = ch
        grid = [''.join(row) for row in cells]
        if is_valid(grid):
            return grid


def random_maps(n=30, seed=2026, sizes=((8, 8), (10, 10), (12, 12)), densities=(0.15, 0.2, 0.25)):
    """n bản đồ ngẫu nhiên, xoay vòng kích thước và mật độ tường. Tái lập được theo seed."""
    rng = random.Random(seed)
    maps = {}
    for i in range(n):
        height, width = sizes[i % len(sizes)]
        density = densities[(i // len(sizes)) % len(densities)]
        maps[f'random_{i:02d}_{height}x{width}'] = random_map(rng, height, width, density)
    return maps


def all_maps(n_random=30, seed=2026):
    maps = dict(HANDCRAFTED)
    maps.update(random_maps(n_random, seed))
    return maps


if __name__ == '__main__':
    for name, grid in HANDCRAFTED.items():
        s, p, g = find(grid, 'S'), find(grid, 'P'), find(grid, 'G')
        ok = is_valid(grid)
        sp = shortest_path(grid, s, p)
        pg = shortest_path(grid, p, g)
        print(f'{name:16} {len(grid)}x{len(grid[0])} valid={ok} shortest S->P->G = '
              f'{sp} + {pg} = {sp + pg if ok else None}')
        if not ok:
            raise SystemExit(f'Bản đồ {name} không hợp lệ')
    print(f'{len(random_maps())} bản đồ ngẫu nhiên hợp lệ')
