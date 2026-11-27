"""Lesson 09: space. Schelling's segregation model on a grid.

Two groups, X and O. Each agent is happy when at least 30 % of its
neighbors are like it. Unhappy agents move to a random empty cell.

Run: uv run --no-project python learnings/20261125_simulation_basics_1/lessons/l09_space.py [wanted_share]
"""
import random
import sys

SIZE = 20
wanted = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30
rng = random.Random(1)
cells = ["X"] * 180 + ["O"] * 180 + ["."] * 40
rng.shuffle(cells)
grid = [cells[r * SIZE:(r + 1) * SIZE] for r in range(SIZE)]


def neighbors(r: int, c: int) -> list[str]:
    """The 8 cells around (r, c). The grid wraps around at the edges."""
    return [grid[(r + dr) % SIZE][(c + dc) % SIZE]
            for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def same_share(r: int, c: int) -> float:
    near = [n for n in neighbors(r, c) if n != "."]
    return sum(n == grid[r][c] for n in near) / len(near) if near else 1.0


def mean_same() -> float:
    shares = [same_share(r, c) for r in range(SIZE) for c in range(SIZE) if grid[r][c] != "."]
    return sum(shares) / len(shares)


def show(title: str) -> None:
    print(f"{title}: neighbors like me {mean_same():.0%}")
    for row in grid[:8]:                             # the first 8 rows are enough to see it
        print("   " + " ".join(row))


show("start")
for rnd in range(1, 101):
    unhappy = [(r, c) for r in range(SIZE) for c in range(SIZE)
               if grid[r][c] != "." and same_share(r, c) < wanted]
    if not unhappy:
        break
    rng.shuffle(unhappy)                             # lesson 08: shuffle the update order
    for r, c in unhappy:
        empty = [(er, ec) for er in range(SIZE) for ec in range(SIZE) if grid[er][ec] == "."]
        er, ec = rng.choice(empty)
        grid[er][ec], grid[r][c] = grid[r][c], "."
show(f"after {rnd} rounds (each agent wants {wanted:.0%})")
