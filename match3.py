"""___"""

import numpy as np
from dataclasses import dataclass

EMPTY, BOX = -2, -1

@dataclass
class Level:
    height: int = 8
    width: int = 8
    n_colors: int = 5
    moves: int = 25
    target: int = 20
    box_density: float = 0.1
    layout_seed: int = 0

"""def find_matches_loop(b):
    H, W = b.shape
    m = np.zeros((H, W), dtype=bool) #starting False for every cell
    for y in range(H):
        for x in range(W-2):
            if b[y,x] >= 0 and b[y,x] == b[y,x+1] == b[y,x+2]:
                m[y, x:x+3] = True
    for x in range(W):
        for y in range(H-2):
            if b[y, x] >= 0 and b[y,x] == b[y+1,x] == b[y+2,x]:
                m[y:y+3,x] = True
    return m
"""

def find_matches(b):
    m = np.zeros((b.shape), dtype=bool)
    valid = b>= 0
    h = valid[:, :-2] & (b[:, :-2] == b[:, 1:-1]) & (b[:, 1:-1] == b[:, 2:])
    v = valid[:-2, :] & (b[:-2, :] == b[1:-1, :]) & (b[1:-1, :] == b[2:, :])
    for k in range(3):
        m[:, k:k + h.shape[1]] |= h
        m[k:k + v.shape[0], :] |= v
    return m

def neighbors(m):
    H, W = m.shape
    near = np.zeros((H,W), dtype=bool)
    for y in range(H):
        for x in range(W):
            if m[y, x]:
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # alt, üst, sağ, sol
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        near[ny, nx] = True
    return near

class Game:
    def __init__(self, level:Level, rng: np.random.Generator):
        self.L, self.rng= level, rng #rng => yukarıdan düşecek yeni taşların rengini belirliyor.
        self.board = self._initialboard()
        self.moves_left = level.moves
        self.collected = 0
        self.stuck = False
        if not self.valid_moves():
            self._shuffle()

    def _initialboard(self):
        L = self.L
        r = np.random.default_rng(L.layout_seed) #random generator which is specific for the level.

        b = r.integers(0, L.n_colors, (L.height, L.width)) #board

        m = find_matches(b)
        while m.any():
            b[m] = r.integers(0, L.n_colors, m.sum())
            m = find_matches(b) #current board

        b[r.random(b.shape) < L.box_density] = BOX
        return b

    def boxes_left(self):
        return int((self.board == BOX).sum())

    def won(self):
        return self.collected >= self.L.target and self.boxes_left() == 0

    def over(self):
        return self.won() or self.moves_left <= 0 or self.stuck

    def valid_moves(self):
        b = self.board
        out = []
        H, W = b.shape
        for y in range(H):
            for x in range(W):
                for dy, dx in((0,1), (1,0)):
                    y2, x2 = y + dy, x + dx

                    if y2 >= H or x2 >= W:
                        continue
                    if b[y, x] < 0 or b[y2, x2] < 0:
                        continue
                    if b[y, x] == b[y2, x2]:
                        continue

                    c = b.copy()
                    c[y, x], c[y2, x2] = c[y2, x2], c[y, x]
                    if find_matches(c).any():
                        out.append((y, x, y2, x2))
        return out

    def immediate_gain(self, mv):
        b = self.board.copy()
        y, x, y2, x2 = mv
        b[y, x], b[y2, x2] = b[y2, x2], b[y, x]
        m = find_matches(b)

        if self.collected < self.L.target:
            reds = int((m & (b == 0)).sum())
        else:
            reds = 0

        near = neighbors(m)
        boxes = int((near & (b == BOX)).sum())

        return reds + 3 * boxes + 0.1 * m.sum()

    def play(self, mv):
        y, x, y2, x2 = mv
        b = self.board

        b[y, x], b[y2, x2] = b[y2, x2], b[y, x]
        self.moves_left -= 1

        m = find_matches(b)
        while m.any():
            self.collected += int((m & (b == 0)).sum())
            near = neighbors(m)
            b[near & (b == BOX)] = EMPTY
            b[m] = EMPTY
            self._gravity_refill()
            m = find_matches(b)

        if not self.valid_moves():
            self._shuffle()

    def _gravity_refill(self):
        b = self.board
        H, W = b.shape
        for x in range(W):
            column = b[:, x]
            kept = column[column != EMPTY]
            missing = H - len(kept)
            new = self.rng.integers(0, self.L.n_colors, missing)
            b[:, x] = np.concatenate([new, kept])

    def board_is_playable(self):
        return not find_matches(self.board).any() and len(self.valid_moves()) > 0

    def _shuffle(self):
        b = self.board
        tiles = b[b >=0]
        for _ in range(100):
            self.rng.shuffle(tiles)
            b[b >= 0] = tiles
            if self.board_is_playable():
                self.stuck = False
                return

        for _ in range(100):
            b[b >= 0] = self.rng.integers(0, self.L.n_colors, int((b >= 0).sum()))
            if self.board_is_playable():
                self.stuck = False
                return

        self.stuck = True

def random_bot(game):
    moves = game.valid_moves()
    i = game.rng.integers(len(moves))     # 0 ile len-1 arası rastgele bir sayı
    return moves[i]

def greedy_bot(game, eps=0.15):
    moves = game.valid_moves()

    if game.rng.random() < eps:
        return moves[game.rng.integers(len(moves))]

    gains = np.array([game.immediate_gain(m) for m in moves])

    best = np.flatnonzero(gains == gains.max())
    return moves[game.rng.choice(best)]

def simulate(level, bot=greedy_bot, n_runs=20, seed=0):
    wins = 0
    moves_used = []
    for i in range(n_runs):
        g = Game(level, np.random.default_rng(seed * 10_000 + i))
        while not g.over():
            g.play(bot(g))
        wins += g.won()
        moves_used.append(level.moves - g.moves_left)
    return wins / n_runs, float(np.mean(moves_used))

















