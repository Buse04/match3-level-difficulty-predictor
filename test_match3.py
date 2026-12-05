"""
Tests for match3.py. Run with:  python test_match3.py
Each test prints OK or stops with an error that says what went wrong.
"""
import numpy as np
from match3 import (Level, Game, find_matches, neighbors,
                    random_bot, greedy_bot, simulate, EMPTY, BOX)

REF_LEVEL = Level(height=6, width=7, moves=15, target=10)


def find_matches_loop(b):
    """Slow but obvious version, used as the reference."""
    H, W = b.shape
    m = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W - 2):
            if b[y, x] >= 0 and b[y, x] == b[y, x + 1] == b[y, x + 2]:
                m[y, x:x + 3] = True
    for x in range(W):
        for y in range(H - 2):
            if b[y, x] >= 0 and b[y, x] == b[y + 1, x] == b[y + 2, x]:
                m[y:y + 3, x] = True
    return m


def test_find_matches():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        b = rng.integers(-1, 4, (6, 7))          # random board, boxes included
        assert (find_matches(b) == find_matches_loop(b)).all(), "NumPy and loop versions disagree"
    # three boxes in a row must NOT count as a match
    assert not find_matches(np.array([[BOX, BOX, BOX, 1]])).any(), "boxes matched each other"
    print("OK  find_matches agrees with the loop version on 1,000 random boards")


def test_neighbors():
    m = np.zeros((4, 4), dtype=bool)
    m[1, 0:3] = True                              # horizontal triple in row 1
    expected = np.array([[1, 1, 1, 0],
                         [1, 1, 1, 1],
                         [1, 1, 1, 0],
                         [0, 0, 0, 0]], dtype=bool)
    assert (neighbors(m) == expected).all(), "neighbors marked the wrong cells"
    # a match on the left edge must not wrap around to the right edge
    m = np.zeros((3, 4), dtype=bool); m[0:3, 0] = True
    assert not neighbors(m)[:, 3].any(), "neighbors wrapped around the board edge"
    print("OK  neighbors marks the right cells and respects the edges")


def test_initial_board():
    for seed in range(50):
        g = Game(Level(layout_seed=seed), np.random.default_rng(seed))
        assert not find_matches(g.board).any(), f"seed {seed}: board starts with a match"
        assert g.valid_moves() or g.stuck, f"seed {seed}: no moves but not marked stuck"
    # same layout_seed -> same starting board, whatever the game rng
    a = Game(REF_LEVEL, np.random.default_rng(1)).board
    b = Game(REF_LEVEL, np.random.default_rng(999)).board
    assert (a == b).all(), "same level gave two different starting boards"
    print("OK  starting boards have no matches and depend only on layout_seed")


def test_valid_moves():
    g = Game(REF_LEVEL, np.random.default_rng(1))
    before = g.board.copy()
    moves = g.valid_moves()
    assert (g.board == before).all(), "valid_moves changed the board"
    assert len(moves) == 4, f"expected 4 valid moves on the reference level, got {len(moves)}"
    for (y, x, y2, x2) in moves:
        c = g.board.copy()
        c[y, x], c[y2, x2] = c[y2, x2], c[y, x]
        assert find_matches(c).any(), f"move {(y, x, y2, x2)} does not create a match"
    has_horizontal = any(y == y2 for (y, x, y2, x2) in moves)
    assert has_horizontal, "no horizontal moves found (check the y2/x2 indices)"
    print("OK  valid_moves finds 4 moves, all real, horizontal ones included")


def test_immediate_gain():
    g = Game(REF_LEVEL, np.random.default_rng(1))
    before = g.board.copy()
    gains = {mv: round(g.immediate_gain(mv), 2) for mv in g.valid_moves()}
    assert (g.board == before).all(), "immediate_gain changed the board"
    expected = {(1, 5, 2, 5): 3.3, (2, 1, 2, 2): 0.3, (2, 4, 2, 5): 6.3, (5, 3, 5, 4): 3.3}
    assert gains == expected, f"gains differ:\n  got      {gains}\n  expected {expected}"
    assert min(gains.values()) >= 0.3, "a valid move scored below 0.3"
    print("OK  immediate_gain gives the expected scores and leaves the board alone")


def test_gravity_refill():
    g = Game(REF_LEVEL, np.random.default_rng(1))
    g.board = np.array([[3, EMPTY, 4],
                        [EMPTY, 1, EMPTY],
                        [1, EMPTY, 0],
                        [2, 2, 3]])
    g._gravity_refill()
    assert not (g.board == EMPTY).any(), "gaps left after refill"
    assert list(g.board[1:, 0]) == [3, 1, 2], "column 0: old tiles not kept in order at the bottom"
    assert list(g.board[2:, 1]) == [1, 2], "column 1: old tiles not kept in order at the bottom"
    print("OK  gravity_refill fills every gap and keeps tiles in order")


def test_shuffle():
    # all tiles the same color: plain shuffling can never work,
    # so this forces the second stage (new colors)
    g = Game(Level(height=4, width=4, n_colors=5), np.random.default_rng(0))
    g.board = np.zeros((4, 4), dtype=int)
    g.board[0, 0] = BOX
    g._shuffle()
    assert g.board[0, 0] == BOX, "shuffle moved a box"
    assert g.stuck or (not find_matches(g.board).any() and g.valid_moves()), \
        "shuffle returned an unplayable board without marking it stuck"
    print("OK  shuffle (both stages) keeps boxes in place and leaves a playable board")


def test_full_game():
    for seed in range(20):
        g = Game(REF_LEVEL, np.random.default_rng(seed))
        while not g.over():
            g.play(greedy_bot(g))
            assert not (g.board == EMPTY).any(), "gaps left on the board after a move"
            assert g.moves_left >= 0, "moves_left went negative"
        assert g.won() or g.moves_left == 0 or g.stuck, "game ended for no reason"
    print("OK  20 full games play to the end without errors")


def test_bots():
    greedy, _ = simulate(REF_LEVEL, greedy_bot, n_runs=100)
    rand, _ = simulate(REF_LEVEL, random_bot, n_runs=100)
    print(f"    greedy wins {greedy:.0%}, random wins {rand:.0%}")
    assert greedy > rand + 0.15, "greedy is not clearly better than random"
    again, _ = simulate(REF_LEVEL, greedy_bot, n_runs=100)
    assert again == greedy, "same seed gave a different result: simulate is not reproducible"
    print("OK  greedy clearly beats random, and results are reproducible")


if __name__ == "__main__":
    test_find_matches()
    test_neighbors()
    test_initial_board()
    test_valid_moves()
    test_immediate_gain()
    test_gravity_refill()
    test_shuffle()
    test_full_game()
    test_bots()
    print("\nAll tests passed.")
