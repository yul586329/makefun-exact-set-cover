#!/usr/bin/env python3
"""
Tests for exact set cover, variant A (packing lower bound).

Input format under test (stdin, whitespace-separated integers):
    n m
    k1 e...e     set 0 has k1 elements (0-based, in [0, n))
    k2 e...e     set 1
    ...
Output: minimum set count on line 1, the chosen set indices on
line 2, or -1 alone when covering is impossible.

Correctness is checked against brute-force enumeration over all
subsets of sets on many random small instances, plus hand-built
edge cases and a CLI round-trip.
"""
import itertools
import random
import subprocess
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from main import solve


def brute_force(n, sets):
    universe = set(range(n))
    for r in range(len(sets) + 1):
        for combo in itertools.combinations(range(len(sets)), r):
            covered = set()
            for i in combo:
                covered |= set(sets[i])
            if covered >= universe:
                return r
    return None


def check(n, sets):
    result = solve(n, sets)
    expected = brute_force(n, sets)
    if expected is None:
        assert result is None, (n, sets, result)
        return
    assert result is not None, (n, sets)
    assert len(result) == expected, (n, sets, result, expected)
    assert len(set(result)) == len(result), "duplicate set index"
    covered = set()
    for i in result:
        assert 0 <= i < len(sets)
        covered |= set(sets[i])
    assert covered >= set(range(n)), (n, sets, result)


def main():
    # Edge cases.
    check(0, [])                       # empty universe
    check(0, [[], []])                 # empty universe, empty sets
    check(1, [[0]])                    # single element
    check(3, [[0, 1, 2]])              # one set covers all
    check(3, [[0], [1]])               # impossible: 2 uncovered
    check(4, [[0, 1], [2, 3], [0, 1, 2, 3], []])  # empty set present
    check(6, [[0, 1, 2], [3, 4, 5], [0, 3], [1, 4], [2, 5]])
    # Classic greedy trap: greedy takes the big set first and needs
    # 3 sets; the optimum is 2.
    check(6, [[0, 1, 2, 3], [0, 1, 4], [2, 3, 5], [4], [5]])

    # Random small instances vs brute force.
    rng = random.Random(20261227)
    trials = 0
    for _ in range(300):
        n = rng.randint(0, 11)
        m = rng.randint(0, 14)
        sets = []
        for _ in range(m):
            sets.append([e for e in range(n) if rng.random() < 0.35])
        check(n, sets)
        trials += 1
    # Denser instances (more overlap, harder packing bounds).
    for _ in range(150):
        n = rng.randint(6, 12)
        m = rng.randint(8, 16)
        sets = []
        for _ in range(m):
            sets.append([e for e in range(n) if rng.random() < 0.55])
        check(n, sets)
        trials += 1

    # CLI round-trip.
    here = __file__.rsplit("/", 1)[0]
    proc = subprocess.run(
        [sys.executable, here + "/main.py"],
        input="6 5\n4 0 1 2 3\n3 0 1 4\n3 2 3 5\n1 4\n1 5\n",
        capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert lines[0] == "2", proc.stdout
    assert sorted(int(x) for x in lines[1].split()) == [1, 2]

    proc = subprocess.run(
        [sys.executable, here + "/main.py"],
        input="3 2\n1 0\n1 1\n",
        capture_output=True, text=True, timeout=30)
    assert proc.stdout.strip() == "-1"

    print(f"set-cover-a: all tests passed ({trials} random instances "
          "matched brute force)")


if __name__ == "__main__":
    main()
