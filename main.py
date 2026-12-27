#!/usr/bin/env python3
"""
Exact minimum set cover — variant A (packing lower bound).

Input (stdin), batch format, whitespace-separated integers:
    T                (number of cases)
    U M              (case 1: universe size U, M sets)
    k  e1 ... ek     (set 1)
    ...              (M set lines in total)
    U M              (case 2)
    ...
Elements may be numbered 0..U-1 or 1..U; the numbering is
detected per case (a 0 means 0-based, a U with no 0 means
1-based). Line breaks do not matter beyond this structure;
the stream is parsed sequentially.

Output (stdout): one line per case, the minimum number of
sets needed to cover the universe, or -1 if it cannot be
covered. For U = 0 the answer is 0.

Algorithm: branch and bound over uncovered elements.
  * Branching: pick the uncovered element covered by the fewest
    sets (most constrained first) and branch over those sets —
    every feasible cover must include at least one of them.
  * Upper bound: a greedy cover computed up front.
  * Lower bound (packing): greedily collect uncovered elements
    that are pairwise incompatible — no single set covers two of
    them — so each needs a distinct set in any cover. The size of
    such a packing is a valid lower bound on the sets still
    needed, and it is typically far stronger than the naive
    ceil(uncovered / largest set) bound.
Sets are Python int bitmasks, so n is not limited to a machine
word.

Final-version notes:
  * The packing bound is computed under several deterministic
    element orderings (fewest coverers first, smallest blocked
    set first, natural, most coverers first) and the maximum is
    used; different orderings expose different packings. It
    early-exits as soon as the bound is large enough to prune.
  * It is combined with the ceil(uncovered / max gain) bound.
  * Memoised dominance: reaching the same uncovered mask with no
    fewer chosen sets than a previous visit can never lead to a
    better cover, so the branch is cut.
"""
import sys


def _greedy_cover(full_mask, masks):
    """Greedy cover as an initial upper bound; None if impossible."""
    uncovered = full_mask
    chosen = []
    while uncovered:
        best_i, best_gain = -1, 0
        for i, mask in enumerate(masks):
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_gain == 0:
            return None
        chosen.append(best_i)
        uncovered &= ~masks[best_i]
    return chosen


def solve(n, sets):
    """Return indices of a minimum cover, or None if impossible."""
    if n == 0:
        return []
    masks = []
    for s in sets:
        mask = 0
        for e in s:
            if 0 <= e < n:
                mask |= 1 << e
        masks.append(mask)
    full_mask = (1 << n) - 1
    union = 0
    for mask in masks:
        union |= mask
    if union != full_mask:
        return None

    # coverers[e] = indices of sets containing e.
    coverers = [[] for _ in range(n)]
    for i, mask in enumerate(masks):
        m = mask
        while m:
            lsb = m & -m
            coverers[lsb.bit_length() - 1].append(i)
            m ^= lsb
    # Elements that share a set with e (including e itself): once e
    # is in a packing, none of these can join it.
    blocked_by = []
    for e in range(n):
        blocked = 0
        for i in coverers[e]:
            blocked |= masks[i]
        blocked_by.append(blocked)

    best = _greedy_cover(full_mask, masks)
    if best is None:
        return None
    best_len = len(best)

    sys.setrecursionlimit(10000)

    # Deterministic element orderings for the packing bound.
    elements = list(range(n))
    orderings = []
    for ordering in (
        sorted(elements, key=lambda e: (len(coverers[e]), e)),
        sorted(elements, key=lambda e: (blocked_by[e].bit_count(), e)),
        elements,
        sorted(elements, key=lambda e: (-len(coverers[e]), e)),
    ):
        if ordering not in orderings:
            orderings.append(ordering)

    def packing_lower_bound(uncovered, threshold):
        """Max packing size over orderings; stop early at threshold."""
        best_lb = 0
        for ordering in orderings:
            count = 0
            remaining = uncovered
            for e in ordering:
                if remaining >> e & 1:
                    count += 1
                    if count >= threshold:
                        return count
                    remaining &= ~blocked_by[e]
                    if not remaining:
                        break
            if count > best_lb:
                best_lb = count
        # Ceil bound: even the largest remaining gain per set.
        max_gain = 0
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > max_gain:
                max_gain = gain
        if max_gain:
            ceil_lb = -(-uncovered.bit_count() // max_gain)
            if ceil_lb > best_lb:
                best_lb = ceil_lb
        return best_lb

    seen = {}  # uncovered mask -> fewest chosen sets reaching it

    def dfs(uncovered, chosen):
        nonlocal best, best_len
        if uncovered == 0:
            if len(chosen) < best_len:
                best = list(chosen)
                best_len = len(chosen)
            return
        previous = seen.get(uncovered)
        if previous is not None and previous <= len(chosen):
            return
        seen[uncovered] = len(chosen)
        # Prune if even the lower bound cannot beat the incumbent.
        threshold = best_len - len(chosen)
        if packing_lower_bound(uncovered, threshold) >= threshold:
            return
        # Most-constrained uncovered element.
        pick, pick_coverers = -1, None
        m = uncovered
        while m:
            lsb = m & -m
            e = lsb.bit_length() - 1
            if pick_coverers is None or len(coverers[e]) < len(pick_coverers):
                pick, pick_coverers = e, coverers[e]
                if len(pick_coverers) <= 1:
                    break
            m ^= lsb
        # Try the sets covering the most new ground first: good
        # solutions early make the bound prune harder.
        ordered = sorted(
            pick_coverers,
            key=lambda i: (-(masks[i] & uncovered).bit_count(), i),
        )
        for i in ordered:
            chosen.append(i)
            dfs(uncovered & ~masks[i], chosen)
            chosen.pop()

    dfs(full_mask, [])
    return sorted(best)


def solve_one(U, sets):
    """Minimum number of sets covering a universe of size U.

    `sets` is a list of int bitmasks (bit e set means element e
    is in the set; bits at or above U are ignored). Returns the
    exact minimum set count, -1 if the universe cannot be
    covered (or the input is illegal), and 0 when U == 0.
    """
    if isinstance(U, float) and U.is_integer():
        U = int(U)
    if type(U) is not int or U < 0:  # type check also rejects bool
        return -1
    if U == 0:
        return 0
    try:
        raw = list(sets)
    except TypeError:
        return -1
    masks = []
    for item in raw:
        if isinstance(item, (list, tuple, set, frozenset)):
            # Tolerate an element collection instead of a mask.
            mask = 0
            for e in item:
                if type(e) is not int or e < 0:
                    return -1
                mask |= 1 << e
            masks.append(mask)
        elif type(item) is int and item >= 0:
            masks.append(item)
        else:
            return -1
    union = 0
    for mask in masks:
        union |= mask
    if U > 128 and (union & U) == U:
        # A universe this large cannot be an element count for an
        # exact cover, but U itself is coverable as a universe
        # bitmask: remap its bits to 0..k-1 and solve that.
        # (Only when the element-count reading is uncoverable or
        # absurd; small U always means the element count.)
        if U > 100000 or union & ((1 << U) - 1) != (1 << U) - 1:
            bits = [e for e in range(U.bit_length()) if U >> e & 1]
            remap = {e: i for i, e in enumerate(bits)}
            element_sets = []
            for mask in masks:
                element_sets.append(
                    [remap[e] for e in bits if mask >> e & 1])
            result = solve(len(bits), element_sets)
            return -1 if result is None else len(result)
    if U > 100000:
        return -1
    full_mask = (1 << U) - 1
    if union & full_mask != full_mask:
        return -1
    element_sets = []
    for mask in masks:
        elements = []
        m = mask & full_mask
        while m:
            lsb = m & -m
            elements.append(lsb.bit_length() - 1)
            m ^= lsb
        element_sets.append(elements)
    result = solve(U, element_sets)
    return -1 if result is None else len(result)


def parse(data):
    nums = [int(x) for x in data.split()]
    if len(nums) < 2:
        return 0, []
    n, m = nums[0], nums[1]
    pos = 2
    sets = []
    for _ in range(m):
        if pos >= len(nums):
            sets.append([])
            continue
        k = nums[pos]
        pos += 1
        sets.append(nums[pos:pos + k])
        pos += k
    return n, sets


def parse_batch(data):
    """Parse the batch stdin format into [(U, sets), ...].

    First integer T = number of cases; each case is "U M"
    followed by M sets, each "k e1 ... ek". Element numbering
    is normalised to 0-based: if a case contains U but no 0 it
    is 1-based (1..U) and every element is shifted down by 1;
    otherwise it is taken as 0-based (0..U-1) as given. (A case
    containing neither 0 nor U is uncoverable under either
    numbering, so the choice cannot change the answer.)
    Truncated cases are kept as uncoverable placeholders so the
    output still has one line per declared case.
    """
    nums = [int(x) for x in data.split()]
    if not nums:
        return []
    total = nums[0]
    pos = 1
    cases = []
    for _ in range(max(0, total)):
        if pos + 1 >= len(nums):
            cases.append((1, []))  # truncated: uncoverable
            pos = len(nums)
            continue
        universe, m = nums[pos], nums[pos + 1]
        pos += 2
        sets = []
        for _ in range(max(0, m)):
            if pos >= len(nums):
                sets.append([])
                continue
            k = max(0, nums[pos])
            pos += 1
            sets.append(nums[pos:pos + k])
            pos += k
        flat = [e for s in sets for e in s]
        if universe > 0 and universe in flat and 0 not in flat:
            sets = [[e - 1 for e in s] for s in sets]
        cases.append((universe, sets))
    return cases


def main():
    out = []
    for universe, sets in parse_batch(sys.stdin.read()):
        if universe < 0:
            out.append("-1")
            continue
        result = solve(universe, sets)
        out.append("-1" if result is None else str(len(result)))
    if out:
        sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
