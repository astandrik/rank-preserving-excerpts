"""Standalone reference optimizer for one already ranked list. Standard library only.

A Menu's first cost belongs to its known unchanged document. Other indices are
proper excerpt choices. Scores are integers, with lower document IDs winning ties.
Access to expensive scores is confined to a callback receiving a batch of indices.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Key = tuple[int, int]
Probe = tuple[int, int]
Path = tuple[int, ...]


@dataclass(frozen=True)
class Menu:
    doc_id: int
    full_score: int
    costs: tuple[int, ...]


@dataclass(frozen=True)
class Certificate:
    lower: int
    upper: int
    witness: Path
    observed: tuple[tuple[int, int, int], ...]
    rounds: int
    status: str


def _check(items: Sequence[Menu], outside: Key) -> None:
    if not items or any(type(z) is not int for z in outside):
        raise ValueError("expected a nonempty list and an integer outside key")
    ids = [x.doc_id for x in items] + [-outside[1]]
    if len(set(ids)) != len(ids):
        raise ValueError("document IDs must be distinct")
    for x in items:
        if not x.costs or any(type(c) is not int or c <= 0 for c in x.costs):
            raise ValueError("a full option and positive integer costs are required")
        if type(x.full_score) is not int or type(x.doc_id) is not int:
            raise TypeError("fixed integer keys required")
    keys = [(x.full_score, -x.doc_id) for x in items] + [outside]
    if any(a <= b for a, b in zip(keys, keys[1:])):
        raise ValueError("the supplied full order is not feasible")


def _chain(items, outside, seen, optimistic):
    states = [(0, outside, ())]
    for i in range(len(items)-1, -1, -1):
        item = items[i]
        opts = [(item.full_score, item.costs[0], 0)]
        pending = []
        for j, c in enumerate(item.costs[1:], 1):
            if (i, j) in seen:
                opts.append((seen[i, j], c, j))
            else:
                pending.append((c, j))
        best = {}

        def add(cost, key, path):
            if cost not in best or key < best[cost][0]:
                best[cost] = (key, path)

        for score, price, j in opts:
            key = (score, -item.doc_id)
            for spent, head, path in states:
                if key > head:
                    add(spent+price, key, (j,)+path)
                    break
        if pending and optimistic:
            price, j = min(pending)
            for spent, (z, neg_id), path in states:
                key = (z+int(-item.doc_id <= neg_id), -item.doc_id)
                add(spent+price, key, (-j,)+path)
        states = []
        for spent in sorted(best):
            key, path = best[spent]
            if not states or key < states[-1][1]:
                states.append((spent, key, path))
    price, _, path = states[0]
    return price, path


def certify(items: Sequence[Menu], next_score: int, next_id: int,
            query: Callable[[tuple[Probe, ...]], Sequence[int]],
            budget: int | None = None) -> Certificate:
    """Request oracle scores until the optimum or a budget decision is certified.

    With a budget, status 'fits' means an available plan fits, and 'over'
    means every solution costs more. In 'over', the returned witness is a
    feasible, possibly expensive upper bound. With no budget status is 'optimal'.
    """
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("nonnegative integer budget required")
    outside = (next_score, -next_id)
    _check(items, outside)
    seen = {}
    rounds = 0
    while True:
        low, optimistic = _chain(items, outside, seen, True)
        high, witness = _chain(items, outside, seen, False)
        if (budget is None and low == high) or (budget is not None and (high <= budget or low > budget)):
            status = 'optimal' if budget is None else 'fits' if high <= budget else 'over'
            return Certificate(low, high, witness, tuple((i, j, v) for (i, j), v in seen.items()), rounds, status)
        batch = tuple((i, -j) for i, j in enumerate(optimistic) if j < 0)
        if not batch:
            raise RuntimeError("nonempty gap without an unqueried option")
        values = tuple(query(batch))
        if len(values) != len(batch) or not all(type(z) is int for z in values):
            raise ValueError("oracle must return exactly one integer per requested option, in order")
        seen.update(zip(batch, values))
        rounds += 1


def verify(items: Sequence[Menu], next_score: int, next_id: int, result: Certificate,
           budget: int | None = None) -> bool:
    """Verify the decision conditional on truthful measured scores. Makes no oracle calls."""
    outside = (next_score, -next_id)
    _check(items, outside)
    seen = {}
    for i, j, z in result.observed:
        if not (0 <= i < len(items) and 1 <= j < len(items[i].costs)):
            return False
        if (i, j) in seen or type(z) is not int:
            return False
        seen[i, j] = z
    low, _ = _chain(items, outside, seen, True)
    high, path = _chain(items, outside, seen, False)
    if (result.lower, result.upper, result.witness) != (low, high, path):
        return False
    if budget is None:
        return low == high and result.status == 'optimal'
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative integer budget required")
    return (high <= budget and result.status == 'fits') or (low > budget and result.status == 'over')


if __name__ == '__main__':
    menus = [Menu(1, 6, (6, 2, 3)), Menu(0, 4, (6, 1, 3)), Menu(2, 2, (6, 1))]
    scores = [[6, 6, 2], [4, 3, 4], [2, 6]]
    def reveal(batch):
        return [scores[i][j] for i, j in batch]
    answer = certify(menus, 0, 9, reveal)
    assert verify(menus, 0, 9, answer) and answer.lower == 9
    print(answer)
