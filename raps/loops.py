"""Diagnostic only. This predicate never steers generation."""

from collections import Counter


def max_ngram_count(tokens: list[int], n: int) -> int:
    if len(tokens) < n:
        return 0
    counts: Counter[tuple[int, ...]] = Counter(
        tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
    )
    return max(counts.values(), default=0)


def has_repeated_ngram(tokens: list[int], n: int, threshold: int) -> bool:
    """Exact repeated n-gram test with rolling hashes only as a prefilter."""
    if len(tokens) < n + threshold - 1:
        return False
    mask = (1 << 64) - 1
    base = 1_000_003
    power = pow(base, n, 1 << 64)
    value = 0
    for token in tokens[:n]:
        value = (value * base + token + 1) & mask
    positions: dict[int, list[int]] = {value: [0]}
    for start in range(1, len(tokens) - n + 1):
        value = (value * base - (tokens[start - 1] + 1) * power + tokens[start + n - 1] + 1) & mask
        group = positions.setdefault(value, [])
        group.append(start)
        if len(group) >= threshold:
            exact: Counter[tuple[int, ...]] = Counter(tuple(tokens[pos : pos + n]) for pos in group)
            if max(exact.values(), default=0) >= threshold:
                return True
    return False


def strong_loop(tokens: list[int]) -> bool:
    tail = tokens[-1024:]
    return (
        max_ngram_count(tail, 30) >= 10
        or max_ngram_count(tail, 20) >= 20
        or has_repeated_ngram(tokens, 100, 10)
    )
