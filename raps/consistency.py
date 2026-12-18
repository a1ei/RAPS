"""The same adjacency rule is used during generation and in archive checks."""


def agree(previous, current):
    return current is not None and previous == current


def valid_pair(previous, current):
    return previous is not None and current is not None
