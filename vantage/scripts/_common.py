"""Helpers shared by the command-line tools."""


def parse_seeds(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]."""
    out = []
    for part in str(text).split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out
