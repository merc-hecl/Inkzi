import numpy as np

from .stroke_bpe import DOWN, UP


def encode_anchors(tokens, vocabulary):
    """Convert padded grid-walk rows to packed anchor tokens without changing any drawn moves."""
    if np.any(tokens < 0) or np.any(tokens > vocabulary.pad):
        raise ValueError("anchor encoding expects original Stroke BPE tokens")
    down, up = tokens == DOWN, tokens == UP
    pen = (down.astype(np.int8) - up).cumsum(axis=1, dtype=np.int16)
    if (not down.any(axis=1).all() or np.any((pen < 0) | (pen > 1)) or np.any(pen[:, -1])
            or np.any((pen > 0) & (tokens == vocabulary.pad))):
        raise ValueError("anchor encoding requires complete, non-overlapping pen strokes")
    keep = (pen > 0) | up
    positions = vocabulary.deltas[tokens].cumsum(axis=1)[down]
    numbers = np.where(positions >= 0, 2 * positions, -2 * positions - 1)
    radix = vocabulary.anchor_radix
    digits = np.ones_like(numbers, dtype=np.int32)
    rest = numbers // radix
    while rest.any():
        digits += rest > 0
        rest //= radix

    width = keep.astype(np.int32)
    width[down] += digits.sum(1)
    end = width.cumsum(axis=None, dtype=np.int64).reshape(tokens.shape)
    packed = np.empty(end[-1, -1], dtype=np.uint16)
    packed[end[keep] - 1] = tokens[keep]

    start = end[down] - width[down]
    for dim, first in enumerate((vocabulary.anchor_x_first, vocabulary.anchor_y_first)):
        number = numbers[:, dim].copy()
        for place in range(int(digits[:, dim].max())):
            valid = digits[:, dim] > place
            packed[start[valid] + place] = first + number[valid] % radix
            number //= radix
        start += digits[:, dim]

    return packed, np.diff(end[:, -1], prepend=0), int(digits.max())


def axis_value(digits, radix):
    value = 0
    for digit in reversed(digits):
        value = value * radix + digit
    return value // 2 if value % 2 == 0 else -(value // 2) - 1


def anchor_strokes(tokens, vocabulary):
    xs, ys, motions, paths = [], [], [], []
    origin = None
    valid = True
    radix = vocabulary.anchor_radix
    first_x, first_y = vocabulary.anchor_x_first, vocabulary.anchor_y_first

    def path():
        if not motions:
            return origin[None, :] * vocabulary.grid
        movement = vocabulary.deltas[np.concatenate(motions)].cumsum(axis=0)
        return np.vstack((origin, movement + origin)) * vocabulary.grid

    for token in tokens:
        token = int(token)
        if first_x <= token < first_y and origin is None and not ys and len(xs) < 5:
            xs.append(token - first_x)
        elif first_y <= token < vocabulary.size and origin is None and xs and len(ys) < 5:
            ys.append(token - first_y)
        elif token == DOWN and origin is None and xs and ys:
            origin = np.array([axis_value(xs, radix), axis_value(ys, radix)], dtype=np.int64)
            xs, ys = [], []
        elif token == UP and origin is not None:
            paths.append(path())
            origin, motions = None, []
        elif 0 <= token < vocabulary.pad and token not in (DOWN, UP) and origin is not None:
            motions.append(vocabulary.instructions[token])
        else:
            valid = False
            break
    if origin is not None:
        paths.append(path())
        valid = False
    return paths, bool(paths) and valid and not (xs or ys)
