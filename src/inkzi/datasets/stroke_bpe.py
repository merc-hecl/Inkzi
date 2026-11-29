import numpy as np


# Indexed by dx + 1, dy + 1. Token 0 is right, then clockwise in y-down coordinates.
DIRECTION_IDS = np.array([[5, 4, 3], [6, -1, 2], [7, 0, 1]], dtype=np.int16)
DOWN, UP, N_BASE = 8, 9, 10
ROW_END = -1
MAX_MERGES = np.iinfo(np.int16).max + 1 - N_BASE


def packed_moves(points, stroke_offsets, point_offsets, grid):
    """Encode each row as a grid walk starting at zero, followed by a row separator."""
    snapped = np.rint(points.astype(np.float32).astype(np.float64) / grid)
    if not np.isfinite(snapped).all() or np.max(np.abs(snapped)) > np.iinfo(np.int32).max:
        raise ValueError("ink coordinates exceed the stroke grid range")
    cells = snapped.astype(np.int64)
    row_points = point_offsets[stroke_offsets]
    previous = np.roll(cells, 1, axis=0)
    previous[row_points[:-1]] = 0
    delta = cells - previous
    distance = np.abs(delta).max(axis=1)

    first = point_offsets[:-1]
    last = point_offsets[1:] - 1
    row_last = row_points[1:] - 1
    length = distance.copy()
    length[first] += 1
    length[last] += 1
    length[row_last] += 1
    offsets = np.r_[0, np.cumsum(length)]
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("stroke instruction batch exceeds the Parquet offset limit")
    moves = np.empty(offsets[-1], dtype=np.int16)
    moves[offsets[first] + distance[first]] = DOWN
    moves[offsets[last + 1] - 1] = UP
    moves[offsets[row_last + 1] - 2] = UP
    moves[offsets[row_last + 1] - 1] = ROW_END

    segments = np.repeat(np.arange(len(delta)), distance)
    if len(segments):
        local_step = np.arange(len(segments)) - (np.cumsum(distance) - distance)[segments]
        full = distance[segments, None]
        widths = np.abs(delta[segments])
        # Round to the nearest minor-axis cell, keeping the lower magnitude at ties.
        at_start = (2 * local_step[:, None] * widths + full - 1) // (2 * full)
        at_end = (2 * (local_step[:, None] + 1) * widths + full - 1) // (2 * full)
        direction = (at_end - at_start) * np.sign(delta[segments])
        moves[offsets[segments] + local_step] = DIRECTION_IDS[direction[:, 0] + 1, direction[:, 1] + 1]
    return moves, offsets[row_points]


def non_overlapping(matches, adjacent):
    run_start = np.maximum.accumulate(np.where(np.r_[True, ~adjacent], np.arange(len(matches)), 0))
    return matches[(np.arange(len(matches)) - run_start) % 2 == 0]


def learn_merges(sequences, limit, min_count):
    if not sequences or not 0 <= limit <= MAX_MERGES or min_count < 1:
        raise ValueError("BPE requires training sequences, a valid merge limit and a positive minimum count")
    corpus = np.concatenate([np.r_[seq, ROW_END].astype(np.int16) for seq in sequences])
    merges = []
    for token in range(N_BASE, N_BASE + limit):
        left, right = corpus[:-1], corpus[1:]
        valid = (left >= 0) & (right >= 0)
        keys, counts = np.unique(left[valid].astype(np.int32) * token + right[valid], return_counts=True)
        if not len(keys) or counts.max() < min_count:
            break
        a, b = divmod(int(keys[counts.argmax()]), token)
        matches = np.flatnonzero((left == a) & (right == b))
        if a == b and len(matches) > 1:
            matches = non_overlapping(matches, np.diff(matches) == 1)
        merges.append([a, b, token])
        keep = np.ones(len(corpus), dtype=bool)
        keep[matches + 1] = False
        corpus[matches] = token
        corpus = corpus[keep]
    return merges, len(corpus) - len(sequences)


def validate_vocabulary(config):
    grid, merges = config["grid"], config["merges"]
    if not np.isfinite(grid) or grid <= 0 or len(merges) > MAX_MERGES or len(merges) != config["n_merges"]:
        raise ValueError("invalid Stroke BPE grid or merge count")
    for index, (left, right, token) in enumerate(merges, N_BASE):
        if not (0 <= left < index and 0 <= right < index and token == index):
            raise ValueError(f"invalid ranked merge at token {index}")
