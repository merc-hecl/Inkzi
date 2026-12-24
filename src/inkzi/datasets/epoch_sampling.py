import re
from unicodedata import normalize

import numpy as np

from .epoch_cache import read_json as read
from .text_conditions import TextVocabulary

names = [
    "han",
    "en_word",
    "zh_short",
    "en_short",
    "zh_line",
    "en_line",
    "std_shared",
    "std_new",
    "latin",
    "digit",
    "symbol",
    "mixed_real",
    "mixed_synth",
]
identity = np.array([1, 0, 0, 1, 0, 0], "<f4")


def make_plan(full, table, payload, config):
    base = full / "cache"
    v = TextVocabulary(np.load(base / "text-conditions.npz")["codepoints"])
    chars = {j - 1: chr(c) for c, j in v.lookup.items()}
    cohorts = np.fromfile(base / "cohorts.bin", "u1")
    counts = np.ones(len(table), dtype="i4")
    lines = config.line_repeats
    rng = np.random.default_rng(lines.seed)
    for code, rate in [(4, lines.chinese), (5, lines.english)]:
        ids = np.flatnonzero(cohorts == code)
        extra = round(rate * len(ids)) - int(rate) * len(ids)
        counts[ids] = int(rate)
        counts[rng.permutation(ids)[:extra]] += 1
    mapping = np.zeros(v.size, "u1")
    for i, c in chars.items():
        mapping[i] = (
            8
            if c.isascii() and c.isalpha()
            else 9
            if c.isascii() and c.isdigit()
            else 10
        )
    sel = np.flatnonzero((cohorts == 0) & (table["kind"] == 5))
    cohorts[sel] = mapping[payload[table["text"][sel]]]
    new = read(full / "standard.json")["new"]
    st = np.flatnonzero(cohorts == 6)
    cohorts[st[np.isin(payload[table["text"][st]], [v.lookup[c] - 1 for c in new])]] = 7
    for j in np.flatnonzero(cohorts == 4):
        a = int(table["text"][j])
        label = "".join(chars[q] for q in payload[a : a + int(table["bytes"][j])])
        if re.search("[A-Za-z]", label) and re.search("[一-鿿]", label):
            cohorts[j] = 11
    for i, name in enumerate(names[:-1]):
        m = getattr(config.repeats, name)
        if m is not None:
            counts[cohorts == i] = m
    if not counts.any():
        raise ValueError("需保留至少一组基础样本")
    for j, n in enumerate(names[:-1]):
        sel = cohorts == j
        print(
            n,
            sel.sum(),
            counts[sel].sum(),
        )
    return {
        "cohorts": cohorts,
        "repeats": counts,
        "clean_epoch": np.random.default_rng(config.seed).integers(
            0, config.variants, len(table), dtype="u1"
        ),
    }


def matrices(rng, n, lines, aug):
    z = rng.uniform(-1.0, 1.0, (6, n))
    a = z[0] * np.deg2rad(np.where(lines, aug.line_rotation, aug.rotation))
    c, s = np.cos(a), np.sin(a)
    dx, dy = np.exp(z[1:3] * aug.log_stretch)
    h = z[3] * aug.shear
    return np.stack(
        [
            c * dx,
            (h * c - s) * dx,
            s * dy,
            (h * s + c) * dy,
            z[4] * aug.translation,
            z[5] * aug.translation,
        ],
        axis=1,
    ).astype("<f4")


def key(s):
    return "".join(normalize("NFKC", s).casefold().split())


def geometry(raw, limit):
    xy, so, ro = raw.xy, raw.so, raw.ro
    left = []
    right = []
    for i in range(0, limit, 32768):
        ix = so[ro[i : min(limit, i + 32768) + 1]]
        x = xy[ix[0] : ix[-1], 0]
        left.append(np.minimum.reduceat(x, ix[:-1] - ix[0]))
        right.append(np.maximum.reduceat(x, ix[:-1] - ix[0]))
    return np.concatenate(left), np.concatenate(right)


def choose(src, labels, w, categories, rng, writer_count):
    rows = np.flatnonzero(np.isin(labels, list(categories)))
    order = rows[np.argsort(src["writer"][rows], kind="stable")]
    starts = np.searchsorted(src["writer"][order], np.arange(writer_count + 1))
    size = np.diff(starts)
    available = size[w] > 0
    out = np.full(len(w), -1, dtype=np.int32)
    ww = w[available]
    out[available] = order[starts[ww] + rng.integers(size[ww])]
    return out


def candidates(full, raw, table, payload, plan, banned, config):
    meta = read(full / "cache/manifest.json")
    v = TextVocabulary(np.load(full / "cache/text-conditions.npz")["codepoints"])
    chars = {j - 1: chr(c) for c, j in v.lookup.items()}
    n = int(meta["pot_rows"])
    src = table[:n]
    writers = np.unique(src["writer"])
    assert np.all(src["bytes"] == 1)
    assert np.all(np.isin(plan["cohorts"][:n], [0, 8, 9, 10]))
    alphabet = np.array([chars.get(i, "") for i in range(v.size)], dtype="<U1")
    labels = alphabet[payload[src["text"]]]
    left, right = geometry(raw, n)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    good = (right - left < 1.8) & (right - left >= 0)
    labels[~good] = ""
    sets = {
        "H": [c for c in chars.values() if "一" <= c <= "鿿"],
        "L": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        "D": "0123456789",
        "S": ":-+/#=",
    }
    templates = [
        "HSL",
        "LSH",
        "HSLD",
        "LDSH",
        "HHSL",
        "LSHH",
        "HSLL",
        "LLSH",
        "H(L)",
        "L(H)",
    ]
    for e in range(config.variants):
        rng = np.random.default_rng([config.seed, e, 2])
        count = config.mixed.candidates
        if count is None:
            count = round(plan["repeats"].sum() * config.mixed.candidate_rate)
        w = writers[rng.integers(len(writers), size=count)]
        patterns = rng.integers(len(templates), size=count)
        tags = np.array([list(t.ljust(4)) for t in templates])[patterns]
        ids = np.full((count, 4), -1, "<i4")
        for tag, s in {**sets, "(": "(", ")": ")"}.items():
            pick = np.where(tags == tag)
            ids[pick] = choose(src, labels, w[pick[0]], s, rng, int(writers[-1]) + 1)
        valid = ids >= 0
        complete = np.all(valid == (tags != " "), axis=1)
        assert np.all((src["writer"][ids] == w[:, None]) | ~valid)
        texts = np.where(valid, labels[ids], "")
        words = ["".join(t) for t in texts.tolist()]
        ok = np.fromiter((key(t) not in banned for t in words), bool)
        ok &= complete
        ok &= ~np.any(
            (ids[:, :, None] == ids[:, None, :])
            & np.triu(np.ones((4, 4), dtype=bool), 1),
            axis=(1, 2),
        )
        ids = ids[ok]
        patterns = patterns[ok]
        w = w[ok]
        gaps = rng.uniform(config.mixed.min_gap, config.mixed.max_gap, ids.shape)
        widths = right[ids] - left[ids]
        offset = (
            np.c_[np.zeros(len(ids)), np.cumsum((widths + gaps)[:, :-1], axis=1)]
            - left[ids]
        ).astype("<f4")
        offset[ids < 0] = 0
        m = matrices(rng, len(ids), False, config.augmentation)
        yield {
            "units": ids,
            "offsets": offset,
            "matrices": m,
            "patterns": patterns,
            "templates": np.asarray(templates),
        }


def transforms(plan, epoch, config):
    counts = plan["repeats"]
    cohorts = plan["cohorts"]
    clean = plan["clean_epoch"]
    rng = np.random.default_rng([config.seed, epoch, 1])
    cuts = np.searchsorted(counts.cumsum(), np.arange(0, int(counts.sum()), 24576))
    for a, b in zip(cuts, np.r_[cuts[1:], len(counts)]):
        ids = np.repeat(np.arange(a, b, dtype="i4"), counts[a:b])
        m = matrices(
            rng, len(ids), np.isin(cohorts[ids], [4, 5, 11]), config.augmentation
        )
        keep = (counts[a:b] > 0) & ((counts[a:b] > 1) | (clean[a:b] == epoch))
        m[(counts[a:b].cumsum() - counts[a:b])[keep]] = identity
        yield m


def choose_lengths(costs, goal):
    acc = np.cumsum(costs, dtype=np.int64)
    if goal == 0:
        return np.empty(0, dtype=np.int64)
    if goal < 0 or not len(acc) or acc[-1] < goal:
        raise ValueError(
            "混合候选无法满足目标预算，请调整 mixed.candidates 或将 mixed.clear_targets 设为 null"
        )
    stop = np.searchsorted(acc, goal)
    if acc[stop] == goal:
        return np.arange(stop + 1)
    for j in range(stop, max(-1, stop - 4), -1):
        last = np.flatnonzero(costs[j:] == goal - (acc[j - 1] if j else 0))
        if len(last):
            return np.r_[np.arange(j), j + last[0]]
    raise ValueError("无法精确凑齐预测目标数，可将 mixed.clear_targets 设为 null")
