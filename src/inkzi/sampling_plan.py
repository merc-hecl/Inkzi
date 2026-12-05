"""Balance Han and other writing units while covering every training trajectory."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .datasets.token_cache import Vocabulary
from .datasets.unit_cache import ATOMIC, KINDS, UnitCache


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sampling_groups(path, cache_dir, row_count):
    """Expand exposure counts for the exact cache used to create the plan."""
    with np.load(path, allow_pickle=False) as stored:
        manifest_sha = stored["cache_manifest_sha256"].item()
        rows_sha = stored["row_index_sha256"].item()
        repeats = stored["repeats"]
    if manifest_sha != fingerprint(cache_dir / "manifest.json") or rows_sha != fingerprint(cache_dir / "rows.bin"):
        raise ValueError("the sampling plan belongs to a different training cache")
    if repeats.shape != (row_count,) or repeats.dtype != np.uint8 or (repeats == 0).any():
        raise ValueError("the sampling plan must give every cache row a positive uint8 repeat count")
    return np.repeat(np.arange(row_count, dtype=np.int32), repeats)[:, None]


def balanced_repeats(cache, word_exposures, seed):
    categories = cache.rows["kind"]
    if not cache.manifest.get("atomic_only") or not np.isin(categories, ATOMIC).all():
        raise ValueError("balancing requires a single-unit training cache")
    members = [np.flatnonzero(categories == kind) for kind in ATOMIC]
    han = len(members[0])
    if not han:
        raise ValueError("balancing requires Han training samples")

    targets = (han, word_exposures, han - word_exposures)
    repeats = np.empty(len(categories), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for kind, indices, target in zip(ATOMIC, members, targets, strict=True):
        if not len(indices) <= target <= 255 * len(indices):
            raise ValueError(f"{KINDS[kind]}: cannot distribute {target:,} exposures across {len(indices):,} rows")
        if len(indices):
            whole, extra = divmod(target, len(indices))
            repeats[indices] = whole
            if extra:
                repeats[rng.choice(indices, size=extra, replace=False)] += 1
    return repeats


def save_sampling_plan(out, cache_dir, repeats):
    cache_manifest = fingerprint(cache_dir / "manifest.json")
    row_index = fingerprint(cache_dir / "rows.bin")
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, prefix=out.name + ".", suffix=".part", delete=False) as temporary:
        part = Path(temporary.name)
    try:
        with part.open("wb") as stream:
            np.savez_compressed(stream, repeats=repeats, cache_manifest_sha256=cache_manifest,
                                row_index_sha256=row_index)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--vocab", required=True, type=Path)
    parser.add_argument("--word-exposures", required=True, type=int, help="Total word samples per epoch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path, help="Output sampling-plan.npz")
    args = parser.parse_args()
    try:
        cache = UnitCache(args.cache, Vocabulary(args.vocab.read_bytes()))
        repeats = balanced_repeats(cache, args.word_exposures, args.seed)
        save_sampling_plan(args.out, args.cache, repeats)
    except ValueError as error:
        parser.error(str(error))
    for kind in ATOMIC:
        exposure = repeats[cache.rows["kind"] == kind].sum()
        print(f"{KINDS[kind]}: {exposure:,} samples per epoch")
    print(f"{args.out}: {len(repeats):,} unique training trajectories")


if __name__ == "__main__":
    main()
