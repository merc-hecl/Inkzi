import argparse
import shutil
from pathlib import Path

import numpy as np

from inkzi.config import CacheConfig, read_config, yaml_text
from inkzi.sampling_plan import fingerprint

from . import epoch_sampling as sampling
from .epoch_cache import CACHE_FORMATS, read_json, verified_epoch
from .parquet import save_json
from .trajectory_encoder import Encoder, Raw
from .unit_cache import ROW

ASSETS = ["text-conditions.npz", "text-vocab.json", "writers.json"]
VOCAB = "direct-curve.json"


def encode_blocks(encoder, ids, mat, shifts, stream, config):
    if not len(ids):
        return np.empty(0, dtype="<u2")
    sizes = []
    for i in range(0, len(ids), config.encode_batch):
        block = slice(i, i + config.encode_batch)
        ink, lens = encoder.encode(
            ids[block], mat[block], None if shifts is None else shifts[block]
        )
        if lens.max() >= config.max_strokes:
            raise ValueError("Context exceeded")
        if stream is not None:
            ink.tofile(stream)
        sizes.append(lens)
    return np.concatenate(sizes)


def finish_epoch(folder, e, rows, cohorts, clean, synthetic):
    rows["ink"] = np.cumsum(rows["strokes"]) - rows["strokes"]
    rows.tofile(folder / "rows.bin")
    cohorts.tofile(folder / "cohorts.bin")
    rows["strokes"].astype("<u2").tofile(folder / "lengths.bin")
    stats = {}
    for i, name in enumerate(sampling.names):
        ls = rows["strokes"][cohorts == i]
        stats[name] = {
            "samples": len(ls),
            "targets": int(ls.sum()) + len(ls),
            "longest": int(ls.max()) + 1 if len(ls) else 0,
        }
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": fingerprint(p)}
        for p in sorted(folder.iterdir())
    }
    total = int(rows["strokes"].sum()) + len(rows)
    save_json(
        folder / "manifest.json",
        {
            "epoch": e,
            "all_units": True,
            "atomic_only": False,
            "rows": len(rows),
            "targets": total,
            "cohorts": stats,
            "original": clean,
            "augmented": len(rows) - synthetic - clean,
            "synthetic": synthetic,
            "max_strokes": int(rows["strokes"].max()) + 1,
            "max_text": int(rows["bytes"].max()) + 1,
            "files": files,
        },
    )
    return {
        "rows": len(rows),
        "targets": total,
        "synthetic": synthetic,
        "sha256": fingerprint(folder / "manifest.json"),
    }


def build_epoch(e, encoders, table, payload, plan, src, mix, dest, config):
    budget = config.mixed.clear_targets
    mat = np.concatenate(list(sampling.transforms(plan, e - 1, config)))
    clean = int((mat == sampling.identity).all(1).sum())
    results = {}
    for model, enc in encoders.items():
        folder = dest / model / f"epoch-{e}"
        folder.mkdir()
        with (folder / "ink.bin").open("wb") as stream:
            lengths = encode_blocks(enc, src, mat, None, stream, config)
            if model == "clear":
                # Freeze the selection before re-encoding the same rows with Flow.
                sel = np.arange(len(mix["units"]))
                if budget is not None:
                    candidates = encode_blocks(
                        enc, mix["units"], mix["matrices"], mix["offsets"], None, config
                    )
                    sel = sampling.choose_lengths(
                        candidates.astype("i4") + 1,
                        budget - len(src) - int(lengths.sum()),
                    )
                units = mix["units"][sel]
                shifts = mix["offsets"][sel]
                matrices = mix["matrices"][sel]
            extra = encode_blocks(enc, units, matrices, shifts, stream, config)
        np.savez(
            folder / "mixed.npz",
            units=units,
            offsets=shifts,
            patterns=mix["patterns"][sel],
            templates=mix["templates"],
            candidates=sel,
        )
        with (folder / "matrices.bin").open("wb") as f:
            mat.tofile(f)
            matrices.tofile(f)
        n = len(src)
        rows = np.empty(n + len(sel), dtype=ROW)
        rows[:n] = table[src]
        tail = rows[n:]
        valid = units >= 0
        tail["bytes"] = valid.sum(1)
        tail["text"] = len(payload) + np.cumsum(tail["bytes"]) - tail["bytes"]
        tail["kind"] = 4
        tail["writer"] = table["writer"][units[:, 0]]
        rows["strokes"][:n] = lengths
        rows["strokes"][n:] = extra
        with (folder / "text.bin").open("wb") as f:
            payload.tofile(f)
            payload[table["text"][units[valid]]].tofile(f)
        cats = np.r_[plan["cohorts"][src], np.full(len(sel), 12, dtype="u1")]
        if int(rows["bytes"].max()) + 1 > config.max_text:
            raise ValueError("样本文本超过 max_text")
        results[model] = finish_epoch(folder, e, rows, cats, clean, len(sel))
        if (
            model == "clear"
            and budget is not None
            and results[model]["targets"] != budget
        ):
            raise ValueError("Wrong exposure budget")
        print(e, model, results[model], flush=True)
    return results


def check_epoch(e, encoders, plan, src, mix, caches, config):
    mat = np.concatenate(list(sampling.transforms(plan, e - 1, config)))
    expected = (
        np.arange(len(mix["units"])) if config.mixed.clear_targets is None else None
    )
    for model, enc in encoders.items():
        cache = caches[model]
        folder, desc = verified_epoch(cache, read_json(cache / "manifest.json"), e)
        if (
            model == "clear"
            and config.mixed.clear_targets is not None
            and desc["targets"] != config.mixed.clear_targets
        ):
            raise ValueError("Clear target count mismatch")
        data = np.load(folder / "mixed.npz")
        sel = data["candidates"]
        if expected is None:
            expected = sel
        elif not np.array_equal(sel, expected):
            raise ValueError("Mixed sample selection mismatch")
        transform = np.memmap(folder / "matrices.bin", "<f4", "r").reshape(-1, 6)
        if not np.array_equal(mat, transform[: len(src)]) or not np.array_equal(
            mix["matrices"][sel], transform[len(src) :]
        ):
            raise ValueError("Transforms differ")
        for k in ["units", "offsets", "patterns"]:
            if not np.array_equal(mix[k][sel], data[k]):
                raise ValueError(f"Mixed sample mismatch at {k}")
        cats = np.fromfile(folder / "cohorts.bin", "u1")
        rows = np.memmap(folder / "rows.bin", ROW, "r")
        ink = np.memmap(folder / "ink.bin", "<u2", "r")
        checked = 0
        for k in range(len(sampling.names)):
            ix = np.flatnonzero(cats == k)
            if not len(ix):
                continue
            idx = ix[np.linspace(0, len(ix) - 1, min(5, len(ix)), dtype=int)]
            checked += len(idx)
            if k == 12:
                ids = data["units"][idx - len(src)]
                shifts = data["offsets"][idx - len(src)]
            else:
                ids = src[idx]
                shifts = None
            z, l = enc.encode(ids, transform[idx], shifts)
            saved = np.concatenate(
                [
                    ink[int(r["ink"]) : int(r["ink"]) + int(r["strokes"])]
                    for r in rows[idx]
                ]
            )
            if not np.array_equal(l, rows[idx]["strokes"]) or not np.array_equal(
                z, saved
            ):
                raise ValueError(f"Re-encoding mismatch: {model} {e} {k}")
        print(
            model,
            e,
            len(rows),
            f"transforms and mixed samples checked, {checked} sequences re-encoded",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=Path("data/prepared"))
    parser.add_argument("--clear", type=Path)
    parser.add_argument("--flow", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/cache"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = parser.parse_args()
    try:
        config = read_config(CacheConfig, "cache.yml", a.config, a.set)
    except ValueError as error:
        parser.error(str(error))
    if not __debug__:
        raise RuntimeError("Dataset validation requires assertions")
    full = a.pool
    raw = Raw(full / "raw")
    source_sha = fingerprint(full / "raw/index.json")
    holdouts = full / "holdouts.json"
    base = full / "cache"
    if raw.source != fingerprint(base / "manifest.json"):
        raise ValueError("Raw pool mismatch")
    meta = read_json(base / "manifest.json")
    if meta["format"] != "inkzi-pool-v1":
        raise ValueError("Expected output of tools/prepare.sh")
    for k, expected in meta["inputs"].items():
        if fingerprint(full / k) != expected:
            raise ValueError(full / k)
    for k, entry in meta["files"].items():
        if fingerprint(base / k) != entry["sha256"]:
            raise ValueError(base / k)
    table = np.memmap(base / "rows.bin", ROW, "r")
    payload = np.memmap(base / "text.bin", "<u2", "r")
    if len(table) != len(raw):
        raise ValueError("Source length mismatch")
    plan = sampling.make_plan(full, table, payload, config)
    src = np.repeat(np.arange(len(table), dtype="<i4"), plan["repeats"])
    banned = {sampling.key(label) for label in read_json(holdouts)["labels"]}
    caches = {}
    for model in ("clear", "flow"):
        vocab = getattr(a, model)
        source = a.out / model if a.check else (vocab or Path("data/vocab") / model)
        caches[model] = source
        fit = read_json(source / "fit.json")
        if a.check and vocab and read_json(vocab / "fit.json") != fit:
            raise ValueError(f"Cache vocabulary differs from {vocab}")
        if (
            fit["rows"] != len(raw)
            or fit["source"] != source_sha
            or fit["codec"] != fingerprint(source / VOCAB)
        ):
            raise ValueError(f"Vocabulary mismatch: {source}")
        if a.check:
            manifest = read_json(source / "manifest.json")
            if (
                manifest["raw_sha256"] != source_sha
                or manifest["settings"]["epochs"] != config.variants
            ):
                raise ValueError(f"Cache mismatch: {source}")
            for name, expected in manifest["files"].items():
                if fingerprint(source / name) != expected:
                    raise ValueError(source / name)
    a.out.mkdir(exist_ok=a.check, parents=True)
    encoders = {}
    for model, source in caches.items():
        encoders[model] = Encoder(
            model, raw, a.out, read_json(source / VOCAB), config.threads
        )
        if a.check:
            stored = np.load(source / "sampling-plan.npz")
            if any(not np.array_equal(v, stored[k]) for k, v in plan.items()):
                raise ValueError("Sampling plan mismatch")
        else:
            dest = a.out / model
            dest.mkdir()
            (dest / "cache.yml").write_text(
                yaml_text(config.model_dump()), encoding="utf-8"
            )
            np.savez(dest / "sampling-plan.npz", **plan)
            for k in ASSETS:
                shutil.copyfile(base / k, dest / k)
            for name in [VOCAB, "fit.json"]:
                shutil.copyfile(source / name, dest / name)
    epochs = []
    for e, mix in enumerate(
        sampling.candidates(full, raw, table, payload, plan, banned, config), 1
    ):
        if a.check:
            check_epoch(e, encoders, plan, src, mix, caches, config)
        else:
            epochs.append(
                build_epoch(e, encoders, table, payload, plan, src, mix, a.out, config)
            )
    if a.check:
        return
    for model in caches:
        dest = a.out / model
        summary = [r[model] for r in epochs]
        budgets = [r["targets"] for r in summary]
        settings = {
            "seed": config.seed,
            "epochs": config.variants,
            "targets_per_epoch": budgets,
            "max_text": config.max_text,
            "max_strokes": config.max_strokes,
            "cohorts": sampling.names,
            **config.augmentation.model_dump(),
            "grid": 48 if model == "clear" else 96,
        }
        files = {
            k: fingerprint(dest / k)
            for k in ASSETS + [VOCAB, "fit.json", "sampling-plan.npz", "cache.yml"]
        }
        save_json(
            dest / "manifest.json",
            {
                "format": CACHE_FORMATS[model],
                "settings": settings,
                "files": files,
                "epochs": summary,
                "raw_sha256": source_sha,
                "holdouts_sha256": fingerprint(holdouts),
                "pool_sha256": raw.source,
            },
        )


if __name__ == "__main__":
    main()
