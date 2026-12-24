import json
from types import SimpleNamespace

import numpy as np

from inkzi.datasets.text_conditions import load_conditions
from inkzi.datasets.token_cache import Vocabulary
from inkzi.datasets.unit_cache import ROW
from inkzi.sampling_plan import fingerprint
from inkzi.unit_batches import UnitBatches

CACHE_FORMATS = {"flow": "inkzi-curve3-epochs-v1", "clear": "inkzi-b3-epochs-v1"}


def read_json(path):
    return json.loads(path.read_bytes())


class EpochBatches(UnitBatches):
    def __init__(self, folder, manifest, settings, training):
        cache = SimpleNamespace(
            manifest=manifest,
            rows=np.memmap(folder / "rows.bin", mode="r", dtype=ROW),
            ink=np.memmap(folder / "ink.bin", mode="r", dtype="<u2"),
            text=np.memmap(folder / "text.bin", mode="r", dtype="<u2"),
        )
        self.cache = cache
        self.steps = training.steps_per_epoch
        self.groups = np.arange(len(cache.rows), dtype=np.int32).reshape(-1, 1)
        self.glyph_cache = None
        self.lengths = cache.rows["strokes"].astype("i4") + 1
        self.text_lengths = cache.rows["bytes"].astype("i4") + 1
        if (
            len(cache.rows) != manifest["rows"]
            or self.lengths.sum() != manifest["targets"]
            or len(cache.ink) + len(cache.rows) != self.lengths.sum()
        ):
            raise ValueError("Invalid epoch size")
        if (
            self.lengths.max() > settings["max_strokes"]
            or self.text_lengths.max() > settings["max_text"]
        ):
            raise ValueError("Context exceeded")

        count = training.samples_per_epoch or len(self.groups)
        if not self.steps <= count <= len(self.groups):
            raise ValueError(
                f"需要 steps_per_epoch ≤ samples_per_epoch ≤ {len(self.groups)}"
            )
        if count < len(self.groups):
            rng = np.random.default_rng([training.seed, manifest["epoch"]])
            indices = rng.choice(len(self.groups), count, replace=False)
            self.groups = self.groups[indices]
            self.lengths = self.lengths[indices]
            self.text_lengths = self.text_lengths[indices]

    def schedule(self, rng, token_budget):
        order = rng.permutation(len(self.groups)).astype(np.int32)
        order = order[np.argsort(self.lengths[order], kind="stable")]
        acc = np.cumsum(self.lengths[order])
        cuts = (
            np.searchsorted(
                acc, np.arange(1, self.steps, dtype="i8") * acc[-1] // self.steps
            )
            + 1
        )
        # A small subset may have several equal-token cuts inside one long sample.
        offsets = np.arange(1, self.steps)
        cuts = offsets + np.maximum.accumulate(
            np.clip(cuts - offsets, 0, len(order) - self.steps)
        )
        mass = np.diff(np.r_[0, acc[cuts - 1], acc[-1]])
        if mass.min() <= 0 or mass.max() > token_budget:
            raise ValueError("Invalid update budget")
        batches = np.split(order, cuts)
        return [batches[i] for i in rng.permutation(self.steps)]


def verified_epoch(folder, doc, e):
    r = doc["epochs"][e - 1]
    d = folder / f"epoch-{e}"
    if fingerprint(d / "manifest.json") != r["sha256"]:
        raise ValueError(d)
    desc = read_json(d / "manifest.json")
    for k, m in desc["files"].items():
        if fingerprint(d / k) != m["sha256"]:
            raise ValueError(d / k)
    if (
        desc["epoch"] != e
        or desc["targets"] != doc["settings"]["targets_per_epoch"][e - 1]
        or r["targets"] != desc["targets"]
    ):
        raise ValueError("Invalid epoch target count")
    return d, desc


def load(folder, model_id, training):
    doc = read_json(folder / "manifest.json")
    if doc["format"] != CACHE_FORMATS[model_id]:
        raise ValueError("Unexpected cache")
    for k, h in doc["files"].items():
        if fingerprint(folder / k) != h:
            raise ValueError(k)
    targets = doc["settings"]["targets_per_epoch"]
    if isinstance(targets, int):
        doc["settings"]["targets_per_epoch"] = [targets] * doc["settings"]["epochs"]
    count = doc["settings"]["epochs"]
    if (
        not count
        or len(doc["epochs"]) != count
        or len(doc["settings"]["targets_per_epoch"]) != count
    ):
        raise ValueError("缓存轮次清单不完整")
    epochs = []
    for e in range(1, min(count, training.epochs) + 1):
        d, desc = verified_epoch(folder, doc, e)
        epochs.append(EpochBatches(d, desc, doc["settings"], training))
    ink = (folder / "direct-curve.json").read_bytes()
    text = (folder / "text-conditions.npz").read_bytes()
    return SimpleNamespace(
        epochs=[epochs[i % len(epochs)] for i in range(training.epochs)],
        settings=doc["settings"],
        names=read_json(folder / "writers.json"),
        vocab=Vocabulary(ink),
        forest=load_conditions(text),
        ink=ink,
        text=text,
    )
