from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from .datasets.text_conditions import TEXT_EOS
from .datasets.token_cache import IGNORE
from .datasets.unit_cache import ATOMIC, KINDS, OTHER_CHARACTER, han_codepoints


UNIT_BOUNDS = (48, 64, 96, 128, 192, 256, 384, 512, 640)


def group_units(cache, rng, english_repeats, max_strokes, max_text):
    rows = cache.rows
    categories = rows["kind"]
    if cache.manifest.get("atomic_only", False):
        characters = np.flatnonzero((categories == 0) | (categories == OTHER_CHARACTER))
        words = np.flatnonzero(categories == 1)
        return np.concatenate((characters, np.tile(words, english_repeats))).astype(np.int32)[:, None]
    english = (categories == 1) | (categories == 3)
    capacity = len(rows) + int(english.sum()) * (english_repeats - 1)
    groups = np.full((capacity, 4), -1, dtype=np.int32)
    count = 0
    for kind, name in enumerate(KINDS):
        indices = np.flatnonzero(categories == kind).astype(np.int32)
        repeats = english_repeats if kind in (1, 3) else 1
        if kind >= 2:
            groups[count:count + len(indices) * repeats, 0] = np.tile(indices, repeats)
            count += len(indices) * repeats
            continue
        sorted_writer = indices[np.argsort(rows["writer"][indices], kind="stable")]
        spans = np.split(sorted_writer, np.flatnonzero(np.diff(rows["writer"][sorted_writer])) + 1)
        for _ in range(repeats):
            for writer_rows in spans:
                items = rng.permutation(writer_rows)
                single = (len(items) + 1) // 2
                groups[count:count + single, 0] = items[:single]
                count += single
                joined = items[single:]
                sizes = rng.integers(2, 5, size=(len(joined) + 1) // 2)
                ends = np.cumsum(sizes)
                for window in np.split(joined, ends[ends < len(joined)]):
                    if not len(window):
                        continue
                    info = rows[window]
                    if (int(info["strokes"].sum()) + len(window) > max_strokes
                            or int(info["bytes"].sum()) + len(window) - 1 > max_text):
                        groups[count:count + len(window), 0] = window
                        count += len(window)
                    else:
                        groups[count, :len(window)] = window
                        count += 1
    return groups[:count]


class UnitBatches:
    def __init__(self, cache, groups, glyph_cache=None):
        self.cache, self.groups = cache, groups
        self.glyph_cache = glyph_cache
        self.lengths = np.zeros(len(groups), dtype=np.int32)
        self.text_lengths = np.zeros(len(groups), dtype=np.int32)
        for col in groups.T:
            present = col >= 0
            meta = cache.rows[col[present]]
            self.lengths[present] += meta["strokes"] + 1
            self.text_lengths[present] += meta["bytes"].astype(np.int32) + 1
        if glyph_cache is not None:
            han = cache.rows["kind"] == 0
            indices = np.zeros(len(cache.rows), dtype=np.int32)
            indices[han] = glyph_cache.index[han_codepoints(cache, cache.rows[han])]
            self.glyph_indices = indices[groups[:, 0]]

    def schedule(self, rng, token_budget):
        if token_budget < int(self.lengths.max(initial=0)):
            raise ValueError("the update token budget must fit the longest training sample")
        order = rng.permutation(len(self.groups)).astype(np.int32)
        order = order[np.argsort(self.lengths[order], kind="stable")]
        lengths = self.lengths[order]
        batches, start = [], 0
        while start < len(order):
            end = min(len(order), start + token_budget // lengths[start])
            while lengths[end - 1] * (end - start) > token_budget:
                end = start + token_budget // lengths[end - 1]
            batches.append(order[start:end])
            start = end
        return [batches[i] for i in rng.permutation(len(batches))]

    def probe_shapes(self):
        shapes, lower = [], 0
        for upper in (*UNIT_BOUNDS, int(self.lengths.max())):
            if upper <= lower:
                continue
            group = (self.lengths > lower) & (self.lengths <= upper)
            if group.any():
                glyph = 0
                if self.glyph_cache is not None:
                    indices = self.glyph_indices[group]
                    glyph = int(indices[self.glyph_cache.lengths[indices].argmax()])
                shapes.append(SimpleNamespace(length=int(self.lengths[group].max()), glyph=glyph,
                                              label="x" * (int(self.text_lengths[group].max()) - 1)))
            lower = upper
        return shapes

    def glyph_batch(self, batch, device):
        if self.glyph_cache is not None:
            return self.glyph_cache.batch(self.glyph_indices[batch], device)
        return None

    def describe(self):
        primary = self.cache.rows["kind"][self.groups[:, 0]]
        all_units = self.cache.manifest.get("all_units", False)
        if self.cache.manifest.get("atomic_only", False):
            kinds = ATOMIC if all_units else ATOMIC[:2]
        else:
            kinds = range(len(KINDS) if all_units else OTHER_CHARACTER)
        counts = Counter({KINDS[index]: int((primary == index).sum()) for index in kinds})
        return {"sequences": len(self.groups), "sequences_by_kind": dict(counts),
                "multi_unit_sequences": int((self.groups[:, 1:] >= 0).any(axis=1).sum()),
                "original_units": int((self.groups >= 0).sum()), "target_tokens": int(self.lengths.sum()),
                "max_strokes": int(self.lengths.max()), "max_text": int(self.text_lengths.max() - 1)}

    def tensors(self, batch, vocabulary, device):
        groups = self.groups[batch]
        lengths = self.lengths[batch]
        shape = (len(batch), int(lengths.max()))
        inputs = np.full(shape, vocabulary.pad, dtype=np.int64)
        inputs[:, 0] = vocabulary.bos
        targets = np.full(shape, IGNORE, dtype=np.int64)
        targets[np.arange(len(batch)), lengths - 1] = vocabulary.eos
        text = np.zeros((len(batch), int(self.text_lengths[batch].max())), dtype=np.int64)
        text[np.arange(len(batch)), self.text_lengths[batch] - 1] = TEXT_EOS
        stroke_pos = np.zeros(len(batch), dtype=np.int64)
        text_pos = np.zeros(len(batch), dtype=np.int64)
        for part, ids in enumerate(groups.T):
            present = np.flatnonzero(ids >= 0)
            if not len(present):
                break
            rows = self.cache.rows[ids[present]]
            if part:
                targets[present, stroke_pos[present]] = vocabulary.word
                text[present, text_pos[present]] = ord(" ") + 1
                stroke_pos[present] += 1
                text_pos[present] += 1
            for source, key, sizes, cursor, destination in (
                (self.cache.ink, "ink", rows["strokes"], stroke_pos, targets),
                (self.cache.text, "text", rows["bytes"], text_pos, text),
            ):
                within, offset = np.nonzero(np.arange(int(sizes.max())) < sizes[:, None])
                cursor_rows = present[within]
                data = source[rows[key][within].astype(np.int64) + offset]
                positions = cursor[cursor_rows] + offset
                destination[cursor_rows, positions] = data if key == "ink" else data.astype(np.int64) + 1
                cursor[present] += sizes
        shifted = targets[:, :-1]
        inputs[:, 1:] = np.where((shifted == IGNORE) | (shifted == vocabulary.eos), vocabulary.pad, shifted)
        return tuple(torch.from_numpy(array).to(device) for array in (inputs, text, targets))
