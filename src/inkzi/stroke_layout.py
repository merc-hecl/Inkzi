from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .datasets.stroke_bpe import DOWN, UP
from .datasets.unit_cache import han_codepoints


class LayoutTargets(NamedTuple):
    points: torch.Tensor
    count: torch.Tensor
    mask: torch.Tensor


class LayoutPlan(NamedTuple):
    points: torch.Tensor
    expected_count: torch.Tensor
    active: torch.Tensor


def training_codepoints(cache):
    rows = cache.rows[cache.rows["kind"] == 0]
    return tuple(np.unique(han_codepoints(cache, rows)).tolist())


class StrokePlanner(nn.Module):
    def __init__(self, codepoints, slots, width):
        super().__init__()
        self.slots = slots
        self.register_buffer("codepoints", torch.as_tensor(codepoints, dtype=torch.long), persistent=False)
        self.character = nn.Embedding(len(codepoints), width // 2)
        self.hidden = nn.Sequential(nn.Linear(width // 2, width), nn.GELU())
        self.anchors = nn.Linear(width, slots * 6)
        self.counts = nn.Linear(width, slots)

    def forward(self, text):
        # Lookup only complete one-character prompts. All other rows use the existing text condition.
        prefix = F.pad(text, (0, max(0, 5 - text.size(1))))[:, :5]
        a, b, c, d = (prefix[:, i] - 1 for i in range(4))
        three = ((a & 15) << 12) | ((b & 63) << 6) | (c & 63)
        four = ((a & 7) << 18) | ((b & 63) << 12) | ((c & 63) << 6) | (d & 63)
        is_three = ((a & 240) == 224) & (prefix[:, 3] == 257)
        is_four = ((a & 248) == 240) & (prefix[:, 4] == 257)
        codepoint = torch.where(is_three, three, four)
        index = torch.searchsorted(self.codepoints, codepoint).clamp_max(len(self.codepoints) - 1)
        active = (is_three | is_four) & (self.codepoints[index] == codepoint)
        hidden = self.hidden(self.character(index))
        return self.anchors(hidden).unflatten(-1, (self.slots, 6)), self.counts(hidden), active

    def condition(self, points, count_logits, active):
        counts = torch.arange(1, self.slots + 1, device=points.device)
        expected = (count_logits.detach().float().softmax(-1) * counts).sum(-1)
        return LayoutPlan(points.detach().float(), expected, active)


def _gather_points(values, index):
    return values.gather(1, index[..., None].expand(-1, -1, values.size(-1)))


@torch.no_grad()
def extract_layout(targets, deltas, arc_lengths, slots, grid):
    """Find each complete stroke's start, half-length point and end in normalized em coordinates."""
    length = targets.size(1)
    indices = torch.arange(length, device=targets.device).expand_as(targets)
    real = targets >= 0
    safe = targets.clamp_min(0)
    xy = (deltas[safe] * real[..., None]).cumsum(1).float() * grid
    arc = (arc_lengths[safe] * real).cumsum(1)
    down, up = targets == DOWN, targets == UP
    started, completed = down.long().cumsum(1), up.long().cumsum(1)
    slot = (started - 1).clamp(0, slots - 1)
    bounded = (started > 0) & (started <= slots)
    empty = torch.full((len(targets), slots), length, dtype=torch.long, device=targets.device)
    start = empty.scatter_reduce(1, slot, indices.masked_fill(~(down & bounded), length), reduce="amin")
    end = empty.scatter_reduce(1, slot, indices.masked_fill(~(up & bounded), length), reduce="amin")
    valid = (start < length) & (end < length) & (start <= end)
    start, end = start.clamp_max(length - 1), end.clamp_max(length - 1)
    half = (arc.gather(1, start) + arc.gather(1, end)) * 0.5
    in_stroke = bounded & ((started > completed) | up)
    midpoint = empty.scatter_reduce(
        1, slot, indices.masked_fill(~(in_stroke & (arc >= half.gather(1, slot))), length), reduce="amin",
    )
    midpoint = torch.minimum(midpoint, end)
    before = torch.maximum(midpoint - 1, start)
    arc_before, arc_after = arc.gather(1, before), arc.gather(1, midpoint)
    # The midpoint may sit inside a merged movement token.
    fraction = ((half - arc_before) / (arc_after - arc_before).clamp_min(1e-6)).clamp(0, 1)
    middle = torch.lerp(_gather_points(xy, before), _gather_points(xy, midpoint), fraction[..., None])
    points = torch.cat((_gather_points(xy, start), middle, _gather_points(xy, end)), dim=-1)
    return LayoutTargets(points, up.sum(1), valid)


def layout_supervision(points, count_logits, active, targets, deltas, arc_lengths, grid):
    truth = extract_layout(targets, deltas, arc_lengths, points.size(1), grid)
    mask = truth.mask & active[:, None]
    strokes = F.smooth_l1_loss(points.float(), truth.points, beta=0.05, reduction="none").mean(-1)
    point_loss = (strokes * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    count_target = (truth.count - 1).masked_fill(~active | (truth.count < 1) | (truth.count > points.size(1)), -100)
    count_loss = F.cross_entropy(count_logits, count_target, ignore_index=-100, reduction="none")
    return (count_loss + 8 * point_loss).sum()


def layout_features(plan, completed, xy, grid):
    slot = completed.clamp_max(plan.points.size(1) - 1)
    points = _gather_points(plan.points, slot)
    offsets = (points.unflatten(-1, (3, 2)) - xy.float()[..., None, :] * grid).flatten(-2)
    progress = completed.float() / plan.points.size(1)
    remaining = (plan.expected_count[:, None] - completed.float()) / plan.points.size(1)
    return torch.cat((points, offsets, progress[..., None], remaining[..., None]), dim=-1) * plan.active[:, None, None]
