"""Lay out and render decoded pen trajectories."""

import math
import re

import numpy as np


HAN = r"[\u3005\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U000323af]"
WORD = r"[A-Za-z]+"
INPUT = re.compile(
    rf"(?P<han>{HAN})|(?P<word>{WORD})|(?P<break>\r\n|\r|\n)|(?P<space>[^\S\r\n]+)|(?P<character>.)",
    re.DOTALL,
)


def format_ink(label, paths, kind):
    """Place a generated unit in local em coordinates relative to its baseline."""
    x_min = min(float(chunk[:, 0].min()) for chunk in paths)
    x_max = max(float(chunk[:, 0].max()) for chunk in paths)
    y_min = min(float(chunk[:, 1].min()) for chunk in paths)
    y_max = max(float(chunk[:, 1].max()) for chunk in paths)
    if not all(math.isfinite(value) for value in (x_min, x_max, y_min, y_max)):
        raise ValueError(f"「{label}」的笔迹坐标无效。")
    height = 0.82 if kind == "han" else 0.65
    width = x_max - x_min
    scale = height / max(y_max - y_min, 0.26, width / (2.0 if kind == "han" else 12.0))
    baseline = y_max
    if kind == "character":
        # The codec already places digits and marks relative to the writing line.
        baseline = 0.0
        scale = min(scale, 1.0)
    advance = max(0.8 if kind == "han" else 0.34, width * scale + 0.20)
    left = (advance - width * scale) / 2
    formatted = [
        [[round((float(x) - x_min) * scale + left, 5), round((float(y) - baseline) * scale, 5)]
         for x, y in path]
        for path in paths
    ]
    return {"kind": "ink", "text": label, "strokes": formatted, "advance": round(advance, 5)}


def save_ink_image(predictions, path):
    """Render the decoded prompts on one line with a shared baseline."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    strokes = []
    left = 0.0
    for prediction in predictions:
        label = prediction["text"]
        paths = [stroke for stroke in prediction["strokes"] if len(stroke)]
        if not paths:
            raise ValueError(f"「{label}」没有可渲染的笔迹。")
        match = INPUT.fullmatch(label)
        unit = format_ink(label, paths, match.lastgroup if match else "segment")
        strokes.extend(np.asarray(stroke) + (left, 0.0) for stroke in unit["strokes"])
        left += unit["advance"]

    points = np.concatenate(strokes)
    x_min, y_min = points.min(axis=0) - 0.16
    x_max, y_max = points.max(axis=0) + 0.16
    inches_per_em = 1.25
    figure = Figure(figsize=((x_max - x_min) * inches_per_em, (y_max - y_min) * inches_per_em),
                    dpi=160, facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1), xlim=(x_min, x_max), ylim=(y_max, y_min), aspect="equal")
    axes.set_axis_off()

    color = "#202124"
    width = 2.2
    for stroke in strokes:
        if np.all(stroke == stroke[0]):
            axes.plot(*stroke[0], marker="o", markersize=width, markeredgewidth=0, color=color)
        else:
            axes.plot(*stroke.T, color=color, linewidth=width, solid_capstyle="round", solid_joinstyle="round")
    figure.savefig(path, format=path.suffix[1:].lower())
