from collections import defaultdict
from dataclasses import replace
import json
import re

import numpy as np
import torch
from torch.nn import functional as F

from .datasets.token_cache import IGNORE, batches, model_batch, sample_indices, text_tensor


def length_group(tokens):
    return "length/<512" if tokens < 512 else "length/512-1535" if tokens < 1536 else "length/1536+"


def english_short(row):
    return row.language == "English" and 2 <= len(re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", row.label)) <= 4


def evaluation_groups(row):
    return ("all", row.language, length_group(len(row.tokens))) + (("English/2-4 words",) if english_short(row) else ())


@torch.inference_mode()
def teacher_metrics(model, rows, vocabulary, row_limit, token_budget, device, *, glyph_cache=None):
    """Measure the likelihood of the recorded trajectories and exact next-token prediction."""
    model.eval()
    totals = defaultdict(lambda: [0.0, 0, 0, 0, 0])
    for batch in batches(rows, row_limit, token_budget):
        x, text, targets = model_batch(batch, vocabulary, device)
        glyph = glyph_cache.for_labels([row.label for row in batch], device) if glyph_cache is not None else None
        logits = model(x, text, glyph=glyph)
        losses = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="none").sum(1)
        errors = ((logits.argmax(-1) != targets) & (targets != IGNORE)).sum(1)
        for row, loss, missed in zip(batch, losses.tolist(), errors.tolist()):
            for key in evaluation_groups(row):
                total = totals[key]
                total[0] += loss
                total[1] += row.length
                total[2] += missed
                total[3] += int(missed == 0)
                total[4] += 1
    return {key: {"nll": loss / tokens, "tokens": tokens, "errors": errors, "exact_lines": exact, "lines": lines}
            for key, (loss, tokens, errors, exact, lines) in totals.items()}


@torch.inference_mode()
def conditioning_metrics(model, rows, vocabulary, row_limit, token_budget, device, seed, *, glyph_cache=None):
    model.eval()
    rng = np.random.default_rng(seed)
    prompts = defaultdict(list)
    for row in rows:
        prompts[row.language, len(row.label.encode())].append(row.label)
    totals = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
    for batch in batches(rows, row_limit, token_budget):
        real, wrong = [], []
        for row in batch:
            alternatives = [label for label in prompts[row.language, len(row.label.encode())]
                            if label.casefold() != row.label.casefold()]
            if alternatives:
                real.append(row)
                wrong.append(replace(row, label=str(rng.choice(alternatives))))
        if not real:
            continue
        x, text, targets = model_batch(real, vocabulary, device)
        losses = []
        for prompts, labels in ((real, text), (wrong, text_tensor(wrong, device))):
            glyph = glyph_cache.for_labels([row.label for row in prompts], device) if glyph_cache is not None else None
            logits = model(x, labels, glyph=glyph)
            losses.append(F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE,
                                          reduction="none").sum(1).tolist())
        nll, shuffled_nll = losses
        for row, correct, shuffled in zip(real, nll, shuffled_nll):
            for key in evaluation_groups(row):
                total = totals[key]
                total[0] += 1
                total[1] += row.length
                total[2] += correct
                total[3] += shuffled
                total[4] += int(correct < shuffled)
    return {key: {"rows": rows, "tokens": tokens, "correct_nll": nll / tokens, "shuffled_nll": shuffled / tokens,
                  "delta_nll": (shuffled - nll) / tokens, "correct_prompt_fraction": preferred / rows}
            for key, (rows, tokens, nll, shuffled, preferred) in totals.items()}


def greedy_sample(rows, count, seed, *, include_short=False):
    if len(rows) <= count:
        return rows
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        kind = "English/2-4 words" if include_short and english_short(row) else row.language
        groups[kind].append(i)
    lengths = [row.length for row in rows]
    per_group, remainder = divmod(count, len(groups))
    return [rows[i] for j, indices in enumerate(groups.values())
            for i in sample_indices(indices, lengths, min(len(indices), per_group + (j < remainder)), rng)]


def greedy_evaluate(model, rows, vocabulary, device, out, row_limit=2, *, glyph_cache=None):
    model.eval()
    results = []
    segmented = vocabulary.word is not None and model.config.segment_token == vocabulary.word
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for start in range(0, len(rows), row_limit):
            batch = rows[start:start + row_limit]
            text = text_tensor(batch, device)
            glyph = glyph_cache.for_labels([row.label for row in batch], device) if glyph_cache is not None else None
            generated = model.greedy(text, vocabulary.bos, vocabulary.eos, vocabulary.pad,
                                     model.config.max_strokes, glyph=glyph).tolist()
            for row, tokens in zip(batch, generated):
                eos = vocabulary.eos in tokens
                if eos:
                    tokens = tokens[:tokens.index(vocabulary.eos)]
                _, valid = vocabulary.strokes(tokens, segmented=segmented)
                reference = row.tokens.tolist()
                result = {"id": row.id, "writer": row.writer, "language": row.language, "label": row.label,
                          "eos": eos, "valid_ink": valid, "exact": eos and tokens == reference,
                          "reference_tokens": reference, "generated_tokens": tokens}
                if segmented:
                    result["segmented"] = True
                results.append(result)
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            print(f"Greedy: {len(results)}/{len(rows)} lines", flush=True)
    return results


def generation_metrics(predictions):
    groups = defaultdict(list)
    for row in predictions:
        groups["all"].append(row)
        groups[row["language"]].append(row)
        groups[length_group(len(row["reference_tokens"]))].append(row)
    return {key: {"lines": len(rows), "eos": sum(r["eos"] for r in rows), "valid_ink": sum(r["valid_ink"] for r in rows),
                  "exact": sum(r["exact"] for r in rows),
                  "median_length_ratio": float(np.median([len(r["generated_tokens"]) / len(r["reference_tokens"]) for r in rows]))}
            for key, rows in groups.items()}


def render_predictions(predictions, vocabulary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager

    installed = {font.name for font in fontManager.ttflist}
    fallback = [name for name in ("Noto Sans SC", "Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC") if name in installed]
    fig, axes = plt.subplots(len(predictions), 2, figsize=(16, 1.6 * len(predictions)), squeeze=False,
                             layout="constrained")
    fig.suptitle("Reference ink (green) and greedy generation (blue)", fontsize=14)
    for (left, right), row in zip(axes, predictions):
        original, _ = vocabulary.strokes(row["reference_tokens"])
        generated, _ = vocabulary.strokes(row["generated_tokens"], segmented=row.get("segmented", False))
        points = np.concatenate(original + generated)
        pad = max(0.1, np.ptp(points[:, 1]) * 0.2)
        lo, hi = points.min(0) - pad, points.max(0) + pad
        for ax, strokes, color in ((left, original, "#167652"), (right, generated, "#234da8")):
            for stroke in strokes:
                if len(stroke) == 1:
                    ax.plot(stroke[:, 0], stroke[:, 1], ".", color=color, markersize=2)
                elif len(stroke) > 1:
                    ax.plot(*stroke.T, color=color, linewidth=0.9)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(hi[1], lo[1])
            ax.set_aspect("equal")
            ax.axis("off")
        left.set_title(row["label"], fontsize=9, loc="left", fontfamily=["DejaVu Sans", *fallback])
        lengths = f"{len(row['generated_tokens'])}/{len(row['reference_tokens'])} tokens"
        right.set_title(f"{row['language']} · {lengths} · {'END' if row['eos'] else 'limit'}", fontsize=9, loc="left")
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
