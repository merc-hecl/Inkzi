import torch
from torch.nn import functional as F


MIB = 2**20


def measure_backward(model, rows, strokes, text_bytes, device, use_bf16, glyph_cache, glyph_index):
    x = torch.zeros((rows, strokes), dtype=torch.long, device=device)
    text = torch.ones((rows, text_bytes), dtype=torch.long, device=device)
    glyph = glyph_cache.batch([glyph_index] * rows, device) if glyph_cache is not None else None
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        if model.config.layout_slots:
            logits, layout_loss = model(x, text, layout_targets=x)
            loss = F.cross_entropy(logits.flatten(0, 1), x.flatten()) + layout_loss / rows
        else:
            loss = F.cross_entropy(model(x, text, glyph=glyph).flatten(0, 1), x.flatten())
    loss.backward()
    torch.cuda.synchronize(device)


def try_batch(model, rows, strokes, text_bytes, device, use_bf16, glyph_cache, glyph_index):
    torch.cuda.reset_peak_memory_stats(device)
    try:
        measure_backward(model, rows, strokes, text_bytes, device, use_bf16, glyph_cache, glyph_index)
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return torch.cuda.max_memory_reserved(device)


def calibrate_batches(model, rows, update_tokens, device, use_bf16, *, bounds=None, glyph_cache=None):
    """Probe backward memory using the longest strokes and text in each length range."""
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device) - int(total * 0.08) - 64 * MIB
    maximum = max(row.length for row in rows)
    if bounds is None:
        bounds = range(512, maximum, 256)
    bounds = [*(bound for bound in bounds if bound < maximum), maximum]
    plan = []
    for bound in bounds:
        group = [row for row in rows if (not plan or row.length > plan[-1]["max_strokes"]) and row.length <= bound]
        if not group:
            continue
        strokes = max(row.length for row in group)
        text = max(len(row.label.encode()) + 1 for row in group)
        glyph = max((row.glyph for row in group), key=glyph_cache.lengths.__getitem__) if glyph_cache else 0
        low, high = 0, update_tokens // strokes
        candidate = min(8, high)
        reserved = 0
        while low < high:
            usage = try_batch(model, candidate, strokes, text, device, use_bf16, glyph_cache, glyph)
            if usage is None or usage > available:
                high = candidate - 1
            else:
                low, reserved = candidate, usage
            candidate = (low + high + 1) // 2
        if not low:
            raise ValueError(f"GPU memory budget cannot fit one sequence of {strokes} stroke tokens")
        plan.append({"max_strokes": bound, "probe_strokes": strokes, "max_text_bytes": text,
                     "rows": low, "probe_reserved_mib": round(reserved / MIB, 1)})
        if glyph_cache is not None:
            plan[-1]["probe_glyph_tokens"] = int(glyph_cache.lengths[glyph])
    return plan, available


def split_update(rows, plan, row_limit, token_budget):
    max_strokes = rows[-1].length
    if plan:
        row_limit = next(group["rows"] for group in plan if max_strokes <= group["max_strokes"])
    else:
        row_limit = min(row_limit, token_budget // max_strokes)
    return [rows[start:start + row_limit] for start in range(0, len(rows), row_limit)]
