"""Train the line-level handwriting baseline."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import count, islice
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .batch_size import calibrate_batches, split_update
from .datasets.parquet import save_json
from .datasets.token_cache import IGNORE, LANGUAGES, Vocabulary, batches, load_rows, model_batch
from .evaluation import conditioning_metrics, generation_metrics, greedy_evaluate, greedy_sample, render_predictions, teacher_metrics
from .model import InkTransformer, ModelConfig
from .training import optimizers_for, save_checkpoint


def training_rows(args, vocabulary):
    kwargs = dict(vocabulary=vocabulary, max_strokes=args.max_strokes, max_text=args.max_text)
    if args.overfit:
        level = "word" if args.level == "word" else None
        train = load_rows(args.inputs, split="train", seed=args.seed, level=level, **kwargs)
        return train, train

    if args.level == "word":
        train_quota = {"English": args.train_lines}
        val_quota = {"English": args.val_lines}
    else:
        zh, en = args.train_lines * 6 // 10, args.train_lines * 3 // 10
        train_quota = dict(zip(LANGUAGES, (zh, en, args.train_lines - zh - en)))
        count, remainder = divmod(args.val_lines, len(LANGUAGES))
        val_quota = {language: count + (i < remainder) for i, language in enumerate(LANGUAGES)}
    if args.all_train:
        train_quota = None
    train = load_rows(args.inputs, split="train", seed=args.seed, quotas=train_quota, level=args.level, **kwargs)
    train = [row for row in train if row.language in LANGUAGES]
    val = load_rows(args.inputs, split="val", seed=args.seed, quotas=val_quota, level=args.level, **kwargs)
    common = {row.writer for row in train} & {row.writer for row in val}
    if common:
        raise ValueError(f"{len(common)} writers occur in both the training and validation selections")
    return train, val


def describe(rows):
    return [{"id": row.id, "writer": row.writer, "label": row.label, "language": row.language,
             "split": row.split, "stroke_tokens": len(row.tokens)} for row in rows]


def training_batches(rows, args, rng):
    for epoch in count(1):
        for batch in batches(rows, args.batch_size, args.batch_tokens, rng):
            yield epoch, batch


def epoch_updates(rows, epochs, update_tokens, rng):
    return [(epoch, group)
            for epoch in range(1, epochs + 1)
            for group in batches(rows, update_tokens, update_tokens, rng)]


def backward_update(model, update, vocabulary, device, use_bf16):
    tokens = sum(row.length for rows in update for row in rows)
    nll_total = torch.zeros((), device=device)
    slots = 0
    model.zero_grad(set_to_none=True)
    for rows in update:
        x, text, targets = model_batch(rows, vocabulary, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            nll = F.cross_entropy(model(x, text).flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum")
        (nll / tokens).backward()
        nll_total += nll.detach()
        slots += x.numel()
    return nll_total.item(), tokens, slots


def train(args):
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    raw_vocabulary = args.vocab.read_bytes()
    vocabulary = Vocabulary(raw_vocabulary)
    train_rows, val_rows = training_rows(args, vocabulary)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "stroke-bpe.json").write_bytes(raw_vocabulary)
    config = ModelConfig(vocab_size=vocabulary.size, max_strokes=args.max_strokes, max_text=args.max_text,
                         width=args.width, layers=args.layers, heads=args.heads)
    model = InkTransformer(config, vocabulary.deltas).to(device)
    optimizers = optimizers_for(model, args.optimizer, args.lr)
    base_rates = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} parameters, train {dict(Counter(row.language for row in train_rows))}, "
          f"validation {dict(Counter(row.language for row in val_rows))}", flush=True)
    if args.epochs:
        schedule = epoch_updates(train_rows, args.epochs, args.update_tokens, rng)
        steps = len(schedule)
    else:
        schedule = training_batches(train_rows, args, rng)
        steps = args.steps
    plan, reserved_limit = (
        calibrate_batches(model, train_rows, args.update_tokens, device, use_bf16) if args.auto_batch else ([], 0)
    )
    if plan:
        print(json.dumps({"batch_plan": plan}), flush=True)
    save_json(args.out / "manifest.json", {
        "model": asdict(config), "parameters": params, "codec_sha256": vocabulary.digest,
        "arguments": {name: value if isinstance(value, (int, float, bool, str)) else str(value)
                      for name, value in vars(args).items() if name != "inputs"},
        "inputs": [str(p) for p in args.inputs], "autocast_bf16": use_bf16,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "train": describe(train_rows), "validation": describe(val_rows), "updates": steps, "batch_plan": plan,
        "batch_reserved_limit_mib": round(reserved_limit / 2**20, 1),
    })
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seen, total_slots, largest_batch = 0, 0, 0
    best_score, best_step = None, 0
    loss_total = 0.0
    loss_tokens = 0
    batch_retries = 0
    cache_reclaims = 0
    started = time.perf_counter()
    with (args.out / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, steps + 1):
            if args.epochs:
                epoch, group = schedule[step - 1]
                update = split_update(group, plan, args.batch_size, args.batch_tokens)
            else:
                legacy = list(islice(schedule, args.grad_accum))
                epoch = legacy[-1][0]
                update = [rows for _, rows in legacy]
            model.train()
            while True:
                try:
                    update_nll, tokens, slots = backward_update(model, update, vocabulary, device, use_bf16)
                    break
                except torch.cuda.OutOfMemoryError:
                    if not plan or max(map(len, update)) == 1:
                        raise
                bucket = next(bucket for bucket in plan if group[-1].length <= bucket["max_strokes"])
                bucket["rows"] = max(1, min(bucket["rows"], max(map(len, update))) // 2)
                batch_retries += 1
                print(f"Step {step}: retrying with at most {bucket['rows']} rows for strokes <= {bucket['max_strokes']}",
                      flush=True)
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                update = split_update(group, plan, args.batch_size, args.batch_tokens)
            total_slots += slots
            largest_batch = max(largest_batch, max(map(len, update)))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            multiplier = min(step / args.warmup, max(0.1, (steps - step) / max(1, steps * 0.7)), 1.0)
            for opt, rates in zip(optimizers, base_rates):
                for group, rate in zip(opt.param_groups, rates):
                    group["lr"] = rate * multiplier
                opt.step()
            seen += tokens
            loss_total += update_nll
            loss_tokens += tokens
            if reserved_limit and torch.cuda.memory_reserved(device) > reserved_limit:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                cache_reclaims += 1
            if step % args.eval_every and step != steps:
                continue

            val = teacher_metrics(model, val_rows, vocabulary, args.batch_size, args.batch_tokens, device)
            by_language = [val[language]["nll"] for language in LANGUAGES if language in val]
            val_macro_nll = sum(by_language) / len(by_language)
            metrics = {"step": step, "epoch": epoch, "train_tokens": seen, "train_nll": loss_total / loss_tokens,
                       "validation": val, "validation_macro_nll": val_macro_nll,
                       "seconds": round(time.perf_counter() - started, 2), "largest_batch": largest_batch,
                       "padding_fraction": 1 - seen / total_slots, "batch_retries": batch_retries,
                       "cache_reclaims": cache_reclaims}
            if device.type == "cuda":
                metrics.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                               peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 1))
            print(json.dumps(metrics), flush=True)
            log.write(json.dumps(metrics) + "\n")
            loss_total, loss_tokens = 0.0, 0

            score = (val["all"]["errors"], val_macro_nll) if args.overfit else (val_macro_nll,)
            if best_score is None or score < best_score:
                best_score, best_step = score, step
                save_checkpoint(args.out / "best.pt", model, config, step, vocabulary.digest)
                save_json(args.out / "best_metrics.json", metrics)
            if args.overfit and val["all"]["errors"] == 0:
                break

    checkpoint = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    if args.epochs:
        save_json(args.out / "conditioning.json",
                  conditioning_metrics(model, val_rows, vocabulary, args.batch_size, args.batch_tokens, device, args.seed))
    if plan:
        save_json(args.out / "final-batch-plan.json", plan)
    rows = greedy_sample(val_rows, args.greedy_lines, args.seed + 2, include_short=bool(args.epochs))
    predictions = greedy_evaluate(model, rows, vocabulary, device, args.out, args.greedy_batch_size)
    report = {"step": best_step, "split": "train" if args.overfit else "val",
              "metrics": generation_metrics(predictions)}
    save_json(args.out / "generation.json", report)
    render_predictions(predictions, vocabulary, args.out / "samples.png")
    print(json.dumps(report), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate a text-conditioned Inkzi handwriting model.")
    parser.add_argument("inputs", nargs="+", type=Path, help="one or more encoded Stroke BPE Parquet files")
    parser.add_argument("--vocab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overfit", action="store_true", help="evaluate on the selected training rows")
    parser.add_argument("--level", choices=("line", "word"), default="line",
                        help="select multilingual lines or DeepWriting words with ASCII letter labels")
    parser.add_argument("--train-lines", "--train-rows", type=int, default=3000)
    parser.add_argument("--all-train", action="store_true", help="use all eligible training rows")
    parser.add_argument("--val-lines", "--val-rows", type=int, default=150)
    parser.add_argument("--greedy-lines", "--greedy-rows", type=int, default=18)
    parser.add_argument("--greedy-batch-size", type=int, default=2)
    parser.add_argument("--max-strokes", type=int, default=2048)
    parser.add_argument("--max-text", type=int, default=128, help="maximum UTF-8 text bytes")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-tokens", type=int, default=3072, help="maximum padded stroke tokens per training batch")
    parser.add_argument("--grad-accum", type=int, default=1, help="number of batches per optimizer update")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.006)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--epochs", type=int, help="train on full passes with a fixed token budget per update")
    parser.add_argument("--update-tokens", type=int, default=49152, help="padded stroke token budget per update in epoch mode")
    parser.add_argument("--auto-batch", action="store_true", help="probe CUDA batch limits by stroke length in epoch mode")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args(argv)
    positive = (args.steps, args.warmup, args.eval_every, args.batch_size, args.greedy_batch_size, args.max_text,
                args.max_strokes, args.batch_tokens, args.greedy_lines, args.layers, args.width, args.heads, args.lr,
                args.grad_accum, args.train_lines, args.val_lines, args.update_tokens)
    if min(positive) <= 0 or args.batch_tokens < args.max_strokes:
        parser.error("sizes and learning rate must be positive; the batch budget must cover the longest stroke sequence")
    if (not args.overfit and args.level == "line"
            and (args.train_lines < 10 or args.val_lines < 3 or args.greedy_lines < 3)):
        parser.error("line counts must cover Chinese, English, and mixed subsets")
    if args.epochs is not None and (args.epochs < 1 or args.update_tokens < args.max_strokes or args.grad_accum != 1):
        parser.error("epoch mode requires a positive epoch count and an update budget that covers the longest sequence")
    if args.auto_batch and (not args.epochs or args.device == "cpu" or not torch.cuda.is_available()):
        parser.error("automatic batch sizing requires CUDA and --epochs")
    train(args)


if __name__ == "__main__":
    main()
