"""Train the handwriting model on cached character and word trajectories."""

import argparse
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .datasets.parquet import save_json
from .datasets.text_conditions import (
    build_conditions,
    load_conditions,
    remap_training_text,
)
from .datasets.token_cache import IGNORE, Vocabulary
from .datasets.unit_cache import UnitCache
from .inference import RUN_FORMAT, load_run
from .model import InkConfig, InkModel
from .sampling_plan import fingerprint, load_sampling_groups
from .training import optimizers_for, save_checkpoint, save_state
from .unit_batches import UnitBatches, group_units


def text_conditions(args, text_vocab, han_points):
    if args.conditions:
        raw = args.conditions.read_bytes()
        forest = load_conditions(raw)
        if not np.array_equal(text_vocab.codepoints, forest["codepoints"]):
            raise ValueError("the saved text conditions use a different training vocabulary")
        return raw, forest
    forest = build_conditions(text_vocab, han_points, args.ids)
    buffer = BytesIO()
    np.savez_compressed(buffer, **forest)
    return buffer.getvalue(), forest


def train_update(model, data, group_ids, rows_per_batch, vocabulary, device, bf16, anonymous):
    count = int(data.lengths[group_ids].sum())
    total = torch.zeros((), device=device)
    model.zero_grad(set_to_none=True)
    for start in range(0, len(group_ids), rows_per_batch):
        ids = group_ids[start:start + rows_per_batch]
        tokens, text, targets = data.tensors(ids, vocabulary, device)
        writers = data.cache.rows["writer"][data.groups[ids, 0]].astype(np.int64)
        writers[anonymous[ids]] = -1
        writer_ids = torch.from_numpy(writers).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(tokens, text, writer_ids=writer_ids)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum")
        (loss / count).backward()
        total += loss.detach()
    return total, count


def train(args):
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    raw_vocabulary = args.vocab.read_bytes()
    vocabulary = Vocabulary(raw_vocabulary)
    if vocabulary.direct is None:
        raise ValueError("training requires the direct-curve vocabulary")
    cache = UnitCache(args.cache, vocabulary)
    text_cache, text_vocab, han_points = remap_training_text(cache)
    raw_conditions, forest = text_conditions(args, text_vocab, han_points)
    names = cache.manifest["writer_id_to_name"]
    initial = load_run(args.init_from) if args.init_from else None
    conditions_digest = sha256(raw_conditions).hexdigest()
    config = InkConfig(
        vocab_size=vocabulary.size, max_strokes=cache.manifest["max_strokes"], max_text=cache.manifest["max_text"],
        width=args.width, layers=args.layers, heads=args.heads, direct_curve=True,
        text_vocab_size=text_vocab.size, writer_count=len(names),
        component_count=initial.model.config.component_count if initial else int(forest["symbols"].max()) + 1,
        text_conditions_sha256=conditions_digest,
    )
    rng = np.random.default_rng(args.seed)
    sampling_plan = getattr(args, "sampling_plan", None)
    groups = (load_sampling_groups(sampling_plan, args.cache, len(text_cache.rows)) if sampling_plan else
              group_units(text_cache, rng, args.english_repeats, config.max_strokes, config.max_text))
    data = UnitBatches(text_cache, groups)
    model = InkModel(config, vocabulary, forest)
    if initial:
        if (initial.vocabulary.digest != vocabulary.digest or initial.model.config != config
                or list(initial.writer_ids) != names):
            raise ValueError("initial weights require matching model, codebooks and writer IDs")
        model.load_state_dict(initial.model.state_dict())
    fit(args, model, data, vocabulary, raw_vocabulary, raw_conditions, names)


def learning_rate_scale(step, total_steps, warmup_steps, decay_fraction=.7, min_lr_ratio=.1):
    warmup = step / warmup_steps if warmup_steps else 1.
    decay = (total_steps - step) / (total_steps * decay_fraction) if decay_fraction else 1.
    return min(warmup, max(min_lr_ratio, decay), 1.)


def epoch_schedule(data, args, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch]))
    schedule = data.schedule(rng, args.update_tokens)
    anonymous = rng.random(len(data.groups), dtype=np.float32) < getattr(args, "writer_dropout", .2)
    return schedule, anonymous


def prepare_optimizers(model, args):
    optimizers = optimizers_for(model, args.optimizer, args.lr, **getattr(args, "optimizer_options", {}))
    peak_scale = getattr(args, "peak_lr_scale", 1.)
    rates = [[group["lr"] * peak_scale for group in optimizer.param_groups] for optimizer in optimizers]
    return optimizers, rates


def fit(args, model, data, vocabulary, raw_vocabulary, raw_conditions, names, *, experiment=None, epoch_batches=None):
    """Fit a prepared model and token batches using the standard checkpoint format."""
    config = model.config
    if data.text_lengths.max() > config.max_text or data.lengths.max() > config.max_strokes:
        raise ValueError("a training sample exceeds the configured text or decoder context")
    device = torch.device(args.device)
    bf16 = args.bf16 if hasattr(args, "bf16") else device.type == "cuda" and torch.cuda.is_bf16_supported()
    schedule_options = getattr(args, "schedule_options", {})
    clip = getattr(args, "grad_clip", 1.)
    log_every = getattr(args, "log_every", 100)
    steps_per_epoch = len(data.schedule(np.random.default_rng(args.seed), args.update_tokens))
    total_steps = args.epochs * steps_per_epoch
    batches_by_epoch = [data] * args.epochs if epoch_batches is None else epoch_batches
    if len(batches_by_epoch) != args.epochs or any(
            batch.lengths.max() > config.max_strokes or batch.text_lengths.max() > config.max_text
            for batch in batches_by_epoch):
        raise ValueError("epoch batches must fit the configured context")
    exposures = ([data.describe()] * args.epochs if epoch_batches is None
                 else [batch.describe() for batch in batches_by_epoch])
    epoch_targets = [item["target_tokens"] for item in exposures]
    cumulative_targets = np.cumsum(epoch_targets, dtype=np.int64)
    model.to(device).train()
    optimizers, rates = prepare_optimizers(model, args)
    out = args.out
    assets = {
        "codec": ("direct-curve.json", raw_vocabulary),
        "text_condition": ("text-conditions.npz", raw_conditions),
        "writers": ("writers.json", (json.dumps(names, ensure_ascii=False) + "\n").encode("utf-8")),
    }
    settings = {key: getattr(args, key) for key in (
        "epochs", "english_repeats", "update_tokens", "microbatch_tokens", "optimizer", "lr", "warmup", "seed"
    )}
    if hasattr(args, "optimizer_options"):
        settings.update(args.optimizer_options, **schedule_options, grad_clip=clip, writer_dropout=args.writer_dropout)
    if hasattr(args, "peak_lr_scale"):
        settings["peak_lr_scale"] = args.peak_lr_scale
        settings["peak_lrs"] = {type(opt).__name__: group for opt, group in zip(optimizers, rates, strict=True)}
    sampling_plan = getattr(args, "sampling_plan", None)
    if sampling_plan:
        del settings["english_repeats"]
        settings["sampling_plan"] = {"path": sampling_plan.as_posix() if experiment else str(sampling_plan.resolve()), "sha256": fingerprint(sampling_plan)}
    manifest = {
        "format": RUN_FORMAT, "model": asdict(config),
        **{key: {"file": filename, "sha256": sha256(raw).hexdigest()} for key, (filename, raw) in assets.items()},
        "settings": settings, "training_cache": args.cache.as_posix() if experiment else str(args.cache.resolve()),
        "training_cache_sha256": fingerprint(args.cache / "manifest.json"),
        "ids_dictionary_sha256": fingerprint(args.ids) if args.ids else None,
        "initial_run_sha256": fingerprint(args.init_from / "complete.json") if args.init_from else None,
        "device": str(device), "bf16": bf16, "epoch_steps": [steps_per_epoch] * args.epochs,
    }
    if len(set(epoch_targets)) == 1:
        manifest["per_epoch"] = exposures[0]
    else:
        manifest["epoch_exposures"] = exposures
    if experiment is not None:
        manifest["experiment"] = experiment
    manifest_path, main_log = out / "manifest.json", out / "metrics.jsonl"
    recovery, complete = out / "resume.pt", out / "complete.json"
    if args.resume:
        saved_manifest = json.loads(manifest_path.read_bytes())
        expected_manifest = json.loads(json.dumps(manifest))
        for recorded in (saved_manifest, expected_manifest):
            # Older snapshots use a different format label. Microbatch size can change on resume.
            recorded.pop("format", None)
            recorded["settings"].pop("microbatch_tokens", None)
        if complete.exists() or saved_manifest != expected_manifest:
            raise ValueError("resume requires an unfinished run with the same inputs and settings")
        for key, (filename, _) in assets.items():
            if fingerprint(out / filename) != manifest[key]["sha256"]:
                raise ValueError(f"run artifact changed before resume: {filename}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        for filename, raw in assets.values():
            (out / filename).write_bytes(raw)
        save_json(manifest_path, manifest)
    if hasattr(args, "resolved"):
        filename = "resume-config.yml" if args.resume else "config.yml"
        (out / filename).write_text(args.resolved, encoding="utf-8")
    manifest_digest = fingerprint(manifest_path)
    finished = consumed = retries = 0
    elapsed = 0.0
    if args.resume:
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != manifest_digest:
            raise ValueError("the recovery snapshot belongs to a different run")
        model.load_state_dict(state["model"])
        for optimizer, saved in zip(optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)
        info = state["progress"]
        finished, consumed, retries, elapsed = (info[key] for key in ("step", "target_tokens", "oom_retries", "seconds"))
        torch.random.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    print(f"{cumulative_targets[-1]:,} total targets; "
          f"starting at update {finished}/{total_steps}", flush=True)
    started = perf_counter()
    with main_log.open("a", encoding="utf-8", buffering=1) as log:
        if args.resume:
            event = {"resumed_from_step": finished, "microbatch_tokens": args.microbatch_tokens}
            if "recovery_origin" in state:
                event["recovery_origin"] = state["recovery_origin"]
            log.write(json.dumps(event) + "\n")
        request = out / "save.request"
        for epoch, epoch_data in enumerate(batches_by_epoch, 1):
            print(f"epoch {epoch}/{args.epochs} | {len(epoch_data.groups):,} samples", flush=True)
            schedule, anonymous = epoch_schedule(epoch_data, args, epoch)
            if len(schedule) != steps_per_epoch:
                raise ValueError("epoch batches must keep the same number of optimizer updates")
            running_loss = torch.zeros((), device=device)
            running_tokens = 0
            for inner, batch in enumerate(schedule, 1):
                step = (epoch - 1) * steps_per_epoch + inner
                if step <= finished:
                    continue
                rows = max(1, args.microbatch_tokens // int(epoch_data.lengths[batch].max()))
                while True:
                    try:
                        loss, count = train_update(model, epoch_data, batch, rows, vocabulary, device, bf16, anonymous)
                        break
                    except RuntimeError as error:
                        cuda_oom = isinstance(error, torch.cuda.OutOfMemoryError) or (
                            str(error).startswith("CUDA error: out of memory")
                        )
                        if device.type != "cuda" or not cuda_oom or min(rows, len(batch)) <= 1:
                            raise
                    rows = min(rows, len(batch)) // 2
                    retries += 1
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                scale = learning_rate_scale(step, total_steps, args.warmup, **schedule_options)
                for optimizer, base in zip(optimizers, rates, strict=True):
                    for group, lr in zip(optimizer.param_groups, base, strict=True):
                        group["lr"] = lr * scale
                    optimizer.step()
                consumed += count
                running_loss += loss
                running_tokens += count
                end = inner == steps_per_epoch
                requested = request.is_file()
                snapshot = requested or (args.recovery_every and (step % args.recovery_every == 0 or end))
                if end:
                    if consumed != cumulative_targets[epoch - 1]:
                        raise RuntimeError("the samples consumed differ from the epoch schedule")
                    if epoch < args.epochs:
                        save_checkpoint(out / f"epoch-{epoch}.pt", model, config, step, vocabulary.digest)
                if step == finished + 1 or step % log_every == 0 or end or snapshot:
                    lrs = {type(opt).__name__: opt.param_groups[0]["lr"] for opt in optimizers}
                    info = {
                        "step": step, "epoch": epoch, "epoch_step": inner, "epoch_end": end, "target_tokens": consumed,
                        "train_nll": running_loss.item() / running_tokens, "oom_retries": retries, "lr_scale": scale,
                        "seconds": round(elapsed + perf_counter() - started, 2), "learning_rates": lrs,
                    }
                    log.write(json.dumps(info, allow_nan=False) + "\n")
                    lr_text = " ".join(f"{name}={lr:.6g}" for name, lr in lrs.items())
                    eta = info["seconds"] * (total_steps - step) / step / 3600
                    print(f"epoch {epoch}/{args.epochs} step {step}/{total_steps} | NLL {info['train_nll']:.4f} | "
                          f"{lr_text} | OOM {retries} | ETA {eta:.2f}h", flush=True)
                    running_loss.zero_()
                    running_tokens = 0
                if snapshot:
                    save_state(recovery, {
                        "model": model.state_dict(), "optimizers": [optimizer.state_dict() for optimizer in optimizers],
                        "manifest_sha256": manifest_digest, "progress": info, "cpu_rng": torch.random.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    })
                    if requested:
                        request.unlink(missing_ok=True)
                    print(f"saved recovery snapshot at step {step} | {recovery}", flush=True)
    if finished == total_steps:
        info = state["progress"]
    final = out / "model.pt"
    save_checkpoint(final, model, config, info["step"], vocabulary.digest)
    save_json(complete, {**info, "checkpoint_sha256": fingerprint(final), "manifest_sha256": manifest_digest})
    print(f"complete: {final} after {consumed:,} targets", flush=True)


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and not arguments[0].startswith("-"):
        # Historical line-training commands supply Parquet files positionally.
        from .train_lines import main as train_lines
        return train_lines(arguments)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    text = parser.add_mutually_exclusive_group(required=True)
    text.add_argument("--ids", type=Path, help="Make Me a Hanzi dictionary.txt")
    text.add_argument("--conditions", type=Path, help="Saved text-conditions.npz for the same training codepoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--english-repeats", type=int, default=55)
    sampling.add_argument("--sampling-plan", type=Path, help="Saved exposure counts for every packed training row")
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--update-tokens", type=int, default=73728)
    parser.add_argument("--microbatch-tokens", type=int, default=24576)
    parser.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    parser.add_argument("--lr", type=float, default=.006)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--init-from", type=Path, help="Optional compatible run directory")
    parser.add_argument("--recovery-every", type=int, default=0, help="Opt in to recovery snapshots every N updates")
    parser.add_argument("--resume", action="store_true", help="Resume a run with the same inputs and settings")
    args = parser.parse_args(arguments)
    if min(args.epochs, args.english_repeats, args.update_tokens, args.microbatch_tokens,
           args.width, args.layers, args.heads) < 1 or min(args.warmup, args.recovery_every, args.seed) < 0:
        parser.error("training counts and budgets must be positive; warmup, recovery interval and seed may be zero")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
