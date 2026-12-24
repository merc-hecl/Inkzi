import argparse
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .catalog import MODELS
from .config import Experiment, read_config, yaml_text
from .datasets.epoch_cache import load, read_json
from .datasets.parquet import save_json
from .model import InkConfig, InkModel
from .sampling_plan import fingerprint
from .train import (
    epoch_schedule,
    fit,
    learning_rate_scale,
    prepare_optimizers,
    train_update,
)


def resolve(options):
    cfg = read_config(Experiment, "train.yml", options.config, options.overrides)
    profile = getattr(cfg.profiles, options.model)
    day = datetime.now(timezone(timedelta(hours=8))).date()
    name = f"inkzi-{options.model}"
    if options.config and options.config.stem != "train":
        name += "-" + options.config.stem
    run = Path(cfg.run_dir) if cfg.run_dir else Path("out") / str(day) / name / "run"
    if os.getenv("INKZI_OUT"):
        run = Path(os.environ["INKZI_OUT"]) / "run"
    run = options.out or run
    cache = options.cache or Path(os.getenv("INKZI_CACHE") or profile.cache)
    data = cfg.model_dump()
    data["run_dir"] = run.as_posix()
    data["profiles"][options.model]["cache"] = cache.as_posix()
    if options.recovery_every is not None:
        data["runtime"]["recovery_every"] = options.recovery_every
    return Experiment.model_validate(data)


def configure_runtime(runtime):
    device = runtime.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    cuda = device.type == "cuda"
    if cuda:
        if (
            not torch.cuda.is_available()
            or (device.index or 0) >= torch.cuda.device_count()
        ):
            raise ValueError(f"设备不可用 {device}")
        if device.index is not None:
            torch.cuda.set_device(device)
        else:
            device = torch.device("cuda", torch.cuda.current_device())
    if runtime.cuda_memory_mib is not None:
        if not cuda:
            raise ValueError("CPU 模式下请将 runtime.cuda_memory_mib 设为 null")
        fraction = (
            runtime.cuda_memory_mib
            * 1048576
            / torch.cuda.get_device_properties(device).total_memory
        )
        if fraction > 1:
            raise ValueError("runtime.cuda_memory_mib 超过设备总显存")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    supported = cuda and torch.cuda.is_bf16_supported()
    if runtime.precision == "bf16" and not supported:
        raise ValueError("设备不支持 CUDA BF16，请使用 auto 或 fp32")
    torch.set_num_threads(runtime.cpu_threads)
    torch.set_float32_matmul_precision("high")
    return device, supported and runtime.precision != "fp32"


def prepare(model_id, cfg, resume):
    device, bf16 = configure_runtime(cfg.runtime)
    profile = getattr(cfg.profiles, model_id)
    cache = Path(profile.cache)
    t, opt, schedule = cfg.training, cfg.optimizer, cfg.schedule
    print("核对缓存", cache)
    bundle = load(cache, model_id, t)
    epochs = bundle.epochs
    steps = t.steps_per_epoch
    total = t.epochs * steps
    budgets = [int(e.lengths.sum()) for e in epochs]
    max_text = cfg.model.max_text or bundle.settings["max_text"]
    max_strokes = cfg.model.max_strokes or bundle.settings["max_strokes"]
    longest = max(int(e.lengths.max()) for e in epochs)
    longest_text = max(int(e.text_lengths.max()) for e in epochs)
    if longest > max_strokes or longest_text > max_text:
        raise ValueError(
            f"本次样本需要 max_text ≥ {longest_text}，max_strokes ≥ {longest}"
        )
    if profile.microbatch_tokens < longest:
        raise ValueError(
            f"microbatch_tokens 至少须容纳单条最长轨迹的 {longest} 个 token"
        )
    args = SimpleNamespace(
        device=device,
        bf16=bf16,
        epochs=t.epochs,
        seed=t.seed,
        english_repeats=1,
        optimizer=opt.name,
        lr=opt.lr,
        peak_lr_scale=opt.peak_lr_scale,
        optimizer_options=opt.model_dump(exclude={"name", "lr", "peak_lr_scale"}),
        warmup=schedule.warmup_steps,
        schedule_options=schedule.model_dump(exclude={"warmup_steps"}),
        update_tokens=(max(budgets) + steps - 1) // steps + longest,
        microbatch_tokens=profile.microbatch_tokens,
        grad_clip=t.grad_clip,
        writer_dropout=t.writer_dropout,
        recovery_every=cfg.runtime.recovery_every,
        log_every=cfg.runtime.log_every,
        resume=resume,
        cache=cache,
        out=Path(cfg.run_dir).resolve(),
        ids=None,
        init_from=None,
        sampling_plan=cache / "sampling-plan.npz",
    )
    architecture = InkConfig(
        **cfg.model.model_dump(exclude={"max_text", "max_strokes"}),
        max_text=max_text,
        max_strokes=max_strokes,
        direct_curve=True,
        vocab_size=bundle.vocab.size,
        text_vocab_size=len(bundle.forest["roots"]),
        writer_count=len(bundle.names),
        component_count=int(bundle.forest["symbols"].max()) + 1,
        text_conditions_sha256=fingerprint(cache / "text-conditions.npz"),
    )
    torch.manual_seed(args.seed)
    model = InkModel(architecture, bundle.vocab, bundle.forest)
    desc = {
        "name": MODELS[model_id][0],
        "profile": model_id,
        "initialization": "random",
        "parameters": sum(p.numel() for p in model.parameters()),
        "writer_dropout": t.writer_dropout,
        "epochs": [e.describe() for e in epochs],
        "cache_epochs": [e.cache.manifest["epoch"] for e in epochs],
        "steps_per_epoch": steps,
        "total_steps": total,
        "mean_targets_per_update": sum(budgets) / total,
        "training_targets": sum(budgets),
        "schedule": {
            "warmup": args.warmup,
            "peak_end": round(total * (1 - schedule.decay_fraction)),
            "floor_start": round(
                total * (1 - schedule.decay_fraction * schedule.min_lr_ratio)
            ),
            "floor": schedule.min_lr_ratio,
        },
        "cache_sha256": fingerprint(cache / "manifest.json"),
    }
    resolved = cfg.model_dump()
    resolved["runtime"].update(device=str(device), precision="bf16" if bf16 else "fp32")
    resolved["model"].update(max_text=max_text, max_strokes=max_strokes)
    args.resolved = yaml_text(resolved)
    return args, bundle, model, desc


def preview(args, bundle, model, desc):
    if (
        sum(epoch["target_tokens"] for epoch in desc["epochs"])
        != desc["training_targets"]
    ):
        raise ValueError("每轮目标数与训练总量不符")
    model.to(args.device).train()
    optimizers, rates = prepare_optimizers(model, args)
    points = {}
    total = desc["total_steps"]
    milestones = [
        1,
        args.warmup,
        desc["schedule"]["peak_end"],
        desc["schedule"]["floor_start"],
        total,
    ]
    for step in sorted({n for n in milestones if 1 <= n <= total}):
        factor = learning_rate_scale(step, total, args.warmup, **args.schedule_options)
        points[str(step)] = {
            type(o).__name__: base[0] * factor
            for o, base in zip(optimizers, rates, strict=True)
        }
        print(f"step {step:5d}", points[str(step)])
    details = []
    for e, data in enumerate(bundle.epochs, 1):
        schedule, anon = epoch_schedule(data, args, e)
        masses = np.array([data.lengths[ids].sum() for ids in schedule])
        if (
            len(masses) != desc["steps_per_epoch"]
            or masses.sum() != desc["epochs"][e - 1]["target_tokens"]
        ):
            raise ValueError("训练批次预算不符")
        if not np.all(
            np.bincount(np.concatenate(schedule), minlength=len(data.groups)) == 1
        ):
            raise ValueError("样本覆盖不符")
        longest = max(schedule, key=lambda ids: data.lengths[ids].max())
        if args.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(args.device)
        for batch in [schedule[0], longest]:
            rows = max(1, args.microbatch_tokens // int(data.lengths[batch].max()))
            loss, count = train_update(
                model, data, batch, rows, bundle.vocab, args.device, args.bf16, anon
            )
            if not torch.isfinite(loss) or count != int(data.lengths[batch].sum()):
                raise ValueError("批次损失或目标数异常")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            model.zero_grad(set_to_none=True)
        row = {
            "epoch": e,
            "steps": len(schedule),
            "targets": int(masses.sum()),
            "mean": float(masses.mean()),
            "minimum": int(masses.min()),
            "maximum": int(masses.max()),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(args.device) // 1048576
            if args.device.type == "cuda"
            else None,
        }
        del schedule, batch, longest, anon, masses
        details.append(row)
        print(row)
    args.out.with_suffix(".preflight.yml").write_text(args.resolved, encoding="utf-8")
    save_json(
        args.out.with_suffix(".preflight.json"),
        {
            "experiment": desc,
            "model": asdict(model.config),
            "microbatch_tokens": args.microbatch_tokens,
            "peak_scale": args.peak_lr_scale,
            "rates": points,
            "batches": details,
            "optimizer_steps": 0,
        },
    )
    print("预检完成，未更新权重。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    for action in ("check", "resume", "save", "print-config"):
        mode.add_argument("--" + action, action="store_true")
    parser.add_argument("--recovery-every", type=int)
    options = parser.parse_args()
    try:
        cfg = resolve(options)
    except ValueError as error:
        parser.error(str(error))
    if options.print_config:
        print(yaml_text(cfg.model_dump()), end="")
        return
    run = Path(cfg.run_dir).resolve()
    if options.save:
        if not (run / "metrics.jsonl").is_file() or (run / "complete.json").exists():
            parser.error(f"未找到未完成的训练 {run}")
        (run / "save.request").touch()
        print("已请求保存快照", run)
        return
    if not options.check:
        if (run / "complete.json").exists():
            parser.error("训练已完成，保留现有结果。")
        if options.resume and not (run / "resume.pt").is_file():
            parser.error("未找到 run/resume.pt")
        if not options.resume and run.exists():
            parser.error("run 已存在，停止重复启动。恢复已保存的进度请使用 --resume。")
    run.parent.mkdir(parents=True, exist_ok=True)
    path = run.parent / ("preflight.log" if options.check else "train.log")
    with (
        path.open("a", encoding="utf-8", buffering=1) as log,
        redirect_stdout(Tee(sys.stdout, log)),
        redirect_stderr(Tee(sys.stderr, log)),
    ):
        execute(parser, options, cfg, run)


class Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.console.write(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


def execute(parser, options, cfg, run):
    try:
        args, bundle, model, desc = prepare(options.model, cfg, options.resume)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        MODELS[options.model][0],
        args.device,
        "bf16" if args.bf16 else "fp32",
        f"{cfg.model.layers} × {cfg.model.width} | {desc['parameters']:,} parameters | "
        f"{args.epochs} epochs × {desc['steps_per_epoch']:,} steps",
        run,
    )
    print(
        f"{desc['training_targets']:,} targets | {desc['mean_targets_per_update']:,.1f} targets/update | "
        f"{args.microbatch_tokens:,} padded tokens/microbatch max"
    )
    if options.check:
        preview(args, bundle, model, desc)
        return
    print("训练日志", run / "metrics.jsonl")
    fit(
        args,
        model,
        bundle.epochs[0],
        bundle.vocab,
        bundle.ink,
        bundle.text,
        bundle.names,
        experiment=desc,
        epoch_batches=bundle.epochs,
    )
    done = read_json(run / "complete.json")
    if (done["step"], done["target_tokens"], done["epoch_end"]) != (
        desc["total_steps"],
        desc["training_targets"],
        True,
    ):
        raise ValueError("训练结束进度不符")
    if fingerprint(run / "model.pt") != done["checkpoint_sha256"]:
        raise ValueError("最终权重校验失败")


if __name__ == "__main__":
    main()
