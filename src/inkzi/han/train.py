import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.nn import functional as F

from inkzi.datasets.parquet import save_json
from inkzi.han_recovery import BEGIN, END, HanRecovery, HanRecoveryConfig
from inkzi.sampling_plan import fingerprint
from inkzi.training import save_checkpoint, save_state

from .cache import Split

DEVICE = torch.device("cuda")
MODEL = HanRecoveryConfig(
    width=192,
    heads=4,
    ffn_multiplier=4,
    encoder_layers=4,
    decoder_layers=6,
    max_points=768,
)


class TrainingData(Split):
    def __init__(self, cache, batch_size, seed):
        super().__init__(cache, "train")
        if self.lengths.max() > MODEL.max_points:
            raise ValueError("Cached trajectory exceeds model context")
        self.batch_size = batch_size
        self.seed = seed
        self.window = batch_size * max(1, 32768 // batch_size)
        self.steps = math.ceil(self.n / batch_size)
        self.total = int(self.total)
        self.bits = torch.arange(8, device=DEVICE, dtype=torch.uint8)
        axis = (torch.arange(128, device=DEVICE) + 0.5) / 64 - 1
        self.grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).view(
            1, -1, 2
        )

    def order(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        base = np.arange(self.n, dtype=np.int32)
        chunks = list(np.split(base, np.arange(2048, self.n, 2048)))
        rng.shuffle(chunks)
        ids = np.concatenate(chunks)
        plan = []
        for start in range(0, len(ids), self.window):
            group = ids[start : start + self.window]
            key = self.lengths[group] + rng.uniform(-4, 4, len(group))
            group = group[key.argsort()]
            blocks = list(
                np.split(group, np.arange(self.batch_size, len(group), self.batch_size))
            )
            rng.shuffle(blocks)
            plan.extend(blocks)
        assert len(plan) == self.steps and np.all(
            np.bincount(np.concatenate(plan), minlength=self.n) == 1
        )
        return plan

    def batch(self, ids):
        n = len(ids)
        lens = self.lengths[ids]
        length = int(lens.max()) + 1
        offsets = self.start[ids, None] + np.minimum(
            np.arange(length), lens[:, None] - 1
        )
        raw = torch.from_numpy(self.points[offsets]).to(DEVICE)
        state = raw[:, :, 2].long()
        lengths = torch.from_numpy(lens).to(DEVICE)
        index = torch.arange(length, device=DEVICE)[None, :]
        mask = index < lengths[:, None]
        state = torch.where(
            mask, state, torch.where(index == lengths[:, None], END, -100)
        )
        params = torch.rand(n, 6, device=DEVICE)
        angle = (params[:, 0] - 0.5) * 0.2
        c, s = angle.cos(), angle.sin()
        rotation = torch.stack((c, -s, s, c), 1).view(n, 2, 2)
        scale = 0.93 + params[:, 1, None, None] * 0.09
        shift = (params[:, None, 2:4] - 0.5) * 6
        coords = (
            (
                (raw[:, :, :2].float() - 127.5) @ rotation.transpose(1, 2) * scale
                + 127.5
                + shift
            )
            .round()
            .clamp_(0, 255)
            .long()
        )
        target = torch.cat(
            (coords.masked_fill(~mask[:, :, None], -100), state[:, :, None]), 2
        )
        inputs = F.pad(target[:, :-1].clamp_min(0), (0, 0, 1, 0))
        inputs[:, 0, 2] = BEGIN
        packed = torch.from_numpy(self.images[ids]).to(DEVICE)
        image = ((packed[:, :, None] >> self.bits) & 1).view(n, 1, 128, 128).float()
        thick = F.max_pool2d(image, 3, stride=1, padding=1)
        width = params[:, 4, None, None, None]
        image = torch.where(
            width < 0.25,
            image,
            torch.where(width < 0.85, thick, F.max_pool2d(thick, 3, 1, 1)),
        )
        grid = ((self.grid - shift / 128) @ rotation / scale).view(n, 128, 128, 2)
        image = F.grid_sample(image, grid, align_corners=False)
        blur = params[:, 5, None, None, None] * 0.7
        image = torch.lerp(image, F.avg_pool2d(image, 3, 1, 1), blur)
        image = (image + torch.randn_like(image) * 0.025).clamp_(0, 1)
        return image.contiguous(memory_format=torch.channels_last), inputs, target


def gradients(model, optimizer, ds, ids, micro):
    optimizer.zero_grad(set_to_none=True)
    counts = int(ds.lengths[ids].sum())
    values = torch.zeros(3, device=DEVICE)
    limit = min(micro, 9600 // (int(ds.lengths[ids].max()) + 1))
    for i in range(0, len(ids), limit):
        image, inputs, targets = ds.batch(ids[i : i + limit])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heads = model(image, inputs)
            losses = torch.stack(
                [
                    F.cross_entropy(h.flatten(0, 1), t.flatten(), reduction="sum")
                    for h, t in zip(heads, targets.unbind(-1), strict=True)
                ]
            )
            loss = losses[:2].sum() / counts + losses[2] / (counts + len(ids))
        loss.backward()
        values += losses.detach()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    return values, counts, grad


def train_model(args):
    root = args.out
    seed, epochs, batch_size, peak_lr, warmup = (
        args.seed,
        args.epochs,
        args.batch_size,
        args.lr,
        args.warmup,
    )
    if not math.isfinite(peak_lr) or peak_lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    root.mkdir(exist_ok=True, parents=True)
    if not args.resume and any(
        (root / name).exists()
        for name in ("run.json", "metrics.jsonl", "weights", "complete.json")
    ):
        raise FileExistsError(f"Training output already exists: {root}")

    torch.set_num_threads(3)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    ds = TrainingData(args.cache, batch_size, seed)
    model = HanRecovery(MODEL).to(DEVICE)
    model.stem.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, betas=(0.9, 0.98), weight_decay=0.01, fused=True
    )
    total = ds.steps * epochs
    config = {
        "name": "han-recovery-a",
        "model": asdict(MODEL),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "micro_batch": args.micro_batch,
        "steps_per_epoch": ds.steps,
        "total_steps": total,
        "samples_per_epoch": ds.n,
        "targets_per_epoch": int(ds.total),
        "cache_sha256": ds.digest,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": "AdamW",
        "lr": peak_lr,
        "warmup": warmup,
        "precision": "bfloat16",
        "initialization": "random",
        "input": "image",
        "output": "x y state",
        "coordinate_levels": 256,
        "image_side": 128,
        "device": torch.cuda.get_device_name(),
    }
    file = root / "run.json"
    directory = root / "weights"
    directory.mkdir(exist_ok=True)
    snapshot = directory / "resume.pt"
    request = root / "save.request"
    done = 0
    micro = args.micro_batch
    if args.resume:
        if config != json.loads(file.read_bytes()) or (root / "complete.json").exists():
            raise ValueError("run configuration mismatch")
        checkpoint = torch.load(snapshot, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            raise ValueError("recovery configuration mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.cuda.set_rng_state(checkpoint["rng"])
        done = checkpoint["step"]
        micro = checkpoint["micro"]
        if not 0 <= done <= total:
            raise ValueError("Invalid snapshot step")
        print("resume", done)
    else:
        save_json(file, config)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "pid", os.getpid(), config)
    start = time.perf_counter()
    with (root / "metrics.jsonl").open("a", encoding="utf8", buffering=1) as log:
        for epoch in range(done // ds.steps + 1, epochs + 1):
            plan = ds.order(epoch)
            sums = torch.zeros(3, device=DEVICE)
            processed = positions = window_n = window_p = 0
            print(
                f"epoch {epoch}/{epochs} | {ds.n:,} samples | {ds.total:,} targets | {ds.steps:,} steps"
            )
            for b, ids in enumerate(plan, 1):
                step = (epoch - 1) * ds.steps + b
                if step <= done:
                    processed += len(ids)
                    positions += int(ds.lengths[ids].sum()) + len(ids)
                    continue
                scale = (
                    step / warmup
                    if step <= warmup
                    else 0.55
                    + 0.45 * math.cos(math.pi * (step - warmup) / (total - warmup))
                )
                lr = peak_lr * scale
                optimizer.param_groups[0]["lr"] = lr
                while True:
                    try:
                        losses, count, grad = gradients(
                            model, optimizer, ds, ids, micro
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        if micro <= 4:
                            raise
                        micro //= 2
                        print("OOM retry", step, micro)
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                optimizer.step()
                sums += losses
                processed += len(ids)
                positions += count + len(ids)
                window_n += len(ids)
                window_p += count
                if (
                    step in (done + 1, done + 5, done + 10)
                    or step % 25 == 0
                    or b == ds.steps
                ):
                    x, y, p = sums.tolist()
                    nll = (x + y) / window_p + p / (window_p + window_n)
                    elapsed = time.perf_counter() - start
                    eta = elapsed * (total - step) / (step - done) / 3600
                    row = {
                        "epoch": epoch,
                        "step": step,
                        "epoch_step": b,
                        "samples": processed,
                        "targets": positions,
                        "loss": nll,
                        "x_nll": x / window_p,
                        "y_nll": y / window_p,
                        "pen_nll": p / (window_p + window_n),
                        "grad_norm": float(grad),
                        "lr": lr,
                        "elapsed": elapsed,
                        "eta_hours": eta,
                        "micro": micro,
                    }
                    print(json.dumps(row), file=log)
                    print(
                        f"{time.strftime('%H:%M:%S')} | epoch {epoch}/{epochs} | step {step:,}/{total:,} | {processed:,}/{ds.n:,} samples | loss {nll:.4f} | xy {(x + y) / window_p:.4f} pen {p / (window_p + window_n):.4f} | lr {lr:.6g} | ETA {eta:.2f}h"
                    )
                    sums.zero_()
                    window_n = window_p = 0
                if b == ds.steps:
                    assert processed == ds.n and positions == ds.total
                    path = directory / f"epoch-{epoch}.pt"
                    save_checkpoint(path, model, MODEL, step, ds.digest)
                    print("saved", path, fingerprint(path))
                if request.exists():
                    save_state(
                        snapshot,
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "config": config,
                            "rng": torch.cuda.get_rng_state(),
                            "micro": micro,
                        },
                    )
                    request.unlink(missing_ok=True)
                    print("recovery", step, snapshot)
    save_json(
        root / "complete.json",
        {"steps": total, "epochs": epochs, "samples": ds.n * epochs},
    )
    print("complete", time.strftime("%Y-%m-%d %H:%M:%S"))
