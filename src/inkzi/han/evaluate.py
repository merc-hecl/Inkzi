import base64
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from inkzi.datasets.parquet import save_json
from inkzi.sampling_plan import fingerprint

from .cache import Split
from .inference import decode, load_model
from .metrics import score


def select(data, split, k, seed):
    table = pq.read_table(
        data.source / "index.parquet",
        columns=["writer", "label", "split", "id", "points"],
    )
    writers = table["writer"].to_numpy()
    rng = np.random.default_rng(seed)
    if k is None:
        ids = np.arange(len(table))
    else:
        ids = np.concatenate(
            [
                rng.choice(np.flatnonzero(writers == w), k, replace=False)
                for w in np.unique(writers)
            ]
        )
    rng.shuffle(ids)
    selected = table.take(ids)
    if set(selected["split"].to_pylist()) != {split} or not np.array_equal(
        data.lengths[ids], selected["points"].to_numpy()
    ):
        raise ValueError("Cache index mismatch")
    return ids, selected.to_pylist()


def predict(model, images, ids, args):
    pred = []
    for i in range(0, len(ids), args.batch_size):
        batch = images[ids[i : i + args.batch_size]]
        x = np.unpackbits(batch, axis=1, bitorder="little").reshape(-1, 1, 128, 128)
        x = torch.from_numpy(x).to(args.device, dtype=torch.float32)
        if args.width > 1:
            x = torch.nn.functional.max_pool2d(x, args.width, 1, args.width // 2)
        pred.extend(decode(model, x, args.device))
        print(f"{len(pred):,}/{len(ids):,}", flush=True)
    return pred


def viewer(dest, meta, ref, pred, m, limit):
    def encode(x):
        return base64.b64encode(x.tobytes()).decode("ascii")

    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    head, tail = template.replace("__MAX_POINTS__", str(limit)).split("__DATA__")
    with (dest / "review.html").open("w", encoding="utf8") as f:
        f.write(head + "[")
        for i, r in enumerate(meta):
            row = [
                r["label"],
                r["writer"].split(":")[-1],
                float(m["dtw"][i]),
                float(m["f1"][i]),
                encode(ref[i]),
                encode(pred[i]),
                int(m["repeat"][i]),
            ]
            if i:
                f.write(",")
            json.dump(row, f, ensure_ascii=False, separators=(",", ":"))
        f.write("]" + tail)


def evaluate_model(args):
    data = Split(args.cache, args.split)
    model, digest, step = load_model(args.weights, args.device)
    if digest != data.digest:
        raise ValueError("Use the same cache manifest as the training run")
    ids, meta = select(data, args.split, args.per_writer, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "split": args.split,
        "per_writer": args.per_writer,
        "seed": args.seed,
        "width": args.width,
        "step": step,
        "device": args.device,
        "weights_sha256": fingerprint(args.weights),
        "cache_sha256": digest,
        "batch_size": args.batch_size,
        "writers": len({r["writer"] for r in meta}),
        "classes": len({r["label"] for r in meta}),
        "ocr_per_writer": args.ocr_per_writer,
    }
    save_json(args.out / "config.json", config)
    pred = predict(model, data.images, ids, args)
    np.savez(
        args.out / "predictions.npz",
        ids=ids,
        points=np.concatenate(pred),
        lens=np.asarray(list(map(len, pred))),
    )
    ref = [data.points[data.start[i] : data.start[i + 1]] for i in ids]
    limit = model.config.max_points
    report, m = score(args.out, meta, ref, pred, limit)
    save_json(args.out / "summary.json", report)
    print(report["total"])
    if not args.no_viewer:
        viewer(args.out, meta, ref, pred, m, limit)
    if args.ocr_per_writer:
        from .recognition import recognize_samples

        report["ocr"] = {
            k: recognize_samples(args.out, meta, seq, args.ocr_per_writer, k)
            for k, seq in [
                ("reference", ref),
                ("prediction", pred),
                ("prediction-dedup", pred),
            ]
        }
        save_json(args.out / "summary.json", report)
        print(report["ocr"])
