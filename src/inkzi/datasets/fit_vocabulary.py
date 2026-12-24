import argparse
import ctypes as ct
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from inkzi.catalog import MODELS
from inkzi.config import CacheConfig, read_config, yaml_text
from inkzi.sampling_plan import fingerprint as sha

from .parquet import save_json as save
from .trajectory_encoder import Encoder, Raw, build, ptr


def read(path):
    return json.loads(path.read_bytes())


def clear(p, raw, config):
    enc = Encoder("clear", raw, p, None, config.threads)
    source = p / "steps.bin"
    with source.open("wb") as f:
        for i in range(0, len(raw), 8192):
            tokens, _ = enc.encode(np.arange(i, min(i + 8192, len(raw))), None, None)
            tokens.astype("u1").tofile(f)
    exe = build(p, "clear_fit")
    subprocess.run([str(exe), str(config.threads), source.name], cwd=p, check=True)
    lines = (p / "B48.txt").read_text().splitlines()
    if len(lines) != 2038 or lines[0] != "B 48 0 2048":
        raise ValueError("Incomplete BPE vocabulary")
    return {
        "format": "inkzi-direction-bpe-v1",
        "grid": 48,
        "position_grid": 96,
        "merges": [list(map(int, line.split()[1:])) for line in lines[1:]],
    }


def features(p, raw, config):
    xy, so = raw.xy, raw.so
    dll = build(p, "flow_features")
    dll.windows.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 3 + [ct.c_void_p, ct.c_int]
    dll.histogram.argtypes = [ct.c_void_p]
    chunk = 65536
    out = np.empty((chunk * 12, 14), "<f4")
    count = 0
    with (p / "windows.bin").open("wb") as f:
        for i in range(0, len(so) - 1, chunk):
            r = dll.windows(
                ptr(xy),
                ptr(so),
                i,
                min(len(so) - 1, i + chunk),
                config.seed,
                ptr(out),
                config.threads,
            )
            assert 0 <= r <= len(out) and np.isfinite(out[:r]).all()
            out[:r].tofile(f)
            count += r
            if i % (64 * chunk) == 0:
                print(i, count, time.ctime())
    freq = np.empty((dll.histogram(None), 3), "<i8")
    assert dll.histogram(ptr(freq)) == len(freq)
    idx = np.lexsort((freq[:, 1], freq[:, 0], -freq[:, 2]))
    save(
        p / "moves.json",
        {
            "rows": len(raw),
            "strokes": len(so) - 1,
            "windows": count,
            "total": int(freq[:, 2].sum()),
            "moves": freq[idx[:640], :2].tolist(),
            "source": sha(raw.folder / "index.json"),
        },
    )
    print("窗口", count, "位移", freq[:, 2].sum(), time.ctime())


def kmeans(p, raw, config):
    import torch

    from inkzi.datasets.curve_tokens import SPANS

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(config.threads)
    device = config.vocabulary.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    x = np.memmap(p / "windows.bin", "<f4", "r").reshape(-1, 14)
    info = read(p / "moves.json")
    assert len(x) == info["windows"] and info["source"] == sha(
        raw.folder / "index.json"
    )
    rng = np.random.default_rng(config.seed)
    centers = torch.tensor(x[rng.choice(len(x), 96, replace=False)], device=device)
    block = config.vocabulary.flow_batch
    for epoch in range(config.vocabulary.flow_iterations):
        acc = torch.zeros(96, 15, device=device, dtype=torch.float64)
        for i in range(0, len(x), block):
            t = torch.tensor(x[i : i + block], device=device)
            tags = (2 * t @ centers.T - centers.square().sum(1)).argmax(1)
            val = torch.nn.functional.pad(t, (0, 1), value=1)
            a = torch.zeros(96, 15, device=device)
            a.index_add_(0, tags, val)
            acc += a
        assert int(acc[:, -1].sum().item()) == len(x)
        centers = torch.where(
            acc[:, 14:] > 0, acc[:, :14] / acc[:, 14:].clamp_min(1), centers
        ).float()
        print(epoch + 1, float(acc[:, -1].min()), time.ctime())
        np.save(p / "centers.npy", centers.cpu().numpy())
    arr = np.zeros((96, 9, 2))
    arr[:, 1:8] = centers.cpu().numpy().reshape(-1, 7, 2)
    cfg = {
        "format": "inkzi-direct-curve-v1",
        "grid": 96,
        "spans": SPANS,
        "knots": 9,
        "curves": arr.round(6).tolist(),
        "moves": info["moves"],
        "phrases": [],
        "tolerance": 0.012,
        "shape_train_windows": len(x),
    }
    save(p / "shapes.json", cfg)


def flow(p, raw, config):
    features(p, raw, config)
    kmeans(p, raw, config)
    libcount = build(p, "flow_counts")
    libcount.tally.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    libcount.tally.restype = None
    libcount.emit.argtypes = [ct.c_void_p]
    enc = Encoder("flow", raw, p, read(p / "shapes.json"), config.threads)

    def blocks():
        for i in range(0, len(raw), 32768):
            target = p / f"tokens-{i}.npy"
            if not target.exists():
                tok, lens = enc.encode(
                    np.arange(i, min(len(raw), i + 32768)), None, None
                )
                if tok.max() >= 995 or tok[lens.cumsum() - 1].any():
                    raise ValueError("Bad curve codes")
                np.save(target, tok)
            yield np.load(target)

    total = 0
    for t in blocks():
        libcount.tally(ptr(t), len(t), 0)
        total += len(t)
    threshold = libcount.cutoff()
    assert threshold > 0
    print("二元组合下界", threshold, time.ctime())
    for t in blocks():
        libcount.tally(ptr(t), len(t), threshold)
    output = np.empty((libcount.emit(None), 2), "<i8")
    assert libcount.emit(ptr(output)) == len(output)

    def decode(k):
        v = []
        while k > 1:
            v.append(k & 1023)
            k >>= 10
        assert k == 1 and len(v) in (2, 3, 4)
        return list(reversed(v))

    freq = [(decode(k), c) for k, c in output.tolist()]
    top = sorted(freq, key=lambda kv: (-(len(kv[0]) - 1) * kv[1], kv[0]))[:1053]
    assert len(top) == 1053 and (len(top[-1][0]) - 1) * top[-1][1] >= threshold
    cfg = read(p / "shapes.json")
    cfg["phrases"] = [w for w, c in top]
    save(
        p / "phrase-counts.json",
        {"top": top, "threshold": threshold, "base_tokens": total},
    )

    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--raw", type=Path, default=Path("data/prepared/raw"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    try:
        config = read_config(CacheConfig, "cache.yml", args.config, args.set)
    except ValueError as error:
        parser.error(str(error))
    p = (args.out or Path("data/vocab") / args.model).resolve()
    if not __debug__:
        raise RuntimeError("Vocabulary fitting requires validation")
    raw = Raw(args.raw)
    p.mkdir(parents=True, exist_ok=False)
    (p / "cache.yml").write_text(yaml_text(config.model_dump()), encoding="utf-8")
    cfg = {"flow": flow, "clear": clear}[args.model](p, raw, config)
    save(p / "direct-curve.json", cfg)
    save(
        p / "fit.json",
        {
            "rows": len(raw),
            "source": sha(args.raw / "index.json"),
            "codec": sha(p / "direct-curve.json"),
        },
    )


if __name__ == "__main__":
    main()
