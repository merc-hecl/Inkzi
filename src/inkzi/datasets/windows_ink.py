import json
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from .segments import proposals, recognition_key


def recognizer_paths(paths):
    points = np.concatenate(paths)
    origin = points.min(axis=0)
    for path in paths:
        keep = np.linspace(0, len(path) - 1, min(48, len(path)), dtype=np.int64)
        yield np.rint((path[keep] - origin) * 0.3).astype(int).tolist()


def recognize(job):
    # Windows PowerShell 5.1 调用 Windows Ink 的简体中文手写识别器，只传笔画，候选文字留在 Python 端核对。
    exe, source, dest = job
    subprocess.run(
        [
            exe,
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(Path(__file__).with_name("recognize.ps1")),
            "-Inks",
            str(source),
            "-Out",
            str(dest),
        ],
        check=True,
    )


def chinese_crops(path, settings):
    if not settings.passes:
        return {}
    exe = shutil.which("powershell.exe")
    if not exe:
        raise RuntimeError("中文短语校验需要 Windows PowerShell 与简体中文手写识别组件")
    accepted = defaultdict(dict)
    with TemporaryDirectory(dir=path.parent) as temp:
        jobs = [
            (exe, Path(temp) / f"{i}.ink", Path(temp) / f"{i}.jsonl")
            for i in range(settings.workers)
        ]
        candidates = {}
        with ExitStack() as stack:
            files = [
                stack.enter_context(p.open("w", encoding="utf8")) for _, p, _ in jobs
            ]
            reader = stack.enter_context(pq.ParquetFile(path))
            for k, (parent, indices, matches, paths) in enumerate(
                proposals(reader, settings)
            ):
                candidates[k] = (parent, indices, matches)
                files[k % len(files)].write(
                    json.dumps({"id": k, "strokes": list(recognizer_paths(paths))})
                    + "\n"
                )
        print("Windows Ink", len(candidates), "proposals", flush=True)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(recognize, jobs))
        predictions = {}
        for _, _, dest in jobs:
            for line in dest.read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                if r["id"] in predictions:
                    raise ValueError("Duplicate recognition result")
                predictions[r["id"]] = r["text"]
        if predictions.keys() != candidates.keys():
            raise ValueError("Incomplete Windows Ink results")
        for k, (parent, indices, matches) in candidates.items():
            text = predictions[k]
            span = matches.get(recognition_key(text))
            if span:
                accepted[parent].setdefault(
                    tuple(span), (indices[0], indices[-1] + 1, text)
                )
    return accepted
