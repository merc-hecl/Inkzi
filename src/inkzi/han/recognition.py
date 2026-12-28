import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from inkzi.datasets.parquet import save_json
from inkzi.datasets.windows_ink import recognition_key, recognize


def recognize_samples(dest, meta, seq, per_writer, name):
    exe = shutil.which("powershell.exe")
    if exe is None:
        raise RuntimeError("Windows PowerShell is required for Windows Ink")
    path = dest / "ocr"
    path.mkdir(exist_ok=True)
    counts = Counter()
    records = []
    for i, r in enumerate(meta):
        if counts[r["writer"]] >= per_writer:
            continue
        counts[r["writer"]] += 1
        p = seq[i]
        if name.endswith("-dedup"):
            p = p[
                np.r_[True, (p[1:, 2] == 1) | np.any(p[1:, :2] != p[:-1, :2], axis=1)]
            ]
        xy = p[:, :2].astype(int)
        xy = xy - xy.min(0) + 16
        ink = [
            s.tolist() if len(s) > 1 else np.repeat(s, 2, axis=0).tolist()
            for s in np.split(xy, np.flatnonzero(p[:, 2])[1:])
        ]
        records.append({"id": i, "strokes": ink})
    print(name, len(records))
    jobs = []
    workers = min(6, len(records))
    for k in range(workers):
        data = path / f"{name}-{k}.ink"
        res = data.with_suffix(".jsonl")
        jobs.append((exe, data, res))
        with data.open("w") as f:
            for row in records[k::workers]:
                print(json.dumps(row, separators=(",", ":")), file=f)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(recognize, jobs))
    rec = {
        row["id"]: row["text"]
        for _, _, file in jobs
        for row in map(json.loads, file.read_bytes().splitlines())
    }
    assert rec.keys() == {r["id"] for r in records}
    save_json(dest / f"ocr-{name}.json", rec)
    return {
        "correct": sum(
            recognition_key(txt) == meta[j]["label"] for j, txt in rec.items()
        ),
        "total": len(rec),
    }
