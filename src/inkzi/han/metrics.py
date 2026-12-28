from collections import defaultdict

import numpy as np

from .cache import native


def longest_run(p):
    return int(
        max(
            np.diff(
                np.r_[0, np.flatnonzero(np.any(p[1:] != p[:-1], axis=1)) + 1, len(p)]
            )
        )
    )


def measure(lib, ref, pred, max_points):
    def pack(items):
        return np.r_[0, np.cumsum(list(map(len, items)), dtype="i8")], np.concatenate(
            items
        )

    a, b = pack(ref)
    c, d = pack(pred)
    assert (
        len(ref) == len(pred)
        and b.dtype == d.dtype == np.uint8
        and b[:, 2].max() == d[:, 2].max() == 1
    )
    m = np.zeros((len(ref), 8), "f4")
    lib.score(
        len(ref),
        a.ctypes.data,
        b.ctypes.data,
        c.ctypes.data,
        d.ctypes.data,
        m.ctypes.data,
    )
    order = np.zeros((len(ref), 4), "i4")
    lib.order(
        len(ref),
        a.ctypes.data,
        b.ctypes.data,
        c.ctypes.data,
        d.ctypes.data,
        order.ctypes.data,
    )
    assert np.isfinite(m).all()
    rec, prec, dtw, start, end, rec1, rl, pl = m.T
    return {
        "pairs": order[:, 0],
        "covered": order[:, 1],
        "ordered": order[:, 2],
        "reference_repeat": np.array([longest_run(p) for p in ref]),
        "repeat": np.array([longest_run(p) for p in pred]),
        "recall": rec,
        "precision": prec,
        "f1": 2 * rec * prec / np.maximum(1e-8, rec + prec),
        "dtw": dtw,
        "start": start,
        "end": end,
        "rec1": rec1,
        "length": rl,
        "ratio": pl / np.maximum(1, rl),
        "terminated": np.array([len(p) <= max_points for p in pred]),
    }


def summary(m):
    out = {
        k: round(float(np.mean(a)), 5)
        for k, a in m.items()
        if k
        in (
            "recall",
            "precision",
            "f1",
            "dtw",
            "start",
            "end",
            "terminated",
            "ratio",
            "rec1",
        )
    }
    for k in ("f1", "dtw", "ratio"):
        out[k + "_q"] = np.percentile(m[k], [10, 50, 90]).round(4).tolist()
    out.update(
        n=len(m["f1"]),
        f90=int(sum(m["f1"] >= 0.9)),
        f80=int(sum(m["f1"] >= 0.8)),
        both=int(sum((m["f1"] >= 0.9) & (m["dtw"] <= 5))),
        dtw5=int(sum(m["dtw"] <= 5)),
        dtw10=int(sum(m["dtw"] > 10)),
        start5=int(sum(m["start"] <= 5)),
        end5=int(sum(m["end"] <= 5)),
        failed=int(sum(~m["terminated"])),
    )
    for key in ("pairs", "covered", "ordered"):
        out[key] = int(m[key].sum())
    out["order_given_coverage"] = (
        out["ordered"] / out["covered"] if out["covered"] else None
    )
    out["order_overall"] = out["ordered"] / out["pairs"] if out["pairs"] else None
    out["repeat_8"] = int(sum(m["repeat"] >= 8))
    out["reference_repeat_8"] = int(sum(m["reference_repeat"] >= 8))
    out["f95"] = int(sum(m["f1"] >= 0.95))
    out["f95_dtw_over_10"] = int(sum((m["f1"] >= 0.95) & (m["dtw"] > 10)))
    return out


def score(dest, meta, ref, pred, max_points):
    lib = native(dest / "native")
    metrics = measure(lib, ref, pred, max_points)
    np.savez(dest / "metrics.npz", **metrics)
    report = {"total": summary(metrics)}
    groups = defaultdict(list)
    for i, row in enumerate(meta):
        groups[row["label"]].append(i)
    pairs = [
        (i, j)
        for g in groups.values()
        for i, j in zip(g[::2], g[1::2])
        if meta[i]["writer"] != meta[j]["writer"]
    ]
    if pairs:
        p, q = np.array(pairs).T
        ix = np.r_[p, q]
        other = np.r_[q, p]
        swap = measure(lib, [ref[i] for i in other], [pred[i] for i in ix], max_points)
        report["matched"] = summary({k: v[ix] for k, v in metrics.items()})
        report["swapped"] = summary(swap)
        report["win_f1"] = int(sum(metrics["f1"][ix] > swap["f1"]))
        report["win_dtw"] = int(sum(metrics["dtw"][ix] < swap["dtw"]))
        np.savez(dest / "swap.npz", indices=ix, other=other, **swap)
    return report, metrics
