import ctypes as ct
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from inkzi.datasets.token_cache import Vocabulary
from inkzi.sampling_plan import fingerprint

NATIVE = Path(__file__).resolve().parent / "native"
V = ct.c_void_p
I = ct.c_int


def ptr(a):
    return None if a is None else a.ctypes.data


def build(folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    exe = name == "clear_fit"
    suffix = (
        (".exe" if os.name == "nt" else "")
        if exe
        else (".dll" if os.name == "nt" else ".so")
    )
    product = folder / (name + suffix)
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ with OpenMP is required")
    flags = [] if exe else ["-shared", "-fPIC"]
    subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-ffp-contract=off",
            *flags,
            str(NATIVE / (name + ".cpp")),
            "-o",
            str(product),
        ],
        check=True,
    )
    if exe:
        return product
    if os.name == "nt":
        with os.add_dll_directory(str(Path(compiler).parent)):
            return ct.CDLL(str(product.resolve()))
    return ct.CDLL(str(product.resolve()))


class Raw:
    def __init__(self, folder):
        self.folder = folder
        info = json.loads((folder / "index.json").read_bytes())
        for k, h in info["files"].items():
            if fingerprint(folder / k) != h:
                raise ValueError(folder / k)
        self.xy = np.memmap(folder / "xy", "<f4", "r").reshape(-1, 2)
        self.so = np.memmap(folder / "so", "<i8", "r")
        self.ro = np.memmap(folder / "ro", "<i8", "r")
        if not (
            len(self.ro) == info["rows"] + 1
            and len(self.so) == self.ro[-1] + 1
            and len(self.xy) == self.so[-1]
            and self.ro[0] == self.so[0] == 0
            and (np.diff(self.so) > 0).all()
            and (np.diff(self.ro) > 0).all()
        ):
            raise ValueError("Invalid raw offsets")
        self.source = info["source"]

    def __len__(self):
        return len(self.ro) - 1


class Encoder:
    def __init__(self, model, raw, folder, config, threads):
        self.threads = threads
        self.raw = raw
        self.model = model
        self.lib = build(folder, model + "_encode")
        self.lib.batch.argtypes = [I, V, V, V, V, I, V, V, V, V, I, I]
        if model == "clear":
            if config:
                Vocabulary(json.dumps(config).encode())
                if (
                    config["format"] != "inkzi-direction-bpe-v1"
                    or config["grid"] != 48
                    or len(config["merges"]) != 2037
                ):
                    raise ValueError("Invalid Clear vocabulary")
            rules = np.asarray(config["merges"] if config else [], "<i4")
            self.lib.setup.argtypes = [V, I]
            self.lib.setup.restype = None
            self.lib.setup(ptr(rules), len(rules))
        else:
            if (
                config["format"] != "inkzi-direct-curve-v1"
                or config["grid"] != 96
                or config["tolerance"] != 0.012
            ):
                raise ValueError("Invalid Flow codec settings")
            if config["phrases"]:
                Vocabulary(json.dumps(config).encode())
            self.lib.init.argtypes = [V, V, V, I]
            self.lib.init.restype = None
            curves = np.array(config["curves"], "<f8")
            moves = np.array(config["moves"], "<i4")
            words = np.full((len(config["phrases"]), 4), -1, "<i4")
            for i, w in enumerate(config["phrases"]):
                words[i, : len(w)] = w
            if (
                curves.shape != (96, 9, 2)
                or moves.shape != (640, 2)
                or len(words) not in (0, 1053)
            ):
                raise ValueError("Invalid Flow vocabulary")
            self.lib.init(ptr(curves), ptr(moves), ptr(words), len(words))

    def encode(self, ids, mat, shift):
        ids = np.ascontiguousarray(ids, dtype="<i4").reshape(len(ids), -1)
        if ids.min() < -1 or ids.max() >= len(self.raw) or (ids[:, 0] < 0).any():
            raise ValueError("Invalid sample index")
        if mat is None and self.model == "clear":
            mat = np.tile(np.array([1, 0, 0, 1, 0, 0], "<f4"), (len(ids), 1))
        if mat is not None:
            mat = np.ascontiguousarray(mat, dtype="<f4")
            if mat.shape != (len(ids), 6):
                raise ValueError("Invalid transform")
        if shift is not None:
            shift = np.ascontiguousarray(shift, dtype="<f4")
            if shift.shape != ids.shape:
                raise ValueError("Invalid offsets")
        size = len(ids) * 768
        lens = np.empty(len(ids), "<u2")
        while size < 2**30:
            data = np.empty(size, "<u2")
            k = self.lib.batch(
                len(ids),
                ptr(self.raw.xy),
                ptr(self.raw.so),
                ptr(self.raw.ro),
                ptr(ids),
                ids.shape[1],
                ptr(shift),
                ptr(mat),
                ptr(data),
                ptr(lens),
                size,
                self.threads,
            )
            if k == (-1 if self.model == "clear" else -2):
                size *= 2
                continue
            if k <= 0 or lens.sum() != k or lens.min() == 0 or data[:k].max() >= 2048:
                raise ValueError("Invalid encoded batch")
            return data[:k], lens
        raise ValueError("Batch too large")
