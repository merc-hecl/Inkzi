"""Build and call the native encoder for the 0.012 em direct-curve vocabulary."""

from contextlib import nullcontext
import ctypes
import os
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np


SOURCE = Path(__file__).with_name("native") / "curve_encoder.cpp"
ENCODER_LOCK = Lock()
GRID = 96
TOLERANCE = 0.012
BASE_TOKENS = 995
MAX_PHRASES = 2048 - BASE_TOKENS


def build_encoder(out, cxx):
    out.parent.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-std=c++17", "-fopenmp", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    subprocess.run([cxx, *flags, str(SOURCE), "-o", str(out)], check=True)


class CurveEncoder:
    def __init__(self, config, encoder, dll_dir=None, threads=4):
        if config["format"] != "inkzi-direct-curve-v1" or (config["grid"], config["tolerance"]) != (GRID, TOLERANCE):
            raise ValueError("the native encoder requires the 96-cell, 0.012 em curve configuration")
        if threads < 1:
            raise ValueError("encoder thread count must be positive")
        self.threads = threads
        self.shapes = np.array(config["curves"], dtype="<f8")
        self.moves = np.array(config["moves"], dtype="<i4")
        if self.shapes.shape != (96, 9, 2) or self.moves.shape != (640, 2):
            raise ValueError("the native encoder expects 96 shape templates and 640 move tokens")
        phrases = config["phrases"]
        if len(phrases) > MAX_PHRASES:
            raise ValueError("too many curve phrases")
        self.phrases = np.full((len(phrases), 4), -1, dtype="<i4")
        for index, phrase in enumerate(phrases):
            if not 2 <= len(phrase) <= 4 or any(not 0 <= token < BASE_TOKENS for token in phrase):
                raise ValueError("a curve phrase needs two to four base tokens")
            self.phrases[index, :len(phrase)] = phrase
        search = os.add_dll_directory(str(dll_dir.resolve())) if os.name == "nt" and dll_dir else nullcontext()
        with search:
            self.dll = ctypes.CDLL(str(encoder.resolve()))
        pointer = ctypes.c_void_p
        self.dll.init.argtypes = [pointer, pointer, pointer, ctypes.c_int]
        self.dll.init.restype = None
        self.dll.encode.argtypes = [ctypes.c_int, pointer, pointer, pointer, pointer, pointer, pointer, ctypes.c_int]
        self.dll.encode.restype = ctypes.c_int

    def encode(self, points, row_strokes, stroke_points):
        points = np.ascontiguousarray(points.astype(np.float32), dtype="<f8")
        count = len(row_strokes) - 1
        if (points.ndim != 2 or points.shape[1] != 2 or count < 1 or len(stroke_points) < 2
                or row_strokes[0] != 0 or row_strokes[-1] != len(stroke_points) - 1
                or stroke_points[0] != 0 or stroke_points[-1] != len(points)
                or np.any(np.diff(row_strokes) <= 0) or np.any(np.diff(stroke_points) <= 0)):
            raise ValueError("stroke offsets must cover nonempty rows and strokes in an XY array")
        if not np.isfinite(points).all() or np.abs(points).max(initial=0) * 2 * GRID >= 2**20:
            raise ValueError("stroke coordinates exceed the direct-curve integer range")
        capacity = 12 * np.diff(stroke_points[row_strokes]) + 2 * np.diff(row_strokes) + 4
        offsets = np.r_[0, np.cumsum(capacity, dtype=np.int64)]
        if offsets[-1] > np.iinfo(np.int32).max:
            raise ValueError("reduce encoder batch size to fit native offsets")
        row_strokes = np.ascontiguousarray(row_strokes, dtype="<i4")
        stroke_points = np.ascontiguousarray(stroke_points, dtype="<i4")
        offsets = offsets.astype("<i4")
        tokens = np.empty(offsets[-1], dtype="<u2")
        lengths = np.empty(count, dtype="<i4")
        with ENCODER_LOCK:
            self.dll.init(self.shapes.ctypes.data, self.moves.ctypes.data, self.phrases.ctypes.data, len(self.phrases))
            failed = self.dll.encode(count, points.ctypes.data, row_strokes.ctypes.data,
                                     stroke_points.ctypes.data, offsets.ctypes.data, tokens.ctypes.data,
                                     lengths.ctypes.data, self.threads)
        if failed:
            raise ValueError("the native encoder could not encode every stroke in the batch")
        return tokens, lengths, offsets
