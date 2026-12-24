"""Geometry and grammar of the shared replayable trajectory dictionary."""
import numpy as np

from .stroke_bpe import DIRECTION_IDS, DOWN, UP


class DirectCurve:
    contact = 1
    smooth = False
    # At most three base-128 digits per signed axis (~10,900 em at 96 cells/em).
    states = ("start", "move", "ink", "end", "y")
    states += tuple((axis, place, sign) for axis in (0, 1) for place in (1, 2) for sign in (-1, 1))

    def __init__(self, config):
        self.grid = config["grid"]
        self.curves = np.asarray(config["curves"])
        self.moves = np.asarray(config["moves"], dtype=np.int64)
        self.symbols = [(i,) for i in range(995)] + list(map(tuple, config["phrases"]))
        self.unit_boundary = config.get("unit_boundary")
        if self.unit_boundary is not None and (
            self.unit_boundary != 2 or any(2 in phrase for phrase in self.symbols[995:])
        ):
            raise ValueError("the unit boundary uses reserved symbol 2 outside curve phrases")
        self.build_tables()

    def build_tables(self):
        self.pad = len(self.symbols)
        self.eos, self.bos = self.pad + 1, self.pad + 2
        self.next = np.full((len(self.states), self.pad + 3), -1, dtype=np.int64)
        self.delta = np.zeros((*self.next.shape, 2), dtype=np.int64)
        for s, state in enumerate(self.states):
            self.next[s, self.pad] = self.next[s, self.bos] = s
            if state == "end":
                self.next[s, self.eos] = s
            for token, phrase in enumerate(self.symbols):
                current = state
                for symbol in phrase:
                    current, dx, dy = self.step(current, symbol)
                    if current is None:
                        break
                    self.delta[s, token] += (dx, dy)
                else:
                    self.next[s, token] = self.states.index(current)

    def step(self, state, t):
        if t == self.unit_boundary and state == "ink":
            # Keep the pen position and require a fresh stroke for the next unit.
            return "start", 0, 0
        if t == 0 and state == "ink":
            return "end", 0, 0
        if t == 1 and state in ("start", "ink"):
            return "move", 0, 0
        if 259 <= t < 355 and state == "ink":
            return "move", 0, 0
        if 355 <= t < 995 and state in ("ink", "move"):
            return "ink", *self.moves[t - 355]
        if 3 <= t < 259 and (state in ("ink", "move", "y") or isinstance(state, tuple)):
            axis, place, sign = state if isinstance(state, tuple) else (int(state == "y"), 0, 1)
            digit = (t - 3) % 128
            if place == 0:
                sign = 1 if digit % 2 == 0 else -1
                value = digit // 2 if sign == 1 else -(digit // 2) - 1
            else:
                value = sign * (digit << (7 * place - 1))
            if t >= 131:
                if place == 2:
                    return None, 0, 0
                following = axis, place + 1, sign
            else:
                following = "y" if axis == 0 else "ink"
            return following, value if axis == 0 else 0, value if axis == 1 else 0
        return None, 0, 0

    def strokes(self, tokens):
        decoder = CurveDecoder(self)
        for token in tokens:
            decoder.push(token)
            if decoder.state is None:
                break
        return decoder.strokes()


class DisplacementBPE(DirectCurve):
    contact = 0
    unit_boundary = None
    states = ("start", "up", "down", "ink", "end", "move_y", "ink_y")
    states += tuple((phase, place, sign) for phase in ("up", "ink", "move_y", "ink_y")
                    for place in (1, 2) for sign in (-1, 1))

    def __init__(self, config):
        self.grid = config["grid"]
        self.symbols = [(i,) for i in range(67)]
        for left, right in config["merges"]:
            if not (0 <= left < len(self.symbols) and 0 <= right < len(self.symbols)) or 2 in (left, right):
                raise ValueError("invalid displacement merge")
            self.symbols.append(self.symbols[left] + self.symbols[right])
        self.build_tables()

    def step(self, state, t):
        if state == "down" and t == 0:
            return "ink", 0, 0
        if state == "ink" and t == 1:
            return "up", 0, 0
        if state == "up" and t == 2:
            return "end", 0, 0
        if t < 3 or state in ("down", "end"):
            return None, 0, 0
        digit = (t - 3) % 32
        if isinstance(state, tuple):
            phase, place, sign = state
            value = sign * (digit << (5 * place - 1))
        else:
            phase = "up" if state == "start" else state
            place = 0
            sign = -1 if digit & 1 else 1
            value = (digit >> 1) ^ -(digit & 1)
        if t >= 35:
            if place == 2:
                return None, 0, 0
            following = phase, place + 1, sign
        else:
            following = {"up": "move_y", "move_y": "down", "ink": "ink_y", "ink_y": "ink"}[phase]
        if phase in ("up", "ink"):
            return following, value, 0
        return following, 0, value


class DirectionBPE(DirectCurve):
    contact = DOWN
    unit_boundary = None
    smooth = True
    states = ("start", "ink", "up", "end")

    def __init__(self, config):
        self.cell = 1 / config["grid"]
        self.grid = config["position_grid"]
        scale, remainder = divmod(self.grid, config["grid"])
        if remainder or scale < 1:
            raise ValueError("direction steps must fit the position grid")
        self.steps = np.zeros((8, 2), dtype=np.int64)
        for x, y in np.argwhere(DIRECTION_IDS >= 0):
            self.steps[DIRECTION_IDS[x, y]] = (scale * (x - 1), scale * (y - 1))
        self.symbols = [(i,) for i in range(11)]
        for left, right in config["merges"]:
            if not all(0 <= i < len(self.symbols) and i not in (DOWN, UP, 10) for i in (left, right)):
                raise ValueError("invalid direction merge")
            self.symbols.append(self.symbols[left] + self.symbols[right])
        self.build_tables()

    def step(self, state, t):
        if t < DOWN and state != "end":
            return ("ink" if state == "ink" else "start"), *self.steps[t]
        if t == DOWN and state in ("start", "up"):
            return "ink", 0, 0
        if t == UP and state == "ink":
            return "up", 0, 0
        if t == 10 and state == "up":
            return "end", 0, 0
        return None, 0, 0


class CurveDecoder:
    def __init__(self, curve):
        self.curve = curve
        self.paths = []
        self.state = "start"
        self.pos = np.zeros(2, dtype=np.int64)
        self.origin = self.pos.copy()
        self.shape = None
        self.new_contact = False
        self.pending = None

    def push(self, token):
        if not 0 <= token < self.curve.pad:
            self.state = None
            return
        for symbol in self.curve.symbols[token]:
            self.state, dx, dy = self.curve.step(self.state, symbol)
            if self.state is None:
                return
            self.pos += (dx, dy)
            if symbol == self.curve.contact:
                self.new_contact = True
            if self.curve.smooth and symbol == UP and self.pending is not None:
                self.paths[-1].append(self.pending)
                self.pending = None
            if 259 <= symbol < 355:
                self.shape = self.curve.curves[symbol - 259]
            elif self.state == "ink":
                self.add_point()

    def add_point(self):
        point = self.pos.copy()
        if self.new_contact:
            self.paths.append([point])
            self.new_contact = False
        elif self.curve.smooth:
            if self.pending is not None:
                self.paths[-1].append((self.origin + self.pending + point) / 3)
                self.origin = self.pending
            self.pending = point
            return
        else:
            if self.shape is not None:
                dx, dy = delta = self.pos - self.origin
                middle = self.origin + (np.arange(1, 8) / 8 + self.shape[1:-1, 0])[:, None] * delta
                self.paths[-1].extend(middle + self.shape[1:-1, 1, None] * np.array([-dy, dx]))
            self.paths[-1].append(point)
        self.origin = point
        self.shape = None

    def points(self, points):
        return np.asarray(points) / self.curve.grid

    def strokes(self):
        return [self.points(path) for path in self.paths], bool(self.paths) and self.state == "end"
